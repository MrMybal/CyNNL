// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.4 image inputs and outputs (handoff request 10): VkNetwork::recordInferImages reads a region of
// RGBA16F and RG32F images and writes RGBA32F / RG16F images. Every result is compared with
// recordInfer on the same values in flat buffers:
//   - RGBA32F output: bit-identical (same inference, FP32 storage);
//   - RG16F output: the FP32 outputs rounded to half (one rounding);
//   - pixels outside the region keep their previous content.

#include "cynnl/core/network.hpp"
#include "cynnl/vk/allocator.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

constexpr uint32_t kImageSize = 16;

struct TestImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    DeviceAllocation memory{};
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t texelBytes = 0;
};

class ImageFactory {
public:
    explicit ImageFactory(const VkContext& ctx) : ctx_(ctx) {
        auto a = DeviceAllocator::create(ctx);
        REQUIRE(a.ok());
        alloc_ = std::move(a.value());
    }
    ~ImageFactory() {
        const auto& t = ctx_.table();
        for (TestImage& img : images_) {
            t.vkDestroyImageView(ctx_.device(), img.view, ctx_.allocationCallbacks());
            t.vkDestroyImage(ctx_.device(), img.image, ctx_.allocationCallbacks());
            alloc_.free(img.memory);
        }
    }
    ImageFactory(const ImageFactory&) = delete;
    ImageFactory& operator=(const ImageFactory&) = delete;

    TestImage make(VkFormat format, uint32_t texelBytes, VkImageUsageFlags usage) {
        const auto& t = ctx_.table();
        TestImage img;
        img.format = format;
        img.texelBytes = texelBytes;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {kImageSize, kImageSize, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        REQUIRE(t.vkCreateImage(ctx_.device(), &ci, ctx_.allocationCallbacks(), &img.image) == VK_SUCCESS);
        VkMemoryRequirements req{};
        t.vkGetImageMemoryRequirements(ctx_.device(), img.image, &req);
        auto mem = alloc_.allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, AllocationTiling::Optimal);
        REQUIRE(mem.ok());
        img.memory = mem.value();
        REQUIRE(t.vkBindImageMemory(ctx_.device(), img.image, img.memory.memory, img.memory.offset) == VK_SUCCESS);
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        REQUIRE(t.vkCreateImageView(ctx_.device(), &vi, ctx_.allocationCallbacks(), &img.view) == VK_SUCCESS);
        images_.push_back(img);
        return img;
    }

private:
    VkContext ctx_;
    DeviceAllocator alloc_;
    std::vector<TestImage> images_;
};

void transition(const VkContext& ctx, VkCommandBuffer cmd, const TestImage& img, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    ctx.table().vkCmdPipelineBarrier2(cmd, &dep);
}

VkBufferImageCopy wholeImage() {
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {kImageSize, kImageSize, 1};
    return r;
}

NetworkConfig makeConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeHashGrid3D(6, 2, 16, 1.5f, 12)},
        {3, EncodingConfig::makeFrequency(2, 3)},
    }, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.ema.enabled = false;
    cfg.networkCount = 2;
    cfg.seed = 404;
    return cfg;
}

} // namespace

TEST_CASE("v0.4: recordInferImages matches recordInfer") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();
    if (!ctx.capabilities().supportsStorageImageWriteWithoutFormat) {
        MESSAGE("shaderStorageImageWriteWithoutFormat not enabled: skipped");
        return;
    }

    const NetworkConfig cfg = makeConfig();
    auto cpu = CpuNetwork::create(cfg);
    REQUIRE(cpu.ok());
    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxBatchSize = 256;
    vci.inferBackend = ExecutionBackend::GpuFp16;
    vci.enableTraining = false;
    vci.imageInference = true;
    auto vkRes = VkNetwork::create(ctx, vci);
    REQUIRE_MESSAGE(vkRes.ok(), vkRes.status().message);
    VkNetwork& net = vkRes.value();
    REQUIRE(net.imageInferenceEnabled());
    REQUIRE(net.uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());

    // Region of 13 x 11 pixels at (2, 3): not a multiple of the 8 x 8 workgroup.
    const VkOffset2D origin{2, 3};
    const VkExtent2D extent{13, 11};
    const uint32_t n = extent.width * extent.height;

    // Texel data of the whole images.
    constexpr uint32_t kTexels = kImageSize * kImageSize;
    Rng rng(77);
    std::vector<uint16_t> posHalf(kTexels * 4u); // RGBA16F: R, G, B = position, A ignored
    for (auto& v : posHalf) v = floatToHalfBits(rng.nextUniform(0.0f, 1.0f));
    std::vector<float> dirF32(kTexels * 2u);     // RG32F
    for (auto& v : dirF32) v = rng.nextUniform(-1.0f, 1.0f);
    const std::array<float, 4> posScale{2.0f, 2.0f, 2.0f, 1.0f}; // powers of two: exact with or without FMA
    const std::array<float, 4> posOffset{-0.5f, -0.5f, -0.5f, 0.0f};

    // The same values, sample-major, for recordInfer.
    std::vector<float> flat(static_cast<size_t>(n) * 5u);
    for (uint32_t y = 0; y < extent.height; ++y) {
        for (uint32_t x = 0; x < extent.width; ++x) {
            const uint32_t s = y * extent.width + x;
            const uint32_t t = (static_cast<uint32_t>(origin.y) + y) * kImageSize + static_cast<uint32_t>(origin.x) + x;
            for (uint32_t c = 0; c < 3u; ++c) {
                flat[s * 5u + c] = halfBitsToFloat(posHalf[t * 4u + c]) * posScale[c] + posOffset[c];
            }
            flat[s * 5u + 3u] = dirF32[t * 2u + 0u];
            flat[s * 5u + 4u] = dirF32[t * 2u + 1u];
        }
    }

    ImageFactory images(ctx);
    const TestImage pos = images.make(VK_FORMAT_R16G16B16A16_SFLOAT, 8, VK_IMAGE_USAGE_SAMPLED_BIT);
    const TestImage dir = images.make(VK_FORMAT_R32G32_SFLOAT, 8, VK_IMAGE_USAGE_SAMPLED_BIT);
    const TestImage out32 = images.make(VK_FORMAT_R32G32B32A32_SFLOAT, 16, VK_IMAGE_USAGE_STORAGE_BIT);
    const TestImage out16 = images.make(VK_FORMAT_R16G16_SFLOAT, 4, VK_IMAGE_USAGE_STORAGE_BIT);

    auto posStaging = h.makeHostStorageBuffer(posHalf, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    auto dirStaging = h.makeHostStorageBuffer(dirF32, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    // Output images start filled with a marker, to check the pixels outside the region.
    const std::vector<float> marker32(kTexels * 4u, 7.0f);
    const std::vector<uint16_t> marker16(kTexels * 2u, floatToHalfBits(7.0f));
    auto marker32Buf = h.makeHostStorageBuffer(marker32, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    auto marker16Buf = h.makeHostStorageBuffer(marker16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    auto flatBuf = h.makeHostStorageBuffer(flat);
    auto refBuf = h.makeEmptyHostStorageBuffer(static_cast<VkDeviceSize>(n) * 3u * sizeof(float));
    auto read32 = h.makeEmptyHostStorageBuffer(static_cast<VkDeviceSize>(kTexels) * 16u);
    auto read16 = h.makeEmptyHostStorageBuffer(static_cast<VkDeviceSize>(kTexels) * 4u);

    const uint32_t networkId = 1;
    const std::array<ImageInput, 2> inputs{
        ImageInput{pos.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0u, 3u, posScale, posOffset},
        ImageInput{dir.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 3u, 2u},
    };
    Status st32 = Status::success();
    Status st16 = Status::success();
    REQUIRE(submitOneShot(ctx, h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        const auto& t = ctx.table();
        const VkBufferImageCopy region = wholeImage();
        for (const TestImage* img : {&pos, &dir, &out32, &out16}) {
            transition(ctx, cmd, *img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        }
        t.vkCmdCopyBufferToImage(cmd, posStaging.handle(), pos.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        t.vkCmdCopyBufferToImage(cmd, dirStaging.handle(), dir.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        t.vkCmdCopyBufferToImage(cmd, marker32Buf.handle(), out32.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        t.vkCmdCopyBufferToImage(cmd, marker16Buf.handle(), out16.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        transition(ctx, cmd, pos, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        transition(ctx, cmd, dir, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        transition(ctx, cmd, out32, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        transition(ctx, cmd, out16, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

        (void)net.recordInfer(cmd, flatBuf.slice(), refBuf.slice(), n, true, networkId);

        ImageInferInfo ii;
        ii.origin = origin;
        ii.extent = extent;
        ii.inputs = inputs;
        ii.output = ImageOutput{out32.view, VK_IMAGE_LAYOUT_GENERAL, 0u, 3u};
        ii.networkId = networkId;
        st32 = net.recordInferImages(cmd, ii);
        ii.output = ImageOutput{out16.view, VK_IMAGE_LAYOUT_GENERAL, 1u, 2u};
        st16 = net.recordInferImages(cmd, ii);

        transition(ctx, cmd, out32, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transition(ctx, cmd, out16, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        t.vkCmdCopyImageToBuffer(cmd, out32.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, read32.handle(), 1, &region);
        t.vkCmdCopyImageToBuffer(cmd, out16.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, read16.handle(), 1, &region);
        ctx.barrierToHost(cmd);
    }).ok());
    REQUIRE_MESSAGE(st32.ok(), st32.message);
    REQUIRE_MESSAGE(st16.ok(), st16.message);

    std::vector<float> ref(static_cast<size_t>(n) * 3u);
    std::vector<float> got32(kTexels * 4u);
    std::vector<uint16_t> got16(kTexels * 2u);
    REQUIRE(refBuf.downloadHost(ref.data(), ref.size() * sizeof(float)).ok());
    REQUIRE(read32.downloadHost(got32.data(), got32.size() * sizeof(float)).ok());
    REQUIRE(read16.downloadHost(got16.data(), got16.size() * sizeof(uint16_t)).ok());

    uint32_t mismatches32 = 0, mismatches16 = 0, outside = 0;
    for (uint32_t ty = 0; ty < kImageSize; ++ty) {
        for (uint32_t tx = 0; tx < kImageSize; ++tx) {
            const uint32_t t = ty * kImageSize + tx;
            const bool inRegion = tx >= static_cast<uint32_t>(origin.x) && tx < origin.x + extent.width &&
                                  ty >= static_cast<uint32_t>(origin.y) && ty < origin.y + extent.height;
            if (!inRegion) {
                for (uint32_t c = 0; c < 4u; ++c) outside += (got32[t * 4u + c] != 7.0f) ? 1u : 0u;
                for (uint32_t c = 0; c < 2u; ++c) outside += (got16[t * 2u + c] != floatToHalfBits(7.0f)) ? 1u : 0u;
                continue;
            }
            const uint32_t s = (ty - origin.y) * extent.width + (tx - origin.x);
            for (uint32_t c = 0; c < 3u; ++c) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &ref[s * 3u + c], 4);
                std::memcpy(&b, &got32[t * 4u + c], 4);
                mismatches32 += (a != b) ? 1u : 0u;
            }
            mismatches32 += (got32[t * 4u + 3u] != 1.0f) ? 1u : 0u; // alpha past channelCount
            for (uint32_t c = 0; c < 2u; ++c) {
                const float expect = ref[s * 3u + 1u + c];
                const float g = halfBitsToFloat(got16[t * 2u + c]);
                // One rounding to half; Vulkan lets the store round to nearest or toward zero
                // (llvmpipe truncates): within one ulp of FP16 (2^-10 relative).
                const float tol = std::max(std::abs(expect), 6.1e-5f) * 9.8e-4f;
                mismatches16 += (std::abs(g - expect) > tol) ? 1u : 0u;
            }
        }
    }
    CHECK(mismatches32 == 0u);
    CHECK(mismatches16 == 0u);
    CHECK(outside == 0u);
}

TEST_CASE("v0.4: recordInferImages checks its arguments") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();
    VkNetworkCreateInfo vci;
    vci.config = makeConfig();
    vci.maxBatchSize = 64;
    vci.inferBackend = ExecutionBackend::GpuFp16;
    vci.enableTraining = false;
    {
        auto net = VkNetwork::create(ctx, vci);
        REQUIRE(net.ok());
        CHECK_FALSE(net.value().imageInferenceEnabled());
        ImageInferInfo ii;
        ii.extent = {4, 4};
        CHECK(net.value().recordInferImages(VK_NULL_HANDLE, ii).code == StatusCode::Unsupported);
    }
    if (!ctx.capabilities().supportsStorageImageWriteWithoutFormat) {
        return;
    }
    vci.imageInference = true;
    auto net = VkNetwork::create(ctx, vci);
    REQUIRE(net.ok());
    ImageFactory images(ctx);
    const TestImage img = images.make(VK_FORMAT_R32G32B32A32_SFLOAT, 16, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
    // Validation fails before anything is recorded: a null command buffer is never used.
    ImageInferInfo ii;
    ii.extent = {8, 8};
    ii.output = ImageOutput{img.view, VK_IMAGE_LAYOUT_GENERAL, 0u, 3u};
    std::array<ImageInput, 2> in{ImageInput{img.view, VK_IMAGE_LAYOUT_GENERAL, 0u, 4u},
                                 ImageInput{img.view, VK_IMAGE_LAYOUT_GENERAL, 4u, 1u}};
    ii.inputs = std::span<const ImageInput>(in.data(), 1);
    CHECK(net.value().recordInferImages(VK_NULL_HANDLE, ii).code == StatusCode::InvalidArgument); // dim 4 missing
    in[1].firstInput = 3u;
    ii.inputs = in;
    CHECK(net.value().recordInferImages(VK_NULL_HANDLE, ii).code == StatusCode::InvalidArgument); // dim 3 twice
    in[1].firstInput = 4u;
    ii.extent = {9, 8};
    CHECK(net.value().recordInferImages(VK_NULL_HANDLE, ii).code == StatusCode::InvalidArgument); // > maxBatchSize
    ii.extent = {8, 8};
    ii.output.channelCount = 4u;
    CHECK(net.value().recordInferImages(VK_NULL_HANDLE, ii).code == StatusCode::InvalidArgument); // 4 > outputDim
}
