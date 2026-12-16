// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// CyNNL v0.2 verification tests:
//   1. Fused vs Unfused vs CPU strict parity across all backends (FP16, DP4a, CoopMat, CoopVec)
//      for Composite(HashGrid3D + SH + OneBlob) and MultiResGrid2D, Direct & Indirect,
//      both before and after online GPU training steps (validating FP16 encoding table sync).
//   2. Split maxInferBatchSize / maxTrainBatchSize VRAM sizing & out-of-line VkNetwork().
//   3. Zero-copy inline Slang client shader binding VkNetwork read-only BufferSlice accessors
//      directly after GPU EMA training.

#include "cynnl/core/network.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

// Objective 5 verification: client struct holding default-constructed VkNetwork without seeing Impl
struct ClientEngineState {
    VkNetwork net;
    uint32_t frameIndex = 0;
};

NetworkConfig makeNrcCompositeConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(10, 2, 16, 1.4f, 12)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = 64;
    cfg.mlp.hiddenLayers = 3;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.mlp.safeExpMaxLog = 4.0f;
    cfg.mlp.useBias = true;
    cfg.loss = LossType::RelativeL2;
    cfg.lossEpsilon = 1e-2f;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 5e-3f;
    cfg.optimizer.encodingLearningRate = 1e-2f;
    cfg.optimizer.lossScale = 64.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.9f;
    cfg.seed = 202602;
    return cfg;
}

NetworkConfig makeNtcGrid2DConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeGrid2D(6, 2, 8, 1.5f);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 4;
    cfg.mlp.hiddenActivation = Activation::SiLU;
    cfg.mlp.outputActivation = Activation::Sigmoid;
    cfg.mlp.useBias = true;
    cfg.loss = LossType::L2;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 5e-3f;
    cfg.optimizer.encodingLearningRate = 1e-2f;
    cfg.optimizer.lossScale = 32.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.85f;
    cfg.seed = 202603;
    return cfg;
}

float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 1e9f;
        }
        mx = std::max(mx, std::abs(a[i] - b[i]));
    }
    return mx;
}

float maxRelDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 1e9f;
        }
        const float denom = std::max(1.0f, std::max(std::abs(a[i]), std::abs(b[i])));
        mx = std::max(mx, std::abs(a[i] - b[i]) / denom);
    }
    return mx;
}

} // namespace

TEST_CASE("Vulkan v0.2: Fused vs Unfused vs CPU parity across all backends (Direct & Indirect + Post-Train)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const auto& caps = h.ctx().capabilities();
    std::vector<ExecutionBackend> backends = {ExecutionBackend::GpuFp16};
    if (caps.supportsDp4a) backends.push_back(ExecutionBackend::GpuDp4a);
    if (caps.canUseCoopMat16x16x16) backends.push_back(ExecutionBackend::GpuCoopMat);
    if (caps.supportsCoopVec) backends.push_back(ExecutionBackend::GpuCoopVec);

    const std::vector<NetworkConfig> configs = {
        makeNrcCompositeConfig(),
        makeNtcGrid2DConfig()
    };

    constexpr uint32_t kSamples = 197; // Non-multiple of 16/64 to verify edge lanes
    constexpr uint32_t kTrainSamples = 256;

    for (size_t ci = 0; ci < configs.size(); ++ci) {
        const auto& cfg = configs[ci];
        auto cpuRes = CpuNetwork::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpuNet = cpuRes.value();

        const uint32_t inDim = cpuNet.inputDim();
        const uint32_t outDim = cpuNet.outputDim();

        Rng rng(7000 + ci * 97);
        std::vector<float> inferIn(kSamples * inDim);
        for (auto& x : inferIn) x = rng.nextUniform(0.05f, 0.95f);

        std::vector<float> trainIn(kTrainSamples * inDim);
        for (auto& x : trainIn) x = rng.nextUniform(0.05f, 0.95f);
        std::vector<float> trainTgt(kTrainSamples * outDim);
        for (auto& y : trainTgt) y = rng.nextUniform(0.15f, 0.85f);

        auto inferInBuf = h.makeHostStorageBuffer(inferIn);
        auto trainInBuf = h.makeHostStorageBuffer(trainIn);
        auto trainTgtBuf = h.makeHostStorageBuffer(trainTgt);
        std::vector<uint32_t> indirectCounts = {kSamples};
        auto indirectBuf = h.makeHostStorageBuffer(indirectCounts);
        auto outFusedBuf = h.makeEmptyHostStorageBuffer(kSamples * outDim * sizeof(float));
        auto outFusedIndBuf = h.makeEmptyHostStorageBuffer(kSamples * outDim * sizeof(float));
        auto outUnfusedBuf = h.makeEmptyHostStorageBuffer(kSamples * outDim * sizeof(float));

        // CPU reference before training
        std::vector<float> cpuOut(kSamples * outDim, 0.0f);
        cpuNet.infer(inferIn, cpuOut, kSamples, true, CpuPrecisionMode::Fp32, 0);

        for (ExecutionBackend b : backends) {
            // Unfused reference network
            VkNetworkCreateInfo vciUnfused;
            vciUnfused.config = cfg;
            vciUnfused.maxBatchSize = 512;
            vciUnfused.inferBackend = b;
            vciUnfused.trainBackend = ExecutionBackend::GpuFp16;
            vciUnfused.enableTraining = true;
            vciUnfused.enableFusedInference = false;
            auto unfRes = VkNetwork::create(h.ctx(), vciUnfused);
            REQUIRE(unfRes.ok());
            auto& netUnf = unfRes.value();
            CHECK_FALSE(netUnf.isFusedInferenceActive());
            REQUIRE(netUnf.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

            // Fused v0.2 network
            VkNetworkCreateInfo vciFused = vciUnfused;
            vciFused.enableFusedInference = true;
            auto fusRes = VkNetwork::create(h.ctx(), vciFused);
            REQUIRE(fusRes.ok());
            auto& netFus = fusRes.value();
            CHECK(netFus.isFusedInferenceActive());
            REQUIRE(netFus.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

            // 1) Pre-training parity: Fused Direct vs Fused Indirect vs Unfused vs CPU
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                netUnf.recordInfer(cmd, inferInBuf.slice(), outUnfusedBuf.slice(), kSamples, true, 0);
                netFus.recordInfer(cmd, inferInBuf.slice(), outFusedBuf.slice(), kSamples, true, 0);
                netFus.recordInferIndirect(cmd, inferInBuf.slice(), outFusedIndBuf.slice(),
                                           indirectBuf.slice(), 512, true, 0);
            }).ok());

            std::vector<float> unfOut(kSamples * outDim), fusOut(kSamples * outDim), fusIndOut(kSamples * outDim);
            REQUIRE(outUnfusedBuf.downloadHost(unfOut.data(), unfOut.size() * sizeof(float)).ok());
            REQUIRE(outFusedBuf.downloadHost(fusOut.data(), fusOut.size() * sizeof(float)).ok());
            REQUIRE(outFusedIndBuf.downloadHost(fusIndOut.data(), fusIndOut.size() * sizeof(float)).ok());

            // Direct vs Indirect must be bit-identical
            CHECK(maxAbsDiff(fusOut, fusIndOut) == doctest::Approx(0.0f).epsilon(1e-6f));

            const float tolUnfVsFus = (b == ExecutionBackend::GpuDp4a) ? 0.08f : 0.015f;
            const float tolVsCpu    = (b == ExecutionBackend::GpuDp4a) ? 0.15f : 0.02f;
            CHECK(maxRelDiff(fusOut, unfOut) < tolUnfVsFus);
            CHECK(maxRelDiff(fusOut, cpuOut) < tolVsCpu);

            // 2) Run 8 online GPU training steps on BOTH Unfused and Fused networks,
            //    verifying that FP16 encoding table sync in optim_adam_ema matches FP32 master/EMA!
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                for (int step = 0; step < 8; ++step) {
                    netUnf.recordTrainStep(cmd, trainInBuf.slice(), trainTgtBuf.slice(), kTrainSamples, 0);
                    netFus.recordTrainStep(cmd, trainInBuf.slice(), trainTgtBuf.slice(), kTrainSamples, 0);
                }
                netUnf.recordInfer(cmd, inferInBuf.slice(), outUnfusedBuf.slice(), kSamples, true, 0);
                netFus.recordInfer(cmd, inferInBuf.slice(), outFusedBuf.slice(), kSamples, true, 0);
            }).ok());

            REQUIRE(outUnfusedBuf.downloadHost(unfOut.data(), unfOut.size() * sizeof(float)).ok());
            REQUIRE(outFusedBuf.downloadHost(fusOut.data(), fusOut.size() * sizeof(float)).ok());
            CHECK(maxRelDiff(fusOut, unfOut) < tolUnfVsFus);

            // Also verify non-EMA (raw online weights) parity after training
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                netUnf.recordInfer(cmd, inferInBuf.slice(), outUnfusedBuf.slice(), kSamples, false, 0);
                netFus.recordInfer(cmd, inferInBuf.slice(), outFusedBuf.slice(), kSamples, false, 0);
            }).ok());
            REQUIRE(outUnfusedBuf.downloadHost(unfOut.data(), unfOut.size() * sizeof(float)).ok());
            REQUIRE(outFusedBuf.downloadHost(fusOut.data(), fusOut.size() * sizeof(float)).ok());
            CHECK(maxRelDiff(fusOut, unfOut) < tolUnfVsFus);
        }
    }
}

TEST_CASE("Vulkan v0.2: Split maxInferBatchSize / maxTrainBatchSize VRAM savings & out-of-line VkNetwork()") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    // Objective 5: Default-constructed VkNetwork inside a client struct compiles and moves cleanly
    ClientEngineState engineState;
    CHECK(engineState.frameIndex == 0);

    NetworkConfig cfg = makeNrcCompositeConfig();
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());

    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxBatchSize = 1024;           // Deliberately small legacy value
    vci.maxInferBatchSize = 262144;    // 256k inference batch
    vci.maxTrainBatchSize = 4096;      // 4k training batch
    vci.inferBackend = ExecutionBackend::Auto;
    vci.trainBackend = ExecutionBackend::Auto;
    vci.enableTraining = true;
    vci.enableFusedInference = true;

    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    engineState.net = std::move(vkRes.value());
    auto& vkNet = engineState.net;

    CHECK(vkNet.maxInferBatchSize() == 262144u);
    CHECK(vkNet.maxTrainBatchSize() == 4096u);
    CHECK(vkNet.maxBatchSize() == 262144u);
    CHECK(vkNet.isFusedInferenceActive());

    // Without v0.2 split batch + fused inference, 262k training caches + encodedScratch would exceed 450 MB!
    // With v0.2, training caches are sized for 4096 and encodedScratch is NOT sized for 262k -> < 48 MB total!
    const uint64_t memBytes = vkNet.allocatedDeviceMemoryBytes();
    CHECK(memBytes > 0u);
    CHECK(memBytes < 48ull * 1024ull * 1024ull);

    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

    // Execute training on 4096 samples and inference on 65536 samples (> maxTrainBatchSize!)
    constexpr uint32_t kTrainN = 4096;
    constexpr uint32_t kInferN = 65536;
    const uint32_t inDim = vkNet.inputDim();
    const uint32_t outDim = vkNet.outputDim();

    Rng rng(9911);
    std::vector<float> trainIn(kTrainN * inDim), trainTgt(kTrainN * outDim);
    for (auto& x : trainIn) x = rng.nextUniform(0.05f, 0.95f);
    for (auto& y : trainTgt) y = rng.nextUniform(0.2f, 2.0f);

    std::vector<float> inferIn(kInferN * inDim);
    for (auto& x : inferIn) x = rng.nextUniform(0.05f, 0.95f);

    auto trainInBuf = h.makeHostStorageBuffer(trainIn);
    auto trainTgtBuf = h.makeHostStorageBuffer(trainTgt);
    auto inferInBuf = h.makeHostStorageBuffer(inferIn);
    auto inferOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));

    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        vkNet.recordTrainStep(cmd, trainInBuf.slice(), trainTgtBuf.slice(), kTrainN, 0);
        vkNet.recordInfer(cmd, inferInBuf.slice(), inferOutBuf.slice(), kInferN, true, 0);
    }).ok());

    // Download trained weights to CPU and verify parity on tail samples (indices > maxTrainBatchSize)
    auto& cpuAfter = cpuRes.value();
    REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), cpuAfter).ok());

    std::vector<float> gpuOut(kInferN * outDim);
    REQUIRE(inferOutBuf.downloadHost(gpuOut.data(), gpuOut.size() * sizeof(float)).ok());

    constexpr uint32_t kCheckOffset = 65000;
    constexpr uint32_t kCheckCount = 128;
    std::vector<float> subIn(inferIn.begin() + kCheckOffset * inDim,
                             inferIn.begin() + (kCheckOffset + kCheckCount) * inDim);
    std::vector<float> cpuSubOut(kCheckCount * outDim, 0.0f);
    cpuAfter.infer(subIn, cpuSubOut, kCheckCount, true, CpuPrecisionMode::Fp32, 0);

    std::vector<float> gpuSubOut(gpuOut.begin() + kCheckOffset * outDim,
                                 gpuOut.begin() + (kCheckOffset + kCheckCount) * outDim);
    CHECK(maxRelDiff(gpuSubOut, cpuSubOut) < 0.025f);
}

TEST_CASE("Vulkan v0.2: Zero-copy read-only BufferSlice accessors in client inline Slang shader") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NetworkConfig cfg = makeNrcCompositeConfig();
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;

    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());

    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxInferBatchSize = 1024;
    vci.maxTrainBatchSize = 256;
    vci.inferBackend = ExecutionBackend::GpuFp16;
    vci.trainBackend = ExecutionBackend::GpuFp16;
    vci.enableTraining = true;
    vci.enableFusedInference = true;

    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

    // Check all read-only BufferSlice accessors are valid
    CHECK(vkNet.encodingSlicesBuffer().buffer != VK_NULL_HANDLE);
    CHECK(vkNet.gridLevelsBuffer().buffer != VK_NULL_HANDLE);
    CHECK(vkNet.encodingParamsBuffer(true).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.encodingParamsBuffer(false).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.encodingParamsHalfBuffer(true).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.encodingParamsHalfBuffer(false).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.mlpLayerDescsBuffer().buffer != VK_NULL_HANDLE);
    CHECK(vkNet.mlpFp16WeightsBuffer(true).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.mlpFp16WeightsBuffer(false).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.mlpInt8WeightsBuffer(true).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.mlpInt8ScalesBuffer(true).buffer != VK_NULL_HANDLE);
    CHECK(vkNet.mlpFloatParamsBuffer(true).buffer != VK_NULL_HANDLE);

    // Train for 6 steps online with EMA so live GPU buffers diverge from initial CPU weights
    constexpr uint32_t kTrainN = 256;
    constexpr uint32_t kInferN = 128;
    const uint32_t inDim = vkNet.inputDim();
    const uint32_t outDim = vkNet.outputDim();

    Rng rng(55123);
    std::vector<float> trainIn(kTrainN * inDim), trainTgt(kTrainN * outDim), inferIn(kInferN * inDim);
    for (auto& x : trainIn) x = rng.nextUniform(0.05f, 0.95f);
    for (auto& y : trainTgt) y = rng.nextUniform(0.1f, 3.0f);
    for (auto& x : inferIn) x = rng.nextUniform(0.05f, 0.95f);

    auto trainInBuf = h.makeHostStorageBuffer(trainIn);
    auto trainTgtBuf = h.makeHostStorageBuffer(trainTgt);
    auto inferInBuf = h.makeHostStorageBuffer(inferIn);
    auto refOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));
    auto inlineOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));

    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int s = 0; s < 6; ++s) {
            vkNet.recordTrainStep(cmd, trainInBuf.slice(), trainTgtBuf.slice(), kTrainN, 0);
        }
        vkNet.recordInfer(cmd, inferInBuf.slice(), refOutBuf.slice(), kInferN, true, 0);
    }).ok());

    // Now build a raw client Vulkan compute pipeline from client_inline_test.slang
    // and bind VkNetwork's live read-only EMA BufferSlices with ZERO copy!
    const auto& tbl = h.ctx().table();
    VkDevice dev = h.ctx().device();

    VkDescriptorSetLayoutBinding bindings[7]{};
    for (uint32_t i = 0; i < 7; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslCi{};
    dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCi.bindingCount = 7;
    dslCi.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    REQUIRE(tbl.vkCreateDescriptorSetLayout(dev, &dslCi, nullptr, &dsl) == VK_SUCCESS);

    struct ClientInlinePushConstants {
        uint32_t sampleCount;
        uint32_t inputDim;
        uint32_t sliceCount;
        uint32_t paddedEncodedDim;
        uint32_t numLayers;
        uint32_t outputDim;
        float leakySlope;
        float safeExpMaxLog;
    };

    VkPushConstantRange pcRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ClientInlinePushConstants)};
    VkPipelineLayoutCreateInfo plCi{};
    plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCi.setLayoutCount = 1;
    plCi.pSetLayouts = &dsl;
    plCi.pushConstantRangeCount = 1;
    plCi.pPushConstantRanges = &pcRange;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    REQUIRE(tbl.vkCreatePipelineLayout(dev, &plCi, nullptr, &pipeLayout) == VK_SUCCESS);

    VkShaderModuleCreateInfo smCi{};
    smCi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    const std::span<const uint32_t> clientSpv = testSpirv("client_inline_test");
    REQUIRE_FALSE(clientSpv.empty());
    smCi.codeSize = clientSpv.size_bytes();
    smCi.pCode = clientSpv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    REQUIRE(tbl.vkCreateShaderModule(dev, &smCi, nullptr, &sm) == VK_SUCCESS);

    VkComputePipelineCreateInfo cpCi{};
    cpCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpCi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpCi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpCi.stage.module = sm;
    cpCi.stage.pName = "mainClientInline";
    cpCi.layout = pipeLayout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    REQUIRE(tbl.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpCi, nullptr, &pipeline) == VK_SUCCESS);

    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7};
    VkDescriptorPoolCreateInfo dpCi{};
    dpCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCi.maxSets = 1;
    dpCi.poolSizeCount = 1;
    dpCi.pPoolSizes = &poolSize;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    REQUIRE(tbl.vkCreateDescriptorPool(dev, &dpCi, nullptr, &descPool) == VK_SUCCESS);

    VkDescriptorSetAllocateInfo dsAi{};
    dsAi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAi.descriptorPool = descPool;
    dsAi.descriptorSetCount = 1;
    dsAi.pSetLayouts = &dsl;
    VkDescriptorSet descSet = VK_NULL_HANDLE;
    REQUIRE(tbl.vkAllocateDescriptorSets(dev, &dsAi, &descSet) == VK_SUCCESS);

    const BufferSlice boundSlices[7] = {
        vkNet.encodingSlicesBuffer(),
        vkNet.gridLevelsBuffer(),
        vkNet.encodingParamsHalfBuffer(true),
        vkNet.mlpLayerDescsBuffer(),
        vkNet.mlpFp16WeightsBuffer(true),
        inferInBuf.slice(),
        inlineOutBuf.slice()
    };

    VkDescriptorBufferInfo bufInfos[7]{};
    VkWriteDescriptorSet writes[7]{};
    for (uint32_t i = 0; i < 7; ++i) {
        bufInfos[i] = {boundSlices[i].buffer, boundSlices[i].offset, boundSlices[i].size};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufInfos[i];
    }
    tbl.vkUpdateDescriptorSets(dev, 7, writes, 0, nullptr);

    ClientInlinePushConstants pc{};
    pc.sampleCount = kInferN;
    pc.inputDim = inDim;
    pc.sliceCount = static_cast<uint32_t>(cfg.encoding.slices.size());
    pc.paddedEncodedDim = vkNet.encodedDim();
    pc.numLayers = cfg.mlp.hiddenLayers + 1u;
    pc.outputDim = outDim;
    pc.leakySlope = cfg.mlp.leakyReluAlpha;
    pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &descSet, 0, nullptr);
        tbl.vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, (kInferN + 63u) / 64u, 1, 1);
    }).ok());

    std::vector<float> refOut(kInferN * outDim), inlineOut(kInferN * outDim);
    REQUIRE(refOutBuf.downloadHost(refOut.data(), refOut.size() * sizeof(float)).ok());
    REQUIRE(inlineOutBuf.downloadHost(inlineOut.data(), inlineOut.size() * sizeof(float)).ok());

    // Must match CyNNL's own fused FP16 inference virtually bit-for-bit!
    CHECK(maxAbsDiff(refOut, inlineOut) < 1e-4f);

    // Cleanup client Vulkan objects
    tbl.vkDestroyDescriptorPool(dev, descPool, nullptr);
    tbl.vkDestroyPipeline(dev, pipeline, nullptr);
    tbl.vkDestroyShaderModule(dev, sm, nullptr);
    tbl.vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
    tbl.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);

    // Also verify CoopVec BufferSlice accessors when supported
    if (h.ctx().capabilities().supportsCoopVec) {
        VkNetworkCreateInfo cvCi = vci;
        cvCi.inferBackend = ExecutionBackend::GpuCoopVec;
        auto cvRes = VkNetwork::create(h.ctx(), cvCi);
        REQUIRE(cvRes.ok());
        auto& cvNet = cvRes.value();
        CHECK(cvNet.mlpCoopVecLayerDescsBuffer().buffer != VK_NULL_HANDLE);
        CHECK(cvNet.mlpCoopVecWeightsBuffer(true).buffer != VK_NULL_HANDLE);
        CHECK(cvNet.mlpCoopVecWeightsBuffer(false).buffer != VK_NULL_HANDLE);
        CHECK(cvNet.mlpCoopVecBiasesBuffer(true).buffer != VK_NULL_HANDLE);
        CHECK(cvNet.mlpCoopVecBiasesBuffer(false).buffer != VK_NULL_HANDLE);
    }
}
