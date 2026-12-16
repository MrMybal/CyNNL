// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.4 host contract: allocation callbacks, device memory accounting, cooperative paths disabled
// by the host, SPIR-V given by the host (SpirvLibrary), backend names.

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/shader_source.hpp"
#include "vk_test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;


namespace {

NetworkConfig makeConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeGrid2D(4, 2, 4, 1.8f);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.loss = LossType::L2;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 1e-2f;
    cfg.seed = 7;
    return cfg;
}

// Counting host allocator: every live allocation is tracked so the test can check the balance.
struct CountingAllocator {
    std::mutex mutex;
    std::unordered_map<void*, size_t> live;
    std::atomic<uint64_t> allocations{0};
    std::atomic<uint64_t> frees{0};
    std::atomic<uint64_t> reallocations{0};

    static void* alignedAlloc(size_t size, size_t alignment) {
        alignment = alignment < alignof(std::max_align_t) ? alignof(std::max_align_t) : alignment;
#if defined(_WIN32)
        return _aligned_malloc(size, alignment);
#else
        const size_t rounded = (size + alignment - 1) / alignment * alignment;
#if defined(__ANDROID__) && __ANDROID_API__ < 28
        // Bionic has aligned_alloc from API 28 only.
        void* block = nullptr;
        return posix_memalign(&block, alignment, rounded) == 0 ? block : nullptr;
#else
        return std::aligned_alloc(alignment, rounded);
#endif
#endif
    }
    static void alignedFree(void* p) {
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    static VKAPI_ATTR void* VKAPI_CALL allocate(void* user, size_t size, size_t alignment,
                                                VkSystemAllocationScope) {
        auto* self = static_cast<CountingAllocator*>(user);
        void* p = alignedAlloc(size == 0 ? 1 : size, alignment);
        if (p != nullptr) {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->live[p] = size;
            self->allocations.fetch_add(1);
        }
        return p;
    }
    static VKAPI_ATTR void* VKAPI_CALL reallocate(void* user, void* original, size_t size, size_t alignment,
                                                  VkSystemAllocationScope scope) {
        auto* self = static_cast<CountingAllocator*>(user);
        if (original == nullptr) {
            return allocate(user, size, alignment, scope);
        }
        if (size == 0) {
            free(user, original);
            return nullptr;
        }
        size_t oldSize = 0;
        {
            std::lock_guard<std::mutex> lock(self->mutex);
            oldSize = self->live[original];
        }
        void* p = alignedAlloc(size, alignment);
        if (p == nullptr) {
            return nullptr;
        }
        std::memcpy(p, original, oldSize < size ? oldSize : size);
        {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->live.erase(original);
            self->live[p] = size;
        }
        alignedFree(original);
        self->reallocations.fetch_add(1);
        return p;
    }
    static VKAPI_ATTR void VKAPI_CALL free(void* user, void* memory) {
        if (memory == nullptr) {
            return;
        }
        auto* self = static_cast<CountingAllocator*>(user);
        {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->live.erase(memory);
        }
        alignedFree(memory);
        self->frees.fetch_add(1);
    }

    VkAllocationCallbacks callbacks() {
        VkAllocationCallbacks cb{};
        cb.pUserData = this;
        cb.pfnAllocation = &allocate;
        cb.pfnReallocation = &reallocate;
        cb.pfnFree = &free;
        return cb;
    }
    size_t liveCount() {
        std::lock_guard<std::mutex> lock(mutex);
        return live.size();
    }
};

std::vector<float> runInference(const VkContext& ctx, HeadlessHost& host, VkNetwork& net,
                                const std::vector<float>& inputs, uint32_t n, uint32_t outDim) {
    auto inRes = GpuBuffer::create(ctx, inputs.size() * sizeof(float),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    auto outRes = GpuBuffer::create(ctx, static_cast<VkDeviceSize>(n) * outDim * sizeof(float),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(inRes.ok());
    REQUIRE(outRes.ok());
    REQUIRE(inRes.value().uploadHost(inputs.data(), inputs.size() * sizeof(float)).ok());
    Status recorded = Status::success();
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        recorded = net.recordInfer(cmd, inRes.value().slice(), outRes.value().slice(), n);
    }).ok());
    REQUIRE_MESSAGE(recorded.ok(), recorded.message);
    std::vector<float> out(static_cast<size_t>(n) * outDim);
    REQUIRE(outRes.value().downloadHost(out.data(), out.size() * sizeof(float)).ok());
    return out;
}

std::vector<float> makeInputs(uint32_t n) {
    std::vector<float> in(static_cast<size_t>(n) * 2);
    for (uint32_t i = 0; i < n; ++i) {
        in[i * 2 + 0] = 0.03f + 0.94f * static_cast<float>(i % 17) / 16.0f;
        in[i * 2 + 1] = 0.03f + 0.94f * static_cast<float>(i % 13) / 12.0f;
    }
    return in;
}

} // namespace

TEST_CASE("v0.4: backend names are stable") {
    CHECK(std::string(executionBackendName(ExecutionBackend::CpuRef)) == "cpu-ref");
    CHECK(std::string(executionBackendName(ExecutionBackend::GpuFp16)) == "fp16");
    CHECK(std::string(executionBackendName(ExecutionBackend::GpuDp4a)) == "dp4a");
    CHECK(std::string(executionBackendName(ExecutionBackend::GpuCoopMat)) == "coopmat");
    CHECK(std::string(executionBackendName(ExecutionBackend::GpuCoopVec)) == "coopvec");
    CHECK(std::string(executionBackendName(ExecutionBackend::Auto)) == "auto");
}

TEST_CASE("v0.4: program list and embedded SPIR-V") {
    const auto programs = spirvPrograms();
    REQUIRE(programs.size() >= 30u);
    REQUIRE(findSpirvProgram("mlp_infer_fp16") != nullptr);
    CHECK(std::string(findSpirvProgram("mlp_infer_fp16")->entryPoint) == "mainInferFp16");
    CHECK(findSpirvProgram("no_such_program") == nullptr);
    if (hasEmbeddedSpirv()) {
        for (const auto& p : programs) {
            const auto words = embeddedSpirv(p.name);
            CHECK_MESSAGE(validateSpirv(words, p.name).ok(), p.name);
        }
    }
    const uint32_t bad[5] = {0xdeadbeefu, 0, 0, 0, 0};
    CHECK_FALSE(validateSpirv(bad).ok());
    CHECK_FALSE(validateSpirv({}).ok());
}

TEST_CASE("v0.4: SpirvLibrary loads the build's SPIR-V folder and feeds a VkContext") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const std::filesystem::path dir = librarySpirvDirectory();
    if (dir.empty() || !std::filesystem::exists(dir)) {
        MESSAGE("SPIR-V folder not available, skipped");
        return;
    }

    SpirvLibrary lib;
    auto n = lib.loadDirectory(dir, /*requireAll=*/true);
    REQUIRE_MESSAGE(n.ok(), n.status().message);
    CHECK(n.value() == spirvPrograms().size());
    CHECK(lib.size() == spirvPrograms().size());
    CHECK_FALSE(lib.add("unknown_program", embeddedSpirv("mlp_infer_fp16")).ok());

    // A missing folder with requireAll fails and keeps nothing new.
    SpirvLibrary empty;
    CHECK_FALSE(empty.loadDirectory(dir / "does-not-exist", true).ok());
    CHECK(empty.size() == 0u);

    ExternalVkContext ext = h.host()->externalContext();
    ext.shaderSource = &lib;
    auto ctxRes = VkContext::create(ext);
    REQUIRE_MESSAGE(ctxRes.ok(), ctxRes.status().message);
    const VkContext& ctx = ctxRes.value();
    auto words = ctx.programSpirv("mlp_infer_fp16");
    REQUIRE(words.ok());
    CHECK(words.value().data() == lib.spirv("mlp_infer_fp16").data()); // the host's copy, not the embedded one
    CHECK_FALSE(ctx.programSpirv("no_such_program").ok());

    // A network created from the host's SPIR-V matches one created from the embedded SPIR-V.
    const NetworkConfig cfg = makeConfig();
    auto cpu = CpuNetwork::create(cfg);
    REQUIRE(cpu.ok());
    constexpr uint32_t N = 128;
    VkNetworkCreateInfo ci{cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    ci.enableTraining = false;
    auto netA = VkNetwork::create(ctx, ci);
    auto netB = VkNetwork::create(h.ctx(), ci);
    REQUIRE(netA.ok());
    REQUIRE(netB.ok());
    REQUIRE(netA.value().uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());
    REQUIRE(netB.value().uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());
    const auto in = makeInputs(N);
    const auto a = runInference(ctx, *h.host(), netA.value(), in, N, 3);
    const auto b = runInference(h.ctx(), *h.host(), netB.value(), in, N, 3);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

TEST_CASE("v0.4: allocation callbacks and device memory accounting") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    CountingAllocator counter;
    const VkAllocationCallbacks cb = counter.callbacks();
    {
        ExternalVkContext ext = h.host()->externalContext();
        ext.allocationCallbacks = &cb;
        auto ctxRes = VkContext::create(ext);
        REQUIRE_MESSAGE(ctxRes.ok(), ctxRes.status().message);
        const VkContext& ctx = ctxRes.value();
        CHECK(ctx.allocationCallbacks() == &cb);
        CHECK(ctx.deviceMemoryStats().allocatedBytes == 0u);
        CHECK(ctx.deviceMemoryStats().allocationCount == 0u);

        const NetworkConfig cfg = makeConfig();
        auto cpu = CpuNetwork::create(cfg);
        REQUIRE(cpu.ok());
        {
            constexpr uint32_t N = 256;
            VkNetworkCreateInfo ci{cfg, N, ExecutionBackend::Auto, ExecutionBackend::Auto};
            auto net = VkNetwork::create(ctx, ci);
            REQUIRE_MESSAGE(net.ok(), net.status().message);
            REQUIRE(net.value().uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());
            const DeviceMemoryStats live = ctx.deviceMemoryStats();
            CHECK(live.allocatedBytes > 0u);
            CHECK(live.allocationCount > 0u);
            CHECK(live.peakBytes >= live.allocatedBytes);
            CHECK(counter.allocations.load() > 0u); // pipelines, layouts, buffers... went through the host

            const auto out = runInference(ctx, *h.host(), net.value(), makeInputs(N), N, 3);
            for (float v : out) {
                CHECK(std::isfinite(v));
            }
        }
        // Every network object is gone: nothing left on the device.
        const DeviceMemoryStats after = ctx.deviceMemoryStats();
        CHECK(after.allocatedBytes == 0u);
        CHECK(after.allocationCount == 0u);
        CHECK(after.peakBytes > 0u);
    }
    // The context is gone too: every host allocation the driver made through the callbacks is freed.
    CHECK(counter.liveCount() == 0u);
}

TEST_CASE("v0.4: the host disables the cooperative paths") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const HardwareCapabilities& full = h.ctx().capabilities();

    ExternalVkContext ext = h.host()->externalContext();
    ext.disableCooperativeVector = true;
    ext.disableCooperativeMatrix = true;
    auto ctxRes = VkContext::create(ext);
    REQUIRE_MESSAGE(ctxRes.ok(), ctxRes.status().message);
    const VkContext& ctx = ctxRes.value();
    const HardwareCapabilities& caps = ctx.capabilities();
    CHECK_FALSE(caps.supportsCoopVec);
    CHECK_FALSE(caps.supportsCoopMat);
    CHECK(caps.coopVecDisabledByHost == full.supportsCoopVec);
    CHECK(caps.coopMatDisabledByHost == full.supportsCoopMat);

    const NetworkConfig cfg = makeConfig();
    auto cpu = CpuNetwork::create(cfg);
    REQUIRE(cpu.ok());
    constexpr uint32_t N = 128;
    VkNetworkCreateInfo ci{cfg, N, ExecutionBackend::Auto, ExecutionBackend::Auto};
    auto fallback = VkNetwork::create(ctx, ci);
    REQUIRE_MESSAGE(fallback.ok(), fallback.status().message);
    CHECK(fallback.value().activeInferBackend() != ExecutionBackend::GpuCoopVec);
    CHECK(fallback.value().activeInferBackend() != ExecutionBackend::GpuCoopMat);
    CHECK(fallback.value().activeTrainBackend() != ExecutionBackend::GpuCoopMat);
    MESSAGE("forced fallback path: infer=", std::string(executionBackendName(fallback.value().activeInferBackend())),
            " train=", std::string(executionBackendName(fallback.value().activeTrainBackend())));

    // Asking explicitly for a disabled path falls back (FP16 here, CoopMat being disabled too).
    {
        VkNetworkCreateInfo forced = ci;
        forced.inferBackend = ExecutionBackend::GpuCoopVec;
        auto net = VkNetwork::create(ctx, forced);
        REQUIRE(net.ok());
        CHECK(net.value().activeInferBackend() == ExecutionBackend::GpuFp16);
    }

    // The same weights give the same answer on the cooperative path (when the device has one) and
    // on the fallback: one model, both paths.
    auto best = VkNetwork::create(h.ctx(), ci);
    REQUIRE(best.ok());
    MESSAGE("device path: infer=", std::string(executionBackendName(best.value().activeInferBackend())));
    REQUIRE(fallback.value().uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());
    REQUIRE(best.value().uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());
    const auto in = makeInputs(N);
    const auto a = runInference(ctx, *h.host(), fallback.value(), in, N, 3);
    const auto b = runInference(h.ctx(), *h.host(), best.value(), in, N, 3);
    float maxDiff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(a[i] - b[i]));
    }
    CHECK(maxDiff < 5e-2f);
}
