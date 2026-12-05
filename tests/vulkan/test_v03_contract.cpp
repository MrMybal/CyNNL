// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.3 integration contract: GPU-side step state, zero-sample steps, unaligned indirect counts,
// dispatch folding, descriptor arena without push descriptors, CoopMat with outputDim > hidden,
// argument validation.

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <cmath>
#include <cstring>
#include <string>
#include <span>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

NetworkConfig makeGridConfig(uint32_t hidden = 32, uint32_t outputDim = 3) {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeGrid2D(4, 2, 4, 1.8f);
    cfg.mlp.hiddenWidth = hidden;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = outputDim;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.loss = LossType::L2;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 2e-2f;
    cfg.optimizer.encodingLearningRate = 3e-2f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.optimizer.lossScale = 128.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.95f;
    cfg.seed = 7;
    return cfg;
}

void makeData(uint32_t n, uint32_t outputDim, std::vector<float>& in, std::vector<float>& tgt, uint64_t seed) {
    in.resize(static_cast<size_t>(n) * 2);
    tgt.resize(static_cast<size_t>(n) * outputDim);
    Rng rng(seed);
    for (uint32_t i = 0; i < n; ++i) {
        const float u = rng.nextUniform(0.02f, 0.98f);
        const float v = rng.nextUniform(0.02f, 0.98f);
        in[i * 2 + 0] = u;
        in[i * 2 + 1] = v;
        for (uint32_t o = 0; o < outputDim; ++o) {
            tgt[static_cast<size_t>(i) * outputDim + o] =
                0.5f + 0.4f * std::sin(6.283185f * (u + 0.1f * static_cast<float>(o))) * std::cos(3.141592f * v);
        }
    }
}

std::vector<float> readFloats(const GpuBuffer& buf, size_t count) {
    std::vector<float> out(count);
    REQUIRE(buf.downloadHost(out.data(), count * sizeof(float)).ok());
    return out;
}

float maxAbsDiff(std::span<const float> a, std::span<const float> b) {
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

} // namespace

TEST_CASE("Vulkan v0.3: GPU step state, zero-sample steps are bit-exact no-ops") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NetworkConfig cfg = makeGridConfig();
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
    auto& cpuNet = cpuRes.value();

    constexpr uint32_t N = 256;
    VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

    std::vector<float> inputs, targets;
    makeData(N, 3, inputs, targets, 11);
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);
    const std::vector<uint32_t> zeroCount = {0u, 0u, 0u, 0u};
    auto zeroCountBuf = h.makeHostStorageBuffer(zeroCount, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);

    // 5 real steps, recorded in ONE command buffer (successive calls rely on the entry barriers).
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int i = 0; i < 5; ++i) {
            CHECK(vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
        }
    }).ok());
    for (int i = 0; i < 5; ++i) cpuNet.trainStep(inputs, targets, N);

    auto st5 = vkNet.readTrainState(h.queue(), h.commandPool());
    REQUIRE(st5.ok());
    CHECK(st5.value().mlpStep == 5u);
    CHECK(st5.value().encodingStep == 5u);
    CHECK(st5.value().lastStepApplied);
    CHECK(st5.value().lastSampleCount == N);
    CHECK(cpuNet.mlpOptimStates()[0].step == 5u);

    auto snapA = CpuNetwork::create(cfg);
    REQUIRE(snapA.ok());
    REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), snapA.value()).ok());
    CHECK(snapA.value().mlpOptimStates()[0].step == 5u);

    // 10 zero-sample steps: 5 direct (sampleCount = 0) + 5 indirect (count buffer = 0).
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int i = 0; i < 5; ++i) {
            CHECK(vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), 0u).ok());
            CHECK(vkNet.recordTrainStepIndirect(cmd, inBuf.slice(), tgtBuf.slice(),
                                                zeroCountBuf.slice(0, 4), N).ok());
        }
    }).ok());

    auto st15 = vkNet.readTrainState(h.queue(), h.commandPool());
    REQUIRE(st15.ok());
    CHECK(st15.value().mlpStep == 5u);
    CHECK(st15.value().encodingStep == 5u);
    CHECK_FALSE(st15.value().lastStepApplied);
    CHECK(st15.value().lastSampleCount == 0u);

    auto snapB = CpuNetwork::create(cfg);
    REQUIRE(snapB.ok());
    REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), snapB.value()).ok());
    CHECK(std::memcmp(snapA.value().mlpMasterParams().data(), snapB.value().mlpMasterParams().data(),
                      snapA.value().mlpMasterParams().size() * sizeof(float)) == 0);
    CHECK(std::memcmp(snapA.value().mlpEmaParams().data(), snapB.value().mlpEmaParams().data(),
                      snapA.value().mlpEmaParams().size() * sizeof(float)) == 0);
    CHECK(std::memcmp(snapA.value().encMasterParams().data(), snapB.value().encMasterParams().data(),
                      snapA.value().encMasterParams().size() * sizeof(float)) == 0);
    CHECK(std::memcmp(snapA.value().mlpOptimStates()[0].m.data(), snapB.value().mlpOptimStates()[0].m.data(),
                      snapA.value().mlpOptimStates()[0].m.size() * sizeof(float)) == 0);
    CHECK(snapB.value().mlpOptimStates()[0].step == 5u);

    // The GPU still tracks the CPU after the no-op steps (Adam bias correction uses the GPU step).
    float cpuLoss = 0.0f;
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        CHECK(vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
    }).ok());
    cpuLoss = cpuNet.trainStep(inputs, targets, N);
    auto gl = vkNet.readLastLoss(h.queue(), h.commandPool());
    REQUIRE(gl.ok());
    CHECK(std::fabs(gl.value() - cpuLoss) < 2e-3f);
    auto st16 = vkNet.readStepCount(h.queue(), h.commandPool());
    REQUIRE(st16.ok());
    CHECK(st16.value() == 6u);

    // Asynchronous loss readback into a host buffer.
    auto lossDst = h.makeEmptyHostStorageBuffer(16);
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        CHECK(vkNet.recordLossReadback(cmd, lossDst.slice(0, 4)).ok());
        h.ctx().barrierToHost(cmd);
    }).ok());
    CHECK(readFloats(lossDst, 1)[0] == gl.value());
    CHECK(vkNet.lossBuffer().size == sizeof(float));
    CHECK(vkNet.trainStateBuffer().size == 256u);
}

TEST_CASE("Vulkan v0.3: indirect count at an unaligned offset and dispatch folding") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NetworkConfig cfg = makeGridConfig(32, 3);
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
    auto& cpuNet = cpuRes.value();

    constexpr uint32_t N = 4096;
    for (bool fused : {true, false}) {
        CAPTURE(fused);
        VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
        vci.enableFusedInference = fused;
        auto vkRes = VkNetwork::create(h.ctx(), vci);
        REQUIRE(vkRes.ok());
        auto& vkNet = vkRes.value();
        REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

        std::vector<float> inputs, targets;
        makeData(N, 3, inputs, targets, 23);
        auto inBuf = h.makeHostStorageBuffer(inputs);
        auto outRef = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
        auto outInd = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
        auto outFold = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
        auto outFoldInd = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
        // Count at byte offset 12: not a multiple of minStorageBufferOffsetAlignment.
        const std::vector<uint32_t> counts = {0xDEADu, 0xBEEFu, 7u, N - 5u, 0u, 0u, 0u, 0u};
        auto countBuf = h.makeHostStorageBuffer(counts, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);

        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            CHECK(vkNet.recordInfer(cmd, inBuf.slice(), outRef.slice(), N).ok());
            CHECK(vkNet.recordInferIndirect(cmd, inBuf.slice(), outInd.slice(), countBuf.slice(12, 4), N).ok());
            h.ctx().barrierToHost(cmd);
        }).ok());

        // Folding: pretend the device only allows 4 workgroups in X.
        setMaxGroupCountXOverrideForTesting(4u);
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            CHECK(vkNet.recordInfer(cmd, inBuf.slice(), outFold.slice(), N).ok());
            CHECK(vkNet.recordInferIndirect(cmd, inBuf.slice(), outFoldInd.slice(), countBuf.slice(12, 4), N).ok());
            h.ctx().barrierToHost(cmd);
        }).ok());
        setMaxGroupCountXOverrideForTesting(0u);

        const auto ref = readFloats(outRef, N * 3);
        const auto ind = readFloats(outInd, N * 3);
        const auto fold = readFloats(outFold, N * 3);
        const auto foldInd = readFloats(outFoldInd, N * 3);
        const size_t valid = static_cast<size_t>(N - 5u) * 3u;
        CHECK(maxAbsDiff(std::vector<float>(ref.begin(), ref.begin() + valid),
                         std::vector<float>(ind.begin(), ind.begin() + valid)) == 0.0f);
        // Samples past the indirect count are untouched (zero-initialised buffer).
        bool tailUntouched = true;
        for (size_t i = valid; i < ind.size(); ++i) tailUntouched = tailUntouched && (ind[i] == 0.0f);
        CHECK(tailUntouched);
        CHECK(maxAbsDiff(ref, fold) == 0.0f);
        CHECK(maxAbsDiff(ind, foldInd) == 0.0f);
    }

    const auto f = foldGroupCount(h.ctx().limits(), 100000u);
    CHECK(static_cast<uint64_t>(f[0]) * f[1] >= 100000u);
    CHECK(f[0] <= h.ctx().limits().maxComputeWorkGroupCount[0]);
    const auto z = foldGroupCount(h.ctx().limits(), 0u);
    CHECK(z[0] == 0u);
}

TEST_CASE("Vulkan v0.3: descriptor arena without push descriptors (1000+ distinct calls, 3 frames in flight)") {
    HeadlessHostOptions opt{};
    opt.features.pushDescriptor = false;
    auto hostRes = HeadlessHost::create(opt);
    REQUIRE_MESSAGE(hostRes.ok(), hostRes.status().message);
    auto& host = *hostRes.value();
    CHECK_FALSE(host.ctx().capabilities().supportsPushDescriptor);

    const NetworkConfig cfg = makeGridConfig(32, 3);
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
    auto& cpuNet = cpuRes.value();

    constexpr uint32_t kCalls = 1200;
    constexpr uint32_t kPer = 64; // samples per call; 64 * 3 * 4 = 768 B: every offset is 256-aligned
    VkNetworkCreateInfo vci{cfg, kPer, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    vci.maxFramesInFlight = 3;
    auto vkRes = VkNetwork::create(host.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    CHECK(vkNet.maxFramesInFlight() == 3u);
    REQUIRE(vkNet.uploadFromCpu(host.queue(), host.commandPool(), cpuNet).ok());

    std::vector<float> inputs, targets;
    makeData(kCalls * kPer, 3, inputs, targets, 99);
    auto makeBuf = [&](const std::vector<float>& d) {
        auto r = GpuBuffer::create(host.ctx(), d.size() * sizeof(float),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        REQUIRE(r.ok());
        auto b = std::move(r.value());
        REQUIRE(b.uploadHost(d.data(), d.size() * sizeof(float)).ok());
        return b;
    };
    auto inBuf = makeBuf(inputs);
    auto outBuf = makeBuf(std::vector<float>(static_cast<size_t>(kCalls) * kPer * 3, 0.0f));

    // 3 frames, 400 distinct (offset) bindings each, one command buffer per frame.
    for (uint32_t frame = 0; frame < 3; ++frame) {
        vkNet.beginFrame(frame);
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            for (uint32_t c = frame * (kCalls / 3); c < (frame + 1) * (kCalls / 3); ++c) {
                const BufferSlice in = inBuf.slice(static_cast<VkDeviceSize>(c) * kPer * 2 * sizeof(float),
                                                   kPer * 2 * sizeof(float));
                const BufferSlice out = outBuf.slice(static_cast<VkDeviceSize>(c) * kPer * 3 * sizeof(float),
                                                     kPer * 3 * sizeof(float));
                CHECK(vkNet.recordInfer(cmd, in, out, kPer).ok());
            }
            host.ctx().barrierToHost(cmd);
        }).ok());
    }

    std::vector<float> gpu(static_cast<size_t>(kCalls) * kPer * 3);
    REQUIRE(outBuf.downloadHost(gpu.data(), gpu.size() * sizeof(float)).ok());
    std::vector<float> cpu(gpu.size());
    cpuNet.infer(inputs, cpu, kCalls * kPer, true);
    CHECK(maxAbsDiff(cpu, gpu) < 2e-2f);
    CHECK(host.validationErrorCount() == 0u);
}

TEST_CASE("Vulkan v0.3: CoopMat training with outputDim > hiddenWidth") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    if (!h.ctx().capabilities().canUseCoopMat16x16x16 || !h.ctx().capabilities().coopMatSupportsFp32Accum) {
        MESSAGE("CoopMat training unsupported on this device: skipped");
        return;
    }

    NetworkConfig cfg = makeGridConfig(16, 32); // align16(out) = 32 > hidden = 16
    cfg.optimizer.learningRate = 1e-2f;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
    auto& cpuNet = cpuRes.value();

    constexpr uint32_t N = 512;
    VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuCoopMat, ExecutionBackend::GpuCoopMat};
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    REQUIRE(vkNet.activeTrainBackend() == ExecutionBackend::GpuCoopMat);
    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

    std::vector<float> inputs, targets;
    makeData(N, 32, inputs, targets, 5);
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);

    float cpuLoss = 0.0f;
    float gpuLoss = 0.0f;
    for (int step = 0; step < 8; ++step) {
        cpuLoss = cpuNet.trainStep(inputs, targets, N);
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            CHECK(vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
        }).ok());
        auto gl = vkNet.readLastLoss(h.queue(), h.commandPool());
        REQUIRE(gl.ok());
        gpuLoss = gl.value();
    }
    INFO("cpuLoss=" << cpuLoss << " gpuLoss=" << gpuLoss);
    CHECK(std::isfinite(gpuLoss));
    CHECK(std::fabs(cpuLoss - gpuLoss) < 1.5e-2f + 0.05f * cpuLoss);

    auto outBuf = h.makeEmptyHostStorageBuffer(N * 32 * sizeof(float));
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        CHECK(vkNet.recordInfer(cmd, inBuf.slice(), outBuf.slice(), N).ok());
        h.ctx().barrierToHost(cmd);
    }).ok());
    std::vector<float> cpuOut(N * 32);
    auto dl = CpuNetwork::create(cfg);
    REQUIRE(dl.ok());
    REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), dl.value()).ok());
    dl.value().infer(inputs, cpuOut, N, true);
    CHECK(maxAbsDiff(cpuOut, readFloats(outBuf, N * 32)) < 5e-2f);
}

TEST_CASE("Vulkan v0.3: argument validation") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NetworkConfig cfg = makeGridConfig();
    cfg.networkCount = 2;
    VkNetworkCreateInfo vci{cfg, 64, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    vci.enableTraining = false;
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();

    auto inBuf = h.makeEmptyHostStorageBuffer(64 * 2 * sizeof(float));
    auto outBuf = h.makeEmptyHostStorageBuffer(64 * 3 * sizeof(float));
    auto countBuf = h.makeEmptyHostStorageBuffer(16);
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        CHECK_FALSE(vkNet.recordInfer(cmd, inBuf.slice(), outBuf.slice(), 64, true, 2).ok());
        CHECK(vkNet.recordInfer(cmd, inBuf.slice(), outBuf.slice(), 64, true, 1).ok());
        CHECK_FALSE(vkNet.recordTrainStep(cmd, inBuf.slice(), outBuf.slice(), 64).ok());
        CHECK_FALSE(vkNet.recordInferIndirect(cmd, inBuf.slice(), outBuf.slice(), countBuf.slice(2, 4), 64).ok());
    }).ok());

}

TEST_CASE("Vulkan v0.3: split train API with an external L2 gradient matches recordTrainStep(L2)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    for (ExecutionBackend backend : {ExecutionBackend::GpuFp16, ExecutionBackend::GpuCoopMat}) {
        CAPTURE(static_cast<int>(backend));
        const NetworkConfig cfg = makeGridConfig(32, 3);
        auto cpuRes = CpuNetwork::create(cfg);
        REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);

        constexpr uint32_t N = 256;
        VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuFp16, backend};
        auto refRes = VkNetwork::create(h.ctx(), vci);
        auto extRes = VkNetwork::create(h.ctx(), vci);
        REQUIRE(refRes.ok());
        REQUIRE(extRes.ok());
        auto& ref = refRes.value();
        auto& ext = extRes.value();
        if (ext.activeTrainBackend() != backend) {
            MESSAGE("backend unavailable on this device: skipped");
            continue;
        }
        REQUIRE(ref.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());
        REQUIRE(ext.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

        std::vector<float> inputs, targets;
        makeData(N, 3, inputs, targets, 314);
        auto inBuf = h.makeHostStorageBuffer(inputs);
        auto tgtBuf = h.makeHostStorageBuffer(targets);
        auto outBuf = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
        auto gradBuf = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));

        for (int step = 0; step < 4; ++step) {
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                CHECK(ref.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
                CHECK(ext.recordTrainForward(cmd, inBuf.slice(), outBuf.slice(), N).ok());
                h.ctx().barrierToHost(cmd);
            }).ok());
            const auto out = readFloats(outBuf, N * 3);
            std::vector<float> grad(N * 3);
            const float invN = 1.0f / static_cast<float>(N * 3);
            for (size_t i = 0; i < grad.size(); ++i) grad[i] = 2.0f * (out[i] - targets[i]) * invN;
            REQUIRE(gradBuf.uploadHost(grad.data(), grad.size() * sizeof(float)).ok());
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                CHECK(ext.recordTrainBackward(cmd, inBuf.slice(), gradBuf.slice(), N).ok());
            }).ok());
        }

        auto a = CpuNetwork::create(cfg);
        auto b = CpuNetwork::create(cfg);
        REQUIRE(a.ok());
        REQUIRE(b.ok());
        REQUIRE(ref.downloadToCpu(h.queue(), h.commandPool(), a.value()).ok());
        REQUIRE(ext.downloadToCpu(h.queue(), h.commandPool(), b.value()).ok());
        // CoopMat keeps dPre in FP16 and accumulates dW with float atomics (order-dependent), so a
        // 1-ulp difference in dL/dOut may round differently; a wrong scale would be off by >= 1e-2.
        const float tol = (backend == ExecutionBackend::GpuCoopMat) ? 3e-3f : 1e-4f;
        CHECK(maxAbsDiff(a.value().mlpMasterParams(), b.value().mlpMasterParams()) < tol);
        CHECK(maxAbsDiff(a.value().encMasterParams(), b.value().encMasterParams()) < tol);
        auto sa = ref.readStepCount(h.queue(), h.commandPool());
        auto sb = ext.readStepCount(h.queue(), h.commandPool());
        REQUIRE(sa.ok());
        REQUIRE(sb.ok());
        CHECK(sa.value() == 4u);
        CHECK(sb.value() == 4u);
    }
}

namespace {
float maxRelDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]) / std::max({1.0f, std::fabs(a[i]), std::fabs(b[i])}));
    }
    return m;
}

void runBackendSweep(const NetworkConfig& cfg, const std::vector<float>& inputs, uint32_t n, const char* what) {
    auto& h = VkTestHarness::shared();
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
    auto& cpuNet = cpuRes.value();
    const uint32_t outDim = cfg.mlp.outputDim;
    std::vector<float> cpuFp16(static_cast<size_t>(n) * outDim);
    std::vector<float> cpuInt8(static_cast<size_t>(n) * outDim);
    cpuNet.infer(inputs, cpuFp16, n, false, CpuPrecisionMode::Fp16Emulated);
    cpuNet.infer(inputs, cpuInt8, n, false, CpuPrecisionMode::Int8Dp4aEmulated);
    for (float v : cpuFp16) REQUIRE(std::isfinite(v));
    auto inBuf = h.makeHostStorageBuffer(inputs);

    for (ExecutionBackend backend : {ExecutionBackend::GpuFp16, ExecutionBackend::GpuDp4a,
                                     ExecutionBackend::GpuCoopMat, ExecutionBackend::GpuCoopVec}) {
        for (bool fused : {true, false}) {
            VkNetworkCreateInfo vci{cfg, n, backend, ExecutionBackend::GpuFp16};
            vci.enableTraining = false;
            vci.enableFusedInference = fused;
            auto vkRes = VkNetwork::create(h.ctx(), vci);
            REQUIRE_MESSAGE(vkRes.ok(), vkRes.status().message);
            auto& vkNet = vkRes.value();
            REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());
            auto outBuf = h.makeEmptyHostStorageBuffer(static_cast<VkDeviceSize>(n) * outDim * sizeof(float));
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                CHECK(vkNet.recordInfer(cmd, inBuf.slice(), outBuf.slice(), n, false).ok());
                h.ctx().barrierToHost(cmd);
            }).ok());
            const auto gpu = readFloats(outBuf, static_cast<size_t>(n) * outDim);
            bool finite = true;
            for (float v : gpu) finite = finite && std::isfinite(v);
            const ExecutionBackend active = vkNet.activeInferBackend();
            // Reference per backend, as in cynnl/core/parity.hpp: DP4a vs the INT8 emulation.
            const bool dp4a = (active == ExecutionBackend::GpuDp4a);
            const float tol = dp4a ? 1e-1f : 5e-2f;
            const float err = maxRelDiff(dp4a ? cpuInt8 : cpuFp16, gpu);
            INFO(std::string(what) << " backend=" << static_cast<int>(backend) << " active=" << static_cast<int>(active)
                      << " fused=" << fused << " relErr=" << err);
            CHECK(finite);
            CHECK(err < tol);
        }
    }
}
} // namespace

TEST_CASE("Vulkan v0.3: hidden width 48 on every backend") {
    REQUIRE(VkTestHarness::shared().ok());
    NetworkConfig cfg = makeGridConfig(48, 3);
    cfg.ema.enabled = false;
    std::vector<float> in, tgt;
    makeData(512, 3, in, tgt, 8);
    runBackendSweep(cfg, in, 512, "width48");
}

TEST_CASE("Vulkan v0.3: non-finite inputs and exact Frequency reduction on every backend") {
    REQUIRE(VkTestHarness::shared().ok());
    // Composite: Frequency (16 octaves, |x| up to 300) on dims 0..1 + Grid2D on dims 2..3.
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(
        4, {EncodingSlice{0, EncodingConfig::makeFrequency(2, 16, true)},
            EncodingSlice{2, EncodingConfig::makeGrid2D(4, 2, 4, 1.8f)}});
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.ema.enabled = false;
    cfg.seed = 3;

    constexpr uint32_t N = 512;
    std::vector<float> inputs(N * 4);
    Rng rng(77);
    for (uint32_t i = 0; i < N; ++i) {
        inputs[i * 4 + 0] = rng.nextUniform(-300.0f, 300.0f);
        inputs[i * 4 + 1] = rng.nextUniform(-1.0f, 1.0f);
        inputs[i * 4 + 2] = rng.nextUniform(0.0f, 1.0f);
        inputs[i * 4 + 3] = rng.nextUniform(0.0f, 1.0f);
    }
    runBackendSweep(cfg, inputs, N, "frequency");
    const float bad[] = {std::nanf(""), INFINITY, -INFINITY};
    for (uint32_t i = 0; i < N; i += 7) inputs[i * 4 + (i % 4)] = bad[i % 3];
    runBackendSweep(cfg, inputs, N, "nonfinite");
}

TEST_CASE("Vulkan v0.3: non-blocking weight readback, layer upload and reinitialize") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NetworkConfig cfg = makeGridConfig(32, 3);
    cfg.networkCount = 2;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
    auto& cpuNet = cpuRes.value();

    constexpr uint32_t N = 256;
    VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuCoopMat, ExecutionBackend::GpuFp16};
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

    std::vector<float> inputs, targets;
    makeData(N, 3, inputs, targets, 4);
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int i = 0; i < 3; ++i) CHECK(vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N, 1).ok());
    }).ok());

    // 1. Readback (both sets) == synchronous download.
    const uint64_t bytes = vkNet.weightsReadbackBytes(WeightSet::Both);
    CHECK(bytes == 2 * vkNet.weightsReadbackBytes(WeightSet::Master));
    auto rb = h.makeEmptyHostStorageBuffer(bytes);
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        CHECK(vkNet.recordWeightsReadback(cmd, rb.slice(), WeightSet::Both).ok());
    }).ok());
    std::vector<uint8_t> host(bytes);
    REQUIRE(rb.downloadHost(host.data(), bytes).ok());
    auto viaReadback = CpuNetwork::create(cfg);
    auto viaDownload = CpuNetwork::create(cfg);
    REQUIRE(viaReadback.ok());
    REQUIRE(viaDownload.ok());
    REQUIRE(vkNet.applyWeightsReadback(host.data(), bytes, viaReadback.value(), WeightSet::Both).ok());
    REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), viaDownload.value()).ok());
    CHECK(viaReadback.value().mlpMasterParams() == viaDownload.value().mlpMasterParams());
    CHECK(viaReadback.value().mlpEmaParams() == viaDownload.value().mlpEmaParams());
    CHECK(viaReadback.value().encMasterParams() == viaDownload.value().encMasterParams());
    CHECK_FALSE(vkNet.applyWeightsReadback(host.data(), bytes - 4, viaReadback.value(), WeightSet::Both).ok());
    NetworkConfig other = cfg;
    other.mlp.hiddenWidth = 16;
    auto incompatible = CpuNetwork::create(other);
    REQUIRE(incompatible.ok());
    CHECK_FALSE(vkNet.applyWeightsReadback(host.data(), bytes, incompatible.value(), WeightSet::Both).ok());
    CHECK_FALSE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), incompatible.value()).ok());
    CHECK(vkNet.mlpFloatParamsSlice(1).size == viaDownload.value().mlpMasterParams().size() / 2 * sizeof(float));

    // 2. uploadMlpLayer on network 1, last layer, then inference matches the CPU with the same change.
    auto& ref = viaDownload.value();
    const auto& lay = ref.mlp().layers().back();
    std::vector<float> w(static_cast<size_t>(lay.inDim) * lay.outDim), b(lay.outDim);
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.01f * static_cast<float>(static_cast<int>(i % 17) - 8);
    for (size_t i = 0; i < b.size(); ++i) b[i] = 0.1f * static_cast<float>(i);
    const uint32_t layerIdx = static_cast<uint32_t>(ref.mlp().layers().size() - 1);
    REQUIRE(vkNet.uploadMlpLayer(h.queue(), h.commandPool(), 1, layerIdx, w, b, true).ok());
    const size_t netOff = ref.mlpMasterParams().size() / 2;
    for (auto* params : {&ref.mlpMasterParams(), &ref.mlpEmaParams()}) {
        std::copy(w.begin(), w.end(), params->begin() + netOff + lay.weightOffset);
        std::copy(b.begin(), b.end(), params->begin() + netOff + lay.biasOffset);
    }
    ref.syncDerivedWeights();
    std::vector<float> cpuOut(N * 3);
    ref.infer(inputs, cpuOut, N, true, CpuPrecisionMode::Fp16Emulated, 1);
    auto outBuf = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        CHECK(vkNet.recordInfer(cmd, inBuf.slice(), outBuf.slice(), N, true, 1).ok());
        h.ctx().barrierToHost(cmd);
    }).ok());
    CHECK(maxAbsDiff(cpuOut, readFloats(outBuf, N * 3)) < 5e-2f);
    CHECK_FALSE(vkNet.uploadMlpLayer(h.queue(), h.commandPool(), 1, layerIdx, std::span<const float>(w).first(3), b).ok());

    // 3. reinitialize(seed) == a fresh CpuNetwork with that seed, step counters reset.
    REQUIRE(vkNet.reinitialize(h.queue(), h.commandPool(), 1234).ok());
    NetworkConfig seeded = cfg;
    seeded.seed = 1234;
    auto fresh = CpuNetwork::create(seeded);
    auto back = CpuNetwork::create(cfg);
    REQUIRE(fresh.ok());
    REQUIRE(back.ok());
    REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), back.value()).ok());
    CHECK(back.value().mlpMasterParams() == fresh.value().mlpMasterParams());
    CHECK(back.value().encMasterParams() == fresh.value().encMasterParams());
    auto steps = vkNet.readStepCount(h.queue(), h.commandPool(), 1);
    REQUIRE(steps.ok());
    CHECK(steps.value() == 0u);
}

TEST_CASE("Vulkan v0.3: validateInfer / validateTrainStep and queryRequirements") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const NetworkConfig cfg = makeGridConfig(32, 3);
    VkNetworkCreateInfo vci{cfg, 128, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    vci.enableFusedInference = false;
    vci.maxInferBatchSize = 300;

    auto req = VkNetwork::queryRequirements(h.ctx(), vci);
    REQUIRE(req.ok());
    CHECK(req.value().inferBackend == ExecutionBackend::GpuFp16);
    CHECK(req.value().inputBytesPerSample == 8u);
    CHECK(req.value().outputBytesPerSample == 12u);
    CHECK(req.value().maxInferChunkSamples >= 300u);
    CHECK(req.value().maxTrainBatchSize == 128u);
    CHECK(req.value().deviceBytes > 0u);

    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& net = vkRes.value();
    auto io = h.makeEmptyHostStorageBuffer(4096);
    CHECK(net.validateInfer(io.slice(0, 128 * 8), io.slice(1024, 128 * 12), 128).ok());
    CHECK_FALSE(net.validateInfer(io.slice(0, 128 * 8), io.slice(512, 128 * 12), 128).ok());  // overlap
    CHECK_FALSE(net.validateInfer(io.slice(0, 64), io.slice(1024, 128 * 12), 128).ok());      // too small
    CHECK_FALSE(net.validateInfer(io.slice(4, 1024), io.slice(2048, 128 * 12), 128).ok());    // misaligned
    CHECK_FALSE(net.validateInfer(BufferSlice{}, io.slice(1024, 128 * 12), 128).ok());        // empty
    CHECK(net.validateInfer(BufferSlice{}, BufferSlice{}, 0).ok());                           // no-op
    CHECK(net.validateTrainStep(io.slice(0, 128 * 8), io.slice(1024, 128 * 12), 128).ok());
    CHECK_FALSE(net.validateTrainStep(io.slice(0, 129 * 8), io.slice(2048, 129 * 12), 129).ok()); // > max train
    CHECK_FALSE(net.validateTrainStep(io.slice(0, 128 * 8), io.slice(1024, 128 * 12), 128, 5).ok()); // bad id
}

TEST_CASE("Vulkan v0.3: K train steps with distinct batches in one command buffer match one submit per step") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NetworkConfig cfg = makeGridConfig();
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);

    constexpr uint32_t N = 512;
    constexpr uint32_t K = 16;
    const ExecutionBackend trainBackends[] = {ExecutionBackend::GpuFp16, ExecutionBackend::GpuCoopMat};
    for (ExecutionBackend backend : trainBackends) {
        if (backend == ExecutionBackend::GpuCoopMat && !h.ctx().capabilities().supportsCoopMat) continue;
        CAPTURE(static_cast<int>(backend));
        VkNetworkCreateInfo vci{cfg, N, backend, backend};
        auto batchedRes = VkNetwork::create(h.ctx(), vci);
        auto syncRes = VkNetwork::create(h.ctx(), vci);
        REQUIRE(batchedRes.ok());
        REQUIRE(syncRes.ok());
        auto& batched = batchedRes.value();
        auto& sync = syncRes.value();
        REQUIRE(batched.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());
        REQUIRE(sync.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

        // K distinct batches packed in one buffer pair.
        std::vector<float> allIn, allTgt;
        for (uint32_t k = 0; k < K; ++k) {
            std::vector<float> in, tgt;
            makeData(N, 3, in, tgt, 100 + k);
            allIn.insert(allIn.end(), in.begin(), in.end());
            allTgt.insert(allTgt.end(), tgt.begin(), tgt.end());
        }
        auto inBuf = h.makeHostStorageBuffer(allIn);
        auto tgtBuf = h.makeHostStorageBuffer(allTgt);
        const VkDeviceSize inBytes = VkDeviceSize{N} * 2 * sizeof(float);
        const VkDeviceSize tgtBytes = VkDeviceSize{N} * 3 * sizeof(float);
        auto lossDst = h.makeEmptyHostStorageBuffer(K * 16);

        // Batched: K steps + K asynchronous loss readbacks in ONE command buffer.
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            for (uint32_t k = 0; k < K; ++k) {
                CHECK(batched.recordTrainStep(cmd, inBuf.slice(k * inBytes, inBytes),
                                              tgtBuf.slice(k * tgtBytes, tgtBytes), N).ok());
                CHECK(batched.recordLossReadback(cmd, lossDst.slice(k * 16, 4)).ok());
            }
            h.ctx().barrierToHost(cmd);
        }).ok());

        // Reference: one submit + blocking loss read per step.
        std::vector<float> syncLoss(K);
        for (uint32_t k = 0; k < K; ++k) {
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                CHECK(sync.recordTrainStep(cmd, inBuf.slice(k * inBytes, inBytes),
                                           tgtBuf.slice(k * tgtBytes, tgtBytes), N).ok());
            }).ok());
            auto l = sync.readLastLoss(h.queue(), h.commandPool());
            REQUIRE(l.ok());
            syncLoss[k] = l.value();
        }

        std::vector<float> batchedLoss(K);
        std::vector<float> raw(static_cast<size_t>(K) * 4);
        REQUIRE(lossDst.downloadHost(raw.data(), raw.size() * sizeof(float)).ok());
        for (uint32_t k = 0; k < K; ++k) batchedLoss[k] = raw[static_cast<size_t>(k) * 4];

        // Float atomics make the order of the gradient sums run-dependent: compare relatively.
        for (uint32_t k = 0; k < K; ++k) {
            CAPTURE(k);
            CHECK(std::isfinite(batchedLoss[k]));
            CHECK(std::fabs(batchedLoss[k] - syncLoss[k]) <= 1e-3f * std::max(1.0f, std::fabs(syncLoss[k])) + 1e-5f);
        }
        CHECK(batchedLoss[K - 1] < batchedLoss[0]); // it actually trains

        auto sb = batched.readStepCount(h.queue(), h.commandPool());
        auto ss = sync.readStepCount(h.queue(), h.commandPool());
        REQUIRE(sb.ok());
        REQUIRE(ss.ok());
        CHECK(sb.value() == K);
        CHECK(ss.value() == K);

        auto a = CpuNetwork::create(cfg);
        auto b = CpuNetwork::create(cfg);
        REQUIRE(a.ok());
        REQUIRE(b.ok());
        REQUIRE(batched.downloadToCpu(h.queue(), h.commandPool(), a.value()).ok());
        REQUIRE(sync.downloadToCpu(h.queue(), h.commandPool(), b.value()).ok());
        CHECK(maxAbsDiff(a.value().mlpMasterParams(), b.value().mlpMasterParams()) < 1e-3f);
        CHECK(maxAbsDiff(a.value().encMasterParams(), b.value().encMasterParams()) < 1e-3f);
    }
}

TEST_CASE("Vulkan v0.3: SyncScope with a narrowed entry scope and an exit barrier gives the same results") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NetworkConfig cfg = makeGridConfig();
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    constexpr uint32_t N = 256;
    VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    auto aRes = VkNetwork::create(h.ctx(), vci);
    auto bRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(aRes.ok());
    REQUIRE(bRes.ok());
    auto& a = aRes.value();
    auto& b = bRes.value();
    REQUIRE(a.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());
    REQUIRE(b.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

    SyncScope scope;
    scope.entrySrcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    scope.entrySrcAccess = VK_ACCESS_2_SHADER_WRITE_BIT;
    scope.emitExitBarrier = true;
    scope.exitDstStage = VK_PIPELINE_STAGE_2_HOST_BIT;
    scope.exitDstAccess = VK_ACCESS_2_HOST_READ_BIT;
    b.setSyncScope(scope);
    CHECK(b.syncScope().emitExitBarrier);
    CHECK_FALSE(a.syncScope().emitExitBarrier);

    std::vector<float> inputs, targets;
    makeData(N, 3, inputs, targets, 77);
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);
    auto outA = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
    auto outB = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));

    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int i = 0; i < 3; ++i) CHECK(a.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
        CHECK(a.recordInfer(cmd, inBuf.slice(), outA.slice(), N).ok());
        h.ctx().barrierToHost(cmd);
    }).ok());
    // b relies on its exit barrier for the host read (no barrierToHost).
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int i = 0; i < 3; ++i) CHECK(b.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
        CHECK(b.recordInfer(cmd, inBuf.slice(), outB.slice(), N).ok());
    }).ok());
    const auto ya = readFloats(outA, N * 3);
    const auto yb = readFloats(outB, N * 3);
    CHECK(maxAbsDiff(ya, yb) < 1e-3f);
}

TEST_CASE("Vulkan v0.3: CoopVec inference up to 64 outputs, other hidden widths fall back") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const bool coopVec = h.ctx().capabilities().supportsCoopVec;

    struct Shape { uint32_t hidden, out; };
    for (Shape sh : {Shape{32, 20}, Shape{64, 32}, Shape{16, 40}, Shape{128, 64}}) {
        CAPTURE(sh.hidden);
        CAPTURE(sh.out);
        NetworkConfig cfg = makeGridConfig(sh.hidden, sh.out);
        cfg.ema.enabled = false;
        std::vector<float> in, tgt;
        makeData(384, sh.out, in, tgt, 5);
        runBackendSweep(cfg, in, 384, "coopvec-out");
        if (coopVec) {
            for (bool fused : {true, false}) {
                VkNetworkCreateInfo vci{cfg, 384, ExecutionBackend::GpuCoopVec, ExecutionBackend::GpuFp16};
                vci.enableTraining = false;
                vci.enableFusedInference = fused;
                auto net = VkNetwork::create(h.ctx(), vci);
                REQUIRE(net.ok());
                CHECK(net.value().activeInferBackend() == ExecutionBackend::GpuCoopVec);
            }
        }
    }

    // Widths the CoopVec kernels are not instantiated for, and outputs > 64, use another backend.
    for (Shape sh : {Shape{48, 3}, Shape{96, 8}, Shape{32, 80}}) {
        CAPTURE(sh.hidden);
        CAPTURE(sh.out);
        VkNetworkCreateInfo vci{makeGridConfig(sh.hidden, sh.out), 256, ExecutionBackend::GpuCoopVec,
                                ExecutionBackend::GpuFp16};
        vci.enableTraining = false;
        auto net = VkNetwork::create(h.ctx(), vci);
        REQUIRE(net.ok());
        CHECK(net.value().activeInferBackend() != ExecutionBackend::GpuCoopVec);
    }
}

TEST_CASE("Vulkan v0.3: deterministicReductions gives bit-identical runs") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    // No trainable encoding parameters: the MLP gradients and the loss are the only reductions.
    NetworkConfig cfg = makeGridConfig(64, 3);
    cfg.encoding = EncodingConfig::makeFrequency(2, 6, true);
    cfg.ema.enabled = true;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);

    constexpr uint32_t N = 4096;
    constexpr int kSteps = 6;
    std::vector<float> inputs, targets;
    makeData(N, 3, inputs, targets, 21);
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);
    const std::vector<uint32_t> countWords = {0u, N - 77u, 0u, 0u};
    auto countBuf = h.makeHostStorageBuffer(countWords, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);

    struct RunResult { std::vector<float> losses; std::vector<float> mlp; std::vector<float> ema; };
    auto run = [&](ExecutionBackend backend, bool deterministic, bool indirect) {
        VkNetworkCreateInfo vci{cfg, N, backend, backend};
        vci.deterministicReductions = deterministic;
        auto netRes = VkNetwork::create(h.ctx(), vci);
        REQUIRE(netRes.ok());
        auto& net = netRes.value();
        REQUIRE(net.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());
        auto lossDst = h.makeEmptyHostStorageBuffer(kSteps * 16);
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            for (int k = 0; k < kSteps; ++k) {
                if (indirect) {
                    CHECK(net.recordTrainStepIndirect(cmd, inBuf.slice(), tgtBuf.slice(), countBuf.slice(4, 4), N).ok());
                } else {
                    CHECK(net.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
                }
                CHECK(net.recordLossReadback(cmd, lossDst.slice(static_cast<VkDeviceSize>(k) * 16, 4)).ok());
            }
            h.ctx().barrierToHost(cmd);
        }).ok());
        RunResult r;
        std::vector<float> raw(static_cast<size_t>(kSteps) * 4);
        REQUIRE(lossDst.downloadHost(raw.data(), raw.size() * sizeof(float)).ok());
        for (int k = 0; k < kSteps; ++k) r.losses.push_back(raw[static_cast<size_t>(k) * 4]);
        auto snap = CpuNetwork::create(cfg);
        REQUIRE(snap.ok());
        REQUIRE(net.downloadToCpu(h.queue(), h.commandPool(), snap.value()).ok());
        r.mlp.assign(snap.value().mlpMasterParams().begin(), snap.value().mlpMasterParams().end());
        r.ema.assign(snap.value().mlpEmaParams().begin(), snap.value().mlpEmaParams().end());
        return r;
    };

    const ExecutionBackend backends[] = {ExecutionBackend::GpuFp16, ExecutionBackend::GpuCoopMat};
    for (ExecutionBackend backend : backends) {
        if (backend == ExecutionBackend::GpuCoopMat && !h.ctx().capabilities().supportsCoopMat) continue;
        for (bool indirect : {false, true}) {
            CAPTURE(static_cast<int>(backend));
            CAPTURE(indirect);
            const RunResult a = run(backend, true, indirect);
            const RunResult b = run(backend, true, indirect);
            CHECK(std::memcmp(a.losses.data(), b.losses.data(), a.losses.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(a.mlp.data(), b.mlp.data(), a.mlp.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(a.ema.data(), b.ema.data(), a.ema.size() * sizeof(float)) == 0);
            for (float l : a.losses) CHECK(std::isfinite(l));
            CHECK(a.losses.back() < a.losses.front());

            // Same arithmetic up to the summation order: close to the atomic mode.
            const RunResult c = run(backend, false, indirect);
            for (int k = 0; k < kSteps; ++k) {
                CHECK(std::fabs(a.losses[k] - c.losses[k]) <= 1e-3f * std::fabs(c.losses[k]) + 1e-6f);
            }
            CHECK(maxAbsDiff(a.mlp, c.mlp) < 1e-3f);
        }
    }
}

TEST_CASE("Vulkan v0.3: GPU quantization-aware training matches the CPU QAT reference") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    constexpr uint32_t N = 512;
    std::vector<float> inputs, targets;
    makeData(N, 3, inputs, targets, 31);
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);

    for (bool acts : {false, true}) {
        CAPTURE(acts);
        NetworkConfig cfg = makeGridConfig(32, 3);
        cfg.qat.enabled = true;
        cfg.qat.quantizeHiddenActivations = acts;
        auto cpuRes = CpuNetwork::create(cfg);
        REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
        auto& cpuNet = cpuRes.value();

        // CoopMat is requested: QAT training must fall back to the FP16 kernels.
        VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuCoopMat};
        auto vkRes = VkNetwork::create(h.ctx(), vci);
        REQUIRE_MESSAGE(vkRes.ok(), vkRes.status().message);
        auto& vkNet = vkRes.value();
        CHECK(vkNet.activeTrainBackend() == ExecutionBackend::GpuFp16);
        REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

        // Plain (non-QAT) CPU twin: the QAT loss must differ from it, i.e. QAT is really applied.
        NetworkConfig plainCfg = cfg;
        plainCfg.qat.enabled = false;
        auto plainRes = CpuNetwork::create(plainCfg);
        REQUIRE(plainRes.ok());

        float maxLossDiff = 0.0f;
        float maxQatEffect = 0.0f;
        for (int k = 0; k < 6; ++k) {
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                CHECK(vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
            }).ok());
            const float cpuLoss = cpuNet.trainStep(inputs, targets, N);
            const float plainLoss = plainRes.value().trainStep(inputs, targets, N);
            auto gl = vkNet.readLastLoss(h.queue(), h.commandPool());
            REQUIRE(gl.ok());
            maxLossDiff = std::max(maxLossDiff, std::fabs(gl.value() - cpuLoss) / std::max(cpuLoss, 1e-3f));
            maxQatEffect = std::max(maxQatEffect, std::fabs(plainLoss - cpuLoss) / std::max(cpuLoss, 1e-3f));
        }
        INFO("relative loss diff GPU/CPU QAT = " << maxLossDiff << ", QAT effect = " << maxQatEffect);
        CHECK(maxLossDiff < 1e-3f);
        CHECK(maxQatEffect > maxLossDiff);

        auto snap = CpuNetwork::create(cfg);
        REQUIRE(snap.ok());
        REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), snap.value()).ok());
        CHECK(maxAbsDiff(snap.value().mlpMasterParams(), cpuNet.mlpMasterParams()) < 2e-2f);
    }
}

TEST_CASE("Vulkan v0.3: device without float atomics, CoopMat, CoopVec and DP4a falls back to FP16 + CAS") {
    HeadlessHostOptions opt{};
    opt.features.floatAtomics = false;
    opt.features.coopMat = false;
    opt.features.coopVec = false;
    opt.features.dp4a = false;
    auto hostRes = HeadlessHost::create(opt);
    REQUIRE_MESSAGE(hostRes.ok(), hostRes.status().message);
    auto& host = *hostRes.value();
    const HardwareCapabilities& caps = host.ctx().capabilities();
    CHECK_FALSE(caps.supportsFloat32AtomicAdd);
    CHECK_FALSE(caps.supportsCoopMat);
    CHECK_FALSE(caps.supportsCoopVec);
    CHECK_FALSE(caps.supportsDp4a);

    constexpr uint32_t N = 512;
    std::vector<float> inputs, targets;
    makeData(N, 3, inputs, targets, 77);
    auto makeBuf = [&](const std::vector<float>& d) {
        auto r = GpuBuffer::create(host.ctx(), d.size() * sizeof(float),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        REQUIRE(r.ok());
        auto b = std::move(r.value());
        REQUIRE(b.uploadHost(d.data(), d.size() * sizeof(float)).ok());
        return b;
    };
    auto inBuf = makeBuf(inputs);
    auto tgtBuf = makeBuf(targets);
    auto outBuf = makeBuf(std::vector<float>(static_cast<size_t>(N) * 3, 0.0f));

    for (bool deterministic : {false, true}) {
        for (ExecutionBackend inferReq : {ExecutionBackend::GpuCoopVec, ExecutionBackend::GpuDp4a}) {
            CAPTURE(deterministic);
            CAPTURE(static_cast<int>(inferReq));
            const NetworkConfig cfg = makeGridConfig(32, 3);
            auto cpuRes = CpuNetwork::create(cfg);
            REQUIRE_MESSAGE(cpuRes.ok(), cpuRes.status().message);
            auto& cpuNet = cpuRes.value();

            VkNetworkCreateInfo vci{cfg, N, inferReq, ExecutionBackend::GpuCoopMat};
            vci.deterministicReductions = deterministic;
            auto vkRes = VkNetwork::create(host.ctx(), vci);
            REQUIRE_MESSAGE(vkRes.ok(), vkRes.status().message);
            auto& vkNet = vkRes.value();
            CHECK(vkNet.activeInferBackend() == ExecutionBackend::GpuFp16);
            CHECK(vkNet.activeTrainBackend() == ExecutionBackend::GpuFp16);
            REQUIRE(vkNet.uploadFromCpu(host.queue(), host.commandPool(), cpuNet).ok());

            // Grid and MLP gradients go through the CAS float-add loops here.
            float maxLossDiff = 0.0f;
            for (int k = 0; k < 6; ++k) {
                REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                    CHECK(vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N).ok());
                }).ok());
                const float cpuLoss = cpuNet.trainStep(inputs, targets, N);
                auto gl = vkNet.readLastLoss(host.queue(), host.commandPool());
                REQUIRE(gl.ok());
                maxLossDiff = std::max(maxLossDiff, std::fabs(gl.value() - cpuLoss) / std::max(cpuLoss, 1e-3f));
            }
            INFO("relative loss diff GPU (CAS) / CPU = " << maxLossDiff);
            CHECK(maxLossDiff < 1e-3f);

            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                CHECK(vkNet.recordInfer(cmd, inBuf.slice(), outBuf.slice(), N).ok());
                host.ctx().barrierToHost(cmd);
            }).ok());
            auto snap = CpuNetwork::create(cfg);
            REQUIRE(snap.ok());
            REQUIRE(vkNet.downloadToCpu(host.queue(), host.commandPool(), snap.value()).ok());
            std::vector<float> cpuOut(static_cast<size_t>(N) * 3);
            snap.value().infer(inputs, cpuOut, N, true);
            CHECK(maxAbsDiff(cpuOut, readFloats(outBuf, static_cast<size_t>(N) * 3)) < 2e-2f);
        }
    }
    CHECK(host.validationErrorCount() == 0u);
}
