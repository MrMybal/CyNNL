// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.3 inline inference contract (roadmap I6 + I8):
//   1. makeInlineEvalDesc / inlineInferBindings / InlineEvalDescBuffer, built from VkNetwork's public
//      API only, drive "client" kernels (tests/vulkan/shaders/inline_eval_*_test.slang) that call
//      cynnlEvalInlineFp16 / cynnlEvalInlineDp4a / cynnlEvalInlineCoopVec.
//   2. Parity batch (VkNetwork::recordInfer) <-> inline, several networks (per-network strides),
//      EMA and raw weights, after GPU training steps recorded in the same command buffer.
//      Tolerance (max |a - b| / max(1, |a|, |b|)): the inline evaluators run exactly the arithmetic
//      of the fused batch kernels (bit-identical on an RTX 3090), so the margin only
//      covers compiler scheduling differences (FMA contraction) on other drivers:
//        FP16 / CoopVec : 1e-4      DP4a : 1e-3 (a 1-ulp difference may flip one INT8 rounding)
//   3. queryInlineCompatibility / supportsInlineBackend answers.

#include "cynnl/core/network.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"
#include "inline_eval_test_spv.hpp"
#include "inline_eval_dp4a_test_spv.hpp"
#include "inline_eval_coopvec_test_spv.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

struct InlineTestPC {
    uint32_t sampleCount;
    uint32_t networkId;
};

constexpr float kTolFp16 = 1e-4f;
constexpr float kTolDp4a = 1e-3f;
constexpr float kTolCoopVec = 1e-4f;

NetworkConfig makeCompositeConfig(uint32_t hidden, uint32_t outDim, uint32_t networkCount) {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(8, 2, 16, 1.4f, 12)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = hidden;
    cfg.mlp.hiddenLayers = 3;
    cfg.mlp.outputDim = outDim;
    cfg.mlp.hiddenActivation = Activation::LeakyReLU;
    cfg.mlp.leakyReluAlpha = 0.05f;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.mlp.safeExpMaxLog = 4.0f;
    cfg.loss = LossType::RelativeL2;
    cfg.optimizer.learningRate = 5e-3f;
    cfg.optimizer.encodingLearningRate = 1e-2f;
    cfg.optimizer.lossScale = 64.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.9f;
    cfg.networkCount = networkCount;
    cfg.seed = 31337;
    return cfg;
}

NetworkConfig makeGrid2DConfig(uint32_t networkCount) {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeGrid2D(6, 2, 8, 1.5f);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 4;
    cfg.mlp.hiddenActivation = Activation::SiLU;
    cfg.mlp.outputActivation = Activation::Sigmoid;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 5e-3f;
    cfg.optimizer.lossScale = 32.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.85f;
    cfg.networkCount = networkCount;
    cfg.seed = 4242;
    return cfg;
}

float maxRelDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
        const float denom = std::max(1.0f, std::max(std::abs(a[i]), std::abs(b[i])));
        mx = std::max(mx, std::abs(a[i] - b[i]) / denom);
    }
    return mx;
}

std::span<const uint32_t> spvFor(InlinePath p) {
    switch (p) {
    case InlinePath::Fp16: return cynnl::shaders::getInlineEvalTestSpv();
    case InlinePath::Dp4a: return cynnl::shaders::getInlineEvalDp4aTestSpv();
    default: return cynnl::shaders::getInlineEvalCoopvecTestSpv();
    }
}

const char* entryFor(InlinePath p) {
    switch (p) {
    case InlinePath::Fp16: return "mainInlineEvalFp16";
    case InlinePath::Dp4a: return "mainInlineEvalDp4a";
    default: return "mainInlineEvalCoopVec";
    }
}

ExecutionBackend backendFor(InlinePath p) {
    switch (p) {
    case InlinePath::Fp16: return ExecutionBackend::GpuFp16;
    case InlinePath::Dp4a: return ExecutionBackend::GpuDp4a;
    default: return ExecutionBackend::GpuCoopVec;
    }
}

// Trains `net` a few steps, then for each (networkId, useEma) compares recordInfer with the inline
// client kernel recorded in the SAME command buffer, after the documented host barrier.
void checkInlineParity(VkTestHarness& h, const NetworkConfig& cfg, InlinePath path, float tol) {
    CAPTURE(static_cast<int>(path));
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());

    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxInferBatchSize = 512;
    vci.maxTrainBatchSize = 256;
    vci.inferBackend = backendFor(path);
    vci.trainBackend = ExecutionBackend::GpuFp16;
    vci.enableFusedInference = true;
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    VkNetwork& net = vkRes.value();
    REQUIRE(net.activeInferBackend() == backendFor(path));
    REQUIRE(net.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

    const auto compat = queryInlineCompatibility(cfg, h.ctx().capabilities());
    REQUIRE_MESSAGE(compat.path(path).supported, compat.path(path).reason);

    ComputeKernelDesc kd{};
    kd.spirv = spvFor(path);
    kd.entryPoint = entryFor(path);
    kd.storageBufferCount = 1u + static_cast<uint32_t>(inlineInferBindings(net, true).forPath(path).size()) + 2u;
    kd.pushConstantBytes = sizeof(InlineTestPC);
    auto kRes = ComputeKernel::create(h.ctx(), kd);
    REQUIRE(kRes.ok());
    ComputeKernel& kernel = kRes.value();
    auto arenaRes = DescriptorArena::create(h.ctx());
    REQUIRE(arenaRes.ok());
    DescriptorArena& arena = arenaRes.value();

    constexpr uint32_t kTrainN = 256;
    constexpr uint32_t kInferN = 203; // not a multiple of 64: edge lanes
    const uint32_t inDim = net.inputDim();
    const uint32_t outDim = net.outputDim();

    Rng rng(8080u + static_cast<uint32_t>(path));
    std::vector<float> trainIn(kTrainN * inDim), trainTgt(kTrainN * outDim), inferIn(kInferN * inDim);
    for (auto& x : trainIn) x = rng.nextUniform(0.05f, 0.95f);
    for (auto& y : trainTgt) y = rng.nextUniform(0.1f, 0.9f);
    for (auto& x : inferIn) x = rng.nextUniform(0.0f, 1.0f);
    inferIn[0] = std::nanf(""); // non-finite inputs are sanitised identically

    auto trainInBuf = h.makeHostStorageBuffer(trainIn);
    auto trainTgtBuf = h.makeHostStorageBuffer(trainTgt);
    auto inferInBuf = h.makeHostStorageBuffer(inferIn);
    auto refOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));
    auto inlineOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));

    bool firstRound = true;
    for (uint32_t networkId = 0; networkId < cfg.networkCount; ++networkId) {
        for (const bool useEma : {true, false}) {
            CAPTURE(networkId);
            CAPTURE(useEma);
            auto descRes = InlineEvalDescBuffer::create(h.ctx(), net, useEma);
            REQUIRE(descRes.ok());
            InlineEvalDescBuffer& descBuf = descRes.value();
            CHECK(((descBuf.desc().flags & kInlineFlagUseEma) != 0u) == useEma);

            std::vector<BufferSlice> bufs = {descBuf.slice()};
            for (const auto& s : inlineInferBindings(net, useEma).forPath(path)) bufs.push_back(s);
            bufs.push_back(inferInBuf.slice());
            bufs.push_back(inlineOutBuf.slice());
            REQUIRE(bufs.size() == kd.storageBufferCount);

            const InlineTestPC pc{kInferN, networkId};
            Status bindStatus = Status::success();
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                if (firstRound) {
                    for (uint32_t s = 0; s < 4; ++s) {
                        for (uint32_t n = 0; n < cfg.networkCount; ++n) {
                            (void)net.recordTrainStep(cmd, trainInBuf.slice(), trainTgtBuf.slice(), kTrainN, n);
                        }
                    }
                }
                (void)net.recordInfer(cmd, inferInBuf.slice(), refOutBuf.slice(), kInferN, useEma, networkId);
                // Documented contract: the host's own barrier between record* and its inline pass.
                h.ctx().barrierComputeToCompute(cmd);
                bindStatus = kernel.bind(cmd, bufs, &pc, sizeof(pc), &arena, BindingHint::Transient);
                if (bindStatus.ok()) kernel.dispatch(cmd, (kInferN + 63u) / 64u);
            }).ok());
            REQUIRE(bindStatus.ok());
            firstRound = false;

            std::vector<float> refOut(kInferN * outDim), inlineOut(kInferN * outDim);
            REQUIRE(refOutBuf.downloadHost(refOut.data(), refOut.size() * sizeof(float)).ok());
            REQUIRE(inlineOutBuf.downloadHost(inlineOut.data(), inlineOut.size() * sizeof(float)).ok());
            const float diff = maxRelDiff(refOut, inlineOut);
            CAPTURE(diff);
            CHECK(diff <= tol);
            float maxAbs = 0.0f;
            for (const float v : refOut) maxAbs = std::max(maxAbs, std::abs(v));
            CHECK(maxAbs > 1e-3f); // the comparison is not trivially between zeros
        }
    }
}

} // namespace

TEST_CASE("Vulkan v0.3 I6: InlineEvalDesc matches the network layout") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const NetworkConfig cfg = makeCompositeConfig(64, 3, 3);
    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxBatchSize = 256;
    vci.inferBackend = ExecutionBackend::GpuFp16;
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    const VkNetwork& net = vkRes.value();

    auto dRes = makeInlineEvalDesc(net, true);
    REQUIRE(dRes.ok());
    const InlineEvalDesc d = dRes.value();
    CHECK(d.version == kInlineEvalDescVersion);
    CHECK(d.inputDim == net.inputDim());
    CHECK(d.encodedDim == net.encodedDim());
    CHECK(d.paddedEncodedDim % 16u == 0u);
    CHECK(d.paddedEncodedDim >= d.encodedDim);
    CHECK(d.outputDim == 3u);
    CHECK(d.hiddenWidth == 64u);
    CHECK(d.numLayers == 4u);
    CHECK(d.networkCount == 3u);
    CHECK(d.sliceCount == 3u);
    CHECK(d.sliceCount * 48u == net.encodingSlicesBuffer().size); // CynnlEncodingSliceDesc = 12 words
    CHECK(d.leakyAlpha == cfg.mlp.leakyReluAlpha);
    CHECK(d.softplusBeta == cfg.mlp.softplusBeta);
    CHECK(d.safeExpMaxLog == cfg.mlp.safeExpMaxLog);
    CHECK((d.flags & kInlineFlagUseEma) != 0u);
    CHECK((d.flags & kInlineFlagHasEncParams) != 0u);
    CHECK((d.flags & kInlineFlagDp4aLive) == 0u);
    CHECK(d.activeInferBackend == static_cast<uint32_t>(ExecutionBackend::GpuFp16));
    CHECK(d.coopVecOptimalLayout == 0u);
    // Strides cover the whole buffers, networkCount slices each.
    CHECK(static_cast<VkDeviceSize>(d.encParamStride) * 3u * 2u == net.encodingParamsHalfBuffer(true).size);
    CHECK(static_cast<VkDeviceSize>(d.encParamStride) * 3u * 4u == net.encodingParamsBuffer(true).size);
    CHECK(static_cast<VkDeviceSize>(d.mlpParamStride) * 3u * 2u == net.mlpFp16WeightsBuffer(true).size);
    CHECK(static_cast<VkDeviceSize>(d.mlpParamStride) * 3u * 4u == net.mlpFloatParamsBuffer(true).size);
    CHECK(d.mlpParamStride % 16u == 0u);
    CHECK(d.int8WeightByteStride > 0u);
    CHECK(d.int8ScaleStride >= 64u * 3u + 3u);
    CHECK(d.coopVecBiasHalfStride >= 64u * 3u + 16u);

    // Raw weights: same layout, flag cleared. EMA disabled: useEma is ignored like the accessors.
    auto rawRes = makeInlineEvalDesc(net, false);
    REQUIRE(rawRes.ok());
    CHECK((rawRes.value().flags & kInlineFlagUseEma) == 0u);
    CHECK(rawRes.value().mlpParamStride == d.mlpParamStride);

    NetworkConfig noEma = makeGrid2DConfig(1);
    noEma.ema.enabled = false;
    noEma.encoding = EncodingConfig::makeFrequency(2, 4, true); // no trainable encoding parameters
    VkNetworkCreateInfo vci2;
    vci2.config = noEma;
    vci2.maxBatchSize = 64;
    vci2.inferBackend = ExecutionBackend::GpuFp16;
    auto net2Res = VkNetwork::create(h.ctx(), vci2);
    REQUIRE(net2Res.ok());
    auto d2Res = makeInlineEvalDesc(net2Res.value(), true);
    REQUIRE(d2Res.ok());
    CHECK((d2Res.value().flags & kInlineFlagUseEma) == 0u);
    CHECK((d2Res.value().flags & kInlineFlagHasEncParams) == 0u);
    CHECK(d2Res.value().encParamStride == 0u);
    CHECK(d2Res.value().sliceCount == 1u);

    // Bindings follow InlineBinding and the per-path subsets keep that order.
    const auto b = inlineInferBindings(net, true);
    CHECK(b[InlineBinding::EncodingSlices].buffer == net.encodingSlicesBuffer().buffer);
    CHECK(b[InlineBinding::EncodingParamsFp16].buffer == net.encodingParamsHalfBuffer(true).buffer);
    CHECK(b[InlineBinding::MlpFp16].buffer == net.mlpFp16WeightsBuffer(true).buffer);
    CHECK(b[InlineBinding::CoopBiases].buffer == net.mlpCoopVecBiasesBuffer(true).buffer);
    CHECK(b.forPath(InlinePath::Fp16).size() == 5u);
    CHECK(b.forPath(InlinePath::Dp4a).size() == 7u);
    CHECK(b.forPath(InlinePath::CoopVec).size() == 6u);
    CHECK(b.forPath(InlinePath::Dp4a)[6].buffer == net.mlpFloatParamsBuffer(true).buffer);
    CHECK(b.forPath(InlinePath::CoopVec)[3].buffer == net.mlpCoopVecLayerDescsBuffer().buffer);

    // InlineEvalDescBuffer: update() after a change of selection.
    auto bufRes = InlineEvalDescBuffer::create(h.ctx(), net, true);
    REQUIRE(bufRes.ok());
    CHECK(bufRes.value().slice().size == sizeof(InlineEvalDesc));
    REQUIRE(bufRes.value().update(net, false).ok());
    CHECK((bufRes.value().desc().flags & kInlineFlagUseEma) == 0u);
    CHECK_FALSE(InlineEvalDescBuffer{}.update(net, true).ok());
}

TEST_CASE("Vulkan v0.3 I6: batch <-> inline parity (FP16)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    checkInlineParity(h, makeCompositeConfig(64, 3, 2), InlinePath::Fp16, kTolFp16);
    checkInlineParity(h, makeGrid2DConfig(3), InlinePath::Fp16, kTolFp16);
}

TEST_CASE("Vulkan v0.3 I6: batch <-> inline parity (DP4a)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    if (!h.ctx().capabilities().supportsDp4a) {
        MESSAGE("DP4a not supported: skipped");
        return;
    }
    checkInlineParity(h, makeCompositeConfig(64, 3, 2), InlinePath::Dp4a, kTolDp4a);
    checkInlineParity(h, makeGrid2DConfig(2), InlinePath::Dp4a, kTolDp4a);
}

TEST_CASE("Vulkan v0.3 I6: batch <-> inline parity (CoopVec)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const auto& caps = h.ctx().capabilities();
    if (!caps.supportsCoopVec) {
        MESSAGE("VK_NV_cooperative_vector not supported: skipped");
        return;
    }
    checkInlineParity(h, makeCompositeConfig(64, 3, 2), InlinePath::CoopVec, kTolCoopVec);
    checkInlineParity(h, makeCompositeConfig(32, 16, 1), InlinePath::CoopVec, kTolCoopVec);
    checkInlineParity(h, makeGrid2DConfig(2), InlinePath::CoopVec, kTolCoopVec);
    checkInlineParity(h, makeCompositeConfig(64, 40, 2), InlinePath::CoopVec, kTolCoopVec); // 48-wide output layer
    checkInlineParity(h, makeCompositeConfig(32, 64, 1), InlinePath::CoopVec, kTolCoopVec);
}

TEST_CASE("Vulkan v0.3 I8: queryInlineCompatibility / supportsInlineBackend") {
    HardwareCapabilities all{};
    all.supportsFp16 = true;
    all.supportsDp4a = true;
    all.supportsCoopVec = true;
    all.coopVecSupportsOptimalLayout = true;

    const NetworkConfig base = makeCompositeConfig(64, 3, 1);
    {
        const auto c = queryInlineCompatibility(base, all);
        CHECK(c.fp16.supported);
        CHECK(c.dp4a.supported);
        CHECK(c.coopVec.supported);
        CHECK(c.fp16.reason.empty());
        CHECK(c.coopVecOptimalLayout);
        CHECK(c.path(InlinePath::Dp4a).supported);
    }
    {
        NetworkConfig cfg = base;
        cfg.mlp.outputDim = 32; // CoopVec output widths go up to 64
        CHECK(queryInlineCompatibility(cfg, all).coopVec.supported);
        cfg.mlp.outputDim = 80;
        const auto c = queryInlineCompatibility(cfg, all);
        CHECK(c.fp16.supported);
        CHECK(c.dp4a.supported);
        CHECK_FALSE(c.coopVec.supported);
        CHECK(c.coopVec.reason.find("outputDim") != std::string::npos);
        CHECK_FALSE(c.coopVecOptimalLayout);
    }
    {
        NetworkConfig cfg = base;
        cfg.mlp.hiddenWidth = 48; // no cynnlMlpEvalCoopVec<48> instantiation
        const auto c = queryInlineCompatibility(cfg, all);
        CHECK(c.fp16.supported);
        CHECK_FALSE(c.coopVec.supported);
        CHECK(c.coopVec.reason.find("hiddenWidth") != std::string::npos);
    }
    {
        HardwareCapabilities noExt = all;
        noExt.supportsDp4a = false;
        noExt.supportsCoopVec = false;
        const auto c = queryInlineCompatibility(base, noExt);
        CHECK(c.fp16.supported);
        CHECK_FALSE(c.dp4a.supported);
        CHECK(c.dp4a.reason.find("integer_dot_product") != std::string::npos);
        CHECK_FALSE(c.coopVec.supported);
        CHECK(c.coopVec.reason.find("cooperative_vector") != std::string::npos);
    }
    {
        NetworkConfig cfg = base;
        cfg.mlp.hiddenWidth = 20; // not a multiple of 16: rejected by validateNetworkConfig
        const auto c = queryInlineCompatibility(cfg, all);
        CHECK_FALSE(c.fp16.supported);
        CHECK_FALSE(c.dp4a.supported);
        CHECK_FALSE(c.coopVec.supported);
        CHECK(c.fp16.reason.find("invalid configuration") != std::string::npos);
    }
    {
        HardwareCapabilities none{};
        const auto c = queryInlineCompatibility(base, none);
        CHECK_FALSE(c.fp16.supported);
        CHECK(c.fp16.reason.find("shaderFloat16") != std::string::npos);
    }

    CHECK(supportsInlineBackend(ExecutionBackend::GpuFp16, all));
    CHECK(supportsInlineBackend(ExecutionBackend::GpuDp4a, all));
    CHECK(supportsInlineBackend(ExecutionBackend::GpuCoopVec, all));
    CHECK_FALSE(supportsInlineBackend(ExecutionBackend::GpuCoopMat, all));
    CHECK_FALSE(supportsInlineBackend(ExecutionBackend::Auto, all));
    CHECK_FALSE(supportsInlineBackend(ExecutionBackend::CpuRef, all));
    CHECK_FALSE(supportsInlineBackend(ExecutionBackend::GpuDp4a, HardwareCapabilities{}));

    // Against the real device: the FP16 path is always usable where VkNetwork is.
    auto& h = VkTestHarness::shared();
    if (h.ok()) {
        const auto& caps = h.ctx().capabilities();
        CHECK(queryInlineCompatibility(base, caps).fp16.supported);
        CHECK(queryInlineCompatibility(base, caps).coopVec.supported == caps.supportsCoopVec);
        CHECK(supportsInlineBackend(ExecutionBackend::GpuDp4a, caps) == caps.supportsDp4a);
    }
}
