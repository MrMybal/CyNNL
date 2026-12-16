// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.3 roadmap P1: MLP evaluators specialized for a compile-time hidden width.
//   1. In one client kernel (tests/vulkan/shaders/mlp_fixed_width_*_test.slang), the dynamic
//      evaluators (cynnlMlpEvalFp16 / cynnlMlpEvalDp4a) against the fixed-width variants called
//      directly (cynnlMlpEvalFp16W<W> / cynnlMlpEvalDp4aW<W>) and the width dispatchers
//      (cynnlMlpEvalFp16Auto / cynnlMlpEvalDp4aAuto) on the same encoded vectors, for every hidden
//      width (16 .. 128): the outputs must be BIT-IDENTICAL (the fixed-width variants run the same
//      operations in the same order). The precondition checks (cynnlMlp*FixedWidthOk) must accept
//      every network and reject a wrong width or an odd FP16 parameter offset; the dispatchers
//      cover FP16 widths up to 128 and DP4a widths up to 64 (wider DP4a networks stay dynamic).
//   2. The batch kernels, which now dispatch on the hidden width too, against the dynamic
//      evaluator of the client kernel: recordInferMlpOnly (non-fused kernel) on the client's encoded
//      vectors, bit-identical as well; recordInfer (fused kernel, its own copy of the encoder) on the
//      raw inputs, within the tolerance of the inline contract test (bit-identical on an RTX 3090,
//      the margin only covers FMA contraction choices of other drivers in the encoders).
// The networks are trained a few steps first (non-zero biases, live INT8 quantization), and every
// network of a multi-network VkNetwork is checked (per-network parameter offsets).
//   3. (v0.4.1) The same FP16 client kernel compiled with -DCYNNL_MLP_FP16_AUTO_WIDTH_LIMIT=64: the
//      dispatcher reports 64 as its widest variant and still gives the dynamic evaluator's bits for
//      every width, the wider ones through the dynamic evaluator itself.

#include "cynnl/core/network.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

struct FixedWidthTestPC {
    uint32_t sampleCount;
    uint32_t networkId;
};

constexpr float kTolFusedFp16 = 1e-4f;
constexpr float kTolFusedDp4a = 1e-3f; // a 1-ulp encoder difference may flip one INT8 rounding

// CYNNL_MLP_FP16_AUTO_MAX_WIDTH / CYNNL_MLP_DP4A_AUTO_MAX_WIDTH (cynnl_mlp_inline.slang)
constexpr uint32_t kFp16AutoMaxWidth = 128;
constexpr uint32_t kDp4aAutoMaxWidth = 64;

// One client kernel: test program (vk_test_harness.hpp, testSpirv), entry point, and the widest
// width its dispatcher holds.
struct ClientKernel {
    const char* program;
    const char* entry;
    uint32_t autoMaxWidth;
};
constexpr ClientKernel kFp16Kernel{"mlp_fixed_width_fp16_test", "mainFixedWidthFp16", kFp16AutoMaxWidth};
constexpr ClientKernel kDp4aKernel{"mlp_fixed_width_dp4a_test", "mainFixedWidthDp4a", kDp4aAutoMaxWidth};
// The FP16 kernel compiled with -DCYNNL_MLP_FP16_AUTO_WIDTH_LIMIT=64 (tests/vulkan/CMakeLists.txt).
constexpr ClientKernel kFp16Limit64Kernel{"mlp_fixed_width_fp16_limit64_test", "mainFixedWidthFp16", 64};

enum class EncKind {
    Composite,    // HashGrid3D + SH + OneBlob, aligned to 16 (even layer-0 rows)
    OddFrequency  // 15 encoded dims: odd layer-0 rows, scalar tail and 3-of-4 INT8 padding
};

struct FixedWidthCase {
    uint32_t width;
    EncKind enc;
    uint32_t outDim;
    uint32_t hiddenLayers;
    bool useBias;
    Activation hiddenAct;
    Activation outputAct;
};

NetworkConfig makeConfig(const FixedWidthCase& c, uint32_t seed) {
    NetworkConfig cfg;
    if (c.enc == EncKind::Composite) {
        cfg.encoding = EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeHashGrid3D(6, 2, 8, 1.5f, 12)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, 8)}
        }, true);
    } else {
        cfg.encoding = EncodingConfig::makeFrequency(3, 2, true);
    }
    cfg.mlp.hiddenWidth = c.width;
    cfg.mlp.hiddenLayers = c.hiddenLayers;
    cfg.mlp.outputDim = c.outDim;
    cfg.mlp.useBias = c.useBias;
    cfg.mlp.hiddenActivation = c.hiddenAct;
    cfg.mlp.outputActivation = c.outputAct;
    cfg.mlp.leakyReluAlpha = 0.05f;
    cfg.mlp.safeExpMaxLog = 4.0f;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 5e-3f;
    cfg.optimizer.encodingLearningRate = 1e-2f;
    cfg.optimizer.lossScale = 32.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.9f;
    cfg.networkCount = 2;
    cfg.seed = seed;
    return cfg;
}

const std::vector<FixedWidthCase>& fixedWidthCases() {
    static const std::vector<FixedWidthCase> cases = {
        {16,  EncKind::Composite,    3,  3, true,  Activation::LeakyReLU, Activation::SafeExp},
        {32,  EncKind::OddFrequency, 7,  2, true,  Activation::SiLU,      Activation::None},
        {48,  EncKind::Composite,    3,  3, true,  Activation::ReLU,      Activation::Sigmoid},
        {64,  EncKind::OddFrequency, 16, 4, false, Activation::LeakyReLU, Activation::None},
        {80,  EncKind::Composite,    5,  1, true,  Activation::SiLU,      Activation::SafeExp},
        {96,  EncKind::OddFrequency, 3,  2, true,  Activation::ReLU,      Activation::Sigmoid},
        {112, EncKind::Composite,    9,  2, false, Activation::LeakyReLU, Activation::None},
        {128, EncKind::Composite,    3,  3, true,  Activation::SiLU,      Activation::SafeExp},
    };
    return cases;
}

// Index of the first element whose bit pattern differs, or -1.
long firstBitDifference(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) return static_cast<long>(i);
    }
    return -1;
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

void checkFixedWidth(VkTestHarness& h, const FixedWidthCase& c, InlinePath path, const ClientKernel& client) {
    CAPTURE(c.width);
    CAPTURE(static_cast<int>(path));
    CAPTURE(client.program);
    const NetworkConfig cfg = makeConfig(c, 9000u + c.width);
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());

    const ExecutionBackend backend = (path == InlinePath::Fp16) ? ExecutionBackend::GpuFp16
                                                                 : ExecutionBackend::GpuDp4a;
    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxInferBatchSize = 512;
    vci.maxTrainBatchSize = 256;
    vci.inferBackend = backend;
    vci.trainBackend = ExecutionBackend::GpuFp16;
    vci.enableFusedInference = true;
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    VkNetwork& net = vkRes.value();
    REQUIRE(net.activeInferBackend() == backend);
    REQUIRE(net.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

    ComputeKernelDesc kd{};
    kd.spirv = testSpirv(client.program);
    REQUIRE_FALSE(kd.spirv.empty());
    kd.entryPoint = client.entry;
    kd.storageBufferCount = 1u + static_cast<uint32_t>(inlineInferBindings(net, true).forPath(path).size()) + 6u;
    kd.pushConstantBytes = sizeof(FixedWidthTestPC);
    auto kRes = ComputeKernel::create(h.ctx(), kd);
    REQUIRE(kRes.ok());
    ComputeKernel& kernel = kRes.value();
    auto arenaRes = DescriptorArena::create(h.ctx());
    REQUIRE(arenaRes.ok());
    DescriptorArena& arena = arenaRes.value();

    constexpr uint32_t kTrainN = 256;
    constexpr uint32_t kInferN = 203; // not a multiple of 64: edge lanes
    const uint32_t inDim = net.inputDim();
    const uint32_t encDim = net.encodedDim();
    const uint32_t outDim = net.outputDim();

    Rng rng(777u + c.width);
    std::vector<float> trainIn(kTrainN * inDim), trainTgt(kTrainN * outDim), inferIn(kInferN * inDim);
    for (auto& x : trainIn) x = rng.nextUniform(0.05f, 0.95f);
    for (auto& y : trainTgt) y = rng.nextUniform(0.1f, 0.9f);
    for (auto& x : inferIn) x = rng.nextUniform(-0.25f, 1.25f);

    auto trainInBuf = h.makeHostStorageBuffer(trainIn);
    auto trainTgtBuf = h.makeHostStorageBuffer(trainTgt);
    auto inferInBuf = h.makeHostStorageBuffer(inferIn);
    auto encBuf = h.makeEmptyHostStorageBuffer(kInferN * encDim * sizeof(float));
    auto dynOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));
    auto fixedOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));
    auto autoOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));
    auto flagsBuf = h.makeEmptyHostStorageBuffer(kInferN * sizeof(uint32_t));
    auto fusedOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));
    auto mlpOnlyOutBuf = h.makeEmptyHostStorageBuffer(kInferN * outDim * sizeof(float));

    bool firstRound = true;
    for (uint32_t networkId = 0; networkId < cfg.networkCount; ++networkId) {
        for (const bool useEma : {true, false}) {
            CAPTURE(networkId);
            CAPTURE(useEma);
            auto descRes = InlineEvalDescBuffer::create(h.ctx(), net, useEma);
            REQUIRE(descRes.ok());
            InlineEvalDescBuffer& descBuf = descRes.value();
            REQUIRE(descBuf.desc().hiddenWidth == c.width);

            std::vector<BufferSlice> bufs = {descBuf.slice()};
            for (const auto& s : inlineInferBindings(net, useEma).forPath(path)) bufs.push_back(s);
            bufs.push_back(inferInBuf.slice());
            bufs.push_back(encBuf.slice());
            bufs.push_back(dynOutBuf.slice());
            bufs.push_back(fixedOutBuf.slice());
            bufs.push_back(autoOutBuf.slice());
            bufs.push_back(flagsBuf.slice());
            REQUIRE(bufs.size() == kd.storageBufferCount);

            const FixedWidthTestPC pc{kInferN, networkId};
            Status bindStatus = Status::success();
            Status mlpOnlyStatus = Status::success();
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                if (firstRound) {
                    for (uint32_t s = 0; s < 3; ++s) {
                        for (uint32_t n = 0; n < cfg.networkCount; ++n) {
                            (void)net.recordTrainStep(cmd, trainInBuf.slice(), trainTgtBuf.slice(), kTrainN, n);
                        }
                    }
                }
                (void)net.recordInfer(cmd, inferInBuf.slice(), fusedOutBuf.slice(), kInferN, useEma, networkId);
                h.ctx().barrierComputeToCompute(cmd);
                bindStatus = kernel.bind(cmd, bufs, &pc, sizeof(pc), &arena, BindingHint::Transient);
                if (!bindStatus.ok()) return;
                kernel.dispatch(cmd, (kInferN + 63u) / 64u);
                h.ctx().barrierComputeToCompute(cmd); // encoded vectors -> recordInferMlpOnly
                mlpOnlyStatus = net.recordInferMlpOnly(cmd, encBuf.slice(), mlpOnlyOutBuf.slice(), kInferN,
                                                       useEma, networkId);
            }).ok());
            REQUIRE(bindStatus.ok());
            REQUIRE(mlpOnlyStatus.ok());
            firstRound = false;

            const size_t n = static_cast<size_t>(kInferN) * outDim;
            std::vector<float> dynOut(n), fixedOut(n), autoOut(n), fusedOut(n), mlpOnlyOut(n);
            std::vector<uint32_t> flags(kInferN);
            REQUIRE(dynOutBuf.downloadHost(dynOut.data(), n * sizeof(float)).ok());
            REQUIRE(fixedOutBuf.downloadHost(fixedOut.data(), n * sizeof(float)).ok());
            REQUIRE(autoOutBuf.downloadHost(autoOut.data(), n * sizeof(float)).ok());
            REQUIRE(fusedOutBuf.downloadHost(fusedOut.data(), n * sizeof(float)).ok());
            REQUIRE(mlpOnlyOutBuf.downloadHost(mlpOnlyOut.data(), n * sizeof(float)).ok());
            REQUIRE(flagsBuf.downloadHost(flags.data(), flags.size() * sizeof(uint32_t)).ok());

            // The precondition checks accept the network (bit 0) and reject a wrong width (bit 1)
            // and an odd FP16 parameter offset (bit 2); bit 3: the dispatcher covers the width.
            const uint32_t autoMax = client.autoMaxWidth;
            const uint32_t expectedFlags = 1u | ((c.width <= autoMax) ? 8u : 0u);
            CHECK(std::all_of(flags.begin(), flags.end(), [&](uint32_t f) { return f == expectedFlags; }));

            // Fixed-width variant and dispatcher vs dynamic evaluator, same kernel: bit-identical.
            const long fixedDiff = firstBitDifference(dynOut, fixedOut);
            CAPTURE(fixedDiff);
            CHECK(fixedDiff == -1);
            const long autoDiff = firstBitDifference(dynOut, autoOut);
            CAPTURE(autoDiff);
            CHECK(autoDiff == -1);

            // Non-fused batch kernel (dispatcher) on the same encoded vectors: bit-identical.
            const long mlpOnlyDiff = firstBitDifference(dynOut, mlpOnlyOut);
            CAPTURE(mlpOnlyDiff);
            CHECK(mlpOnlyDiff == -1);

            // Fused batch kernel (dispatcher, its own encoder) on the raw inputs.
            const float fusedDiff = maxRelDiff(dynOut, fusedOut);
            CAPTURE(fusedDiff);
            CHECK(fusedDiff <= ((path == InlinePath::Fp16) ? kTolFusedFp16 : kTolFusedDp4a));

            float maxAbs = 0.0f;
            for (const float v : dynOut) maxAbs = std::max(maxAbs, std::abs(v));
            CHECK(maxAbs > 1e-3f); // the comparison is not trivially between zeros
        }
    }
}

} // namespace

TEST_CASE("Vulkan v0.3 P1: fixed hidden width MLP == dynamic MLP, bit for bit (FP16)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    for (const auto& c : fixedWidthCases()) {
        checkFixedWidth(h, c, InlinePath::Fp16, kFp16Kernel);
    }
}

TEST_CASE("Vulkan v0.3 P1: fixed hidden width MLP == dynamic MLP, bit for bit (DP4a)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    if (!h.ctx().capabilities().supportsDp4a) {
        MESSAGE("DP4a not supported: skipped");
        return;
    }
    for (const auto& c : fixedWidthCases()) {
        checkFixedWidth(h, c, InlinePath::Dp4a, kDp4aKernel);
    }
}

TEST_CASE("Vulkan v0.4.1: CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT=64 keeps the dispatcher's bits at every width") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    // Fewer variants: the limited kernel is smaller than the default one (both hold every width in
    // their direct calls, so only the dispatcher's copies differ).
    CHECK(testSpirv(kFp16Limit64Kernel.program).size() < testSpirv(kFp16Kernel.program).size());
    for (const auto& c : fixedWidthCases()) {
        checkFixedWidth(h, c, InlinePath::Fp16, kFp16Limit64Kernel);
    }
}
