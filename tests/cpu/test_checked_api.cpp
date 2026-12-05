// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

using namespace cynnl;

namespace {

constexpr uint32_t kInD = 5;
constexpr uint32_t kOutD = 3;

NetworkConfig apiConfig(LossType loss, bool qat = false) {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(kInD, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 10)},
        {3, EncodingConfig::makeFrequency(2, 3, true)}}, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = kOutD;
    cfg.networkCount = 2;
    cfg.seed = 77;
    cfg.loss = loss;
    cfg.qat.enabled = qat;
    cfg.optimizer.dynamicLossScale = true;
    return cfg;
}

CpuNetwork makeNet(const NetworkConfig& cfg) {
    auto res = CpuNetwork::create(cfg);
    REQUIRE(res.ok());
    return std::move(res.value());
}

std::vector<float> randomVec(size_t n, uint64_t seed, float lo, float hi) {
    std::vector<float> v(n);
    Rng rng(seed);
    for (auto& x : v) x = rng.nextUniform(lo, hi);
    return v;
}

bool sameBits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool sameState(const CpuNetwork& a, const CpuNetwork& b) {
    bool same = sameBits(a.mlpMasterParams(), b.mlpMasterParams()) && sameBits(a.mlpEmaParams(), b.mlpEmaParams()) &&
                sameBits(a.encMasterParams(), b.encMasterParams()) && sameBits(a.encEmaParams(), b.encEmaParams()) &&
                a.mlpFp16Params() == b.mlpFp16Params() && a.mlpQuantized().weights == b.mlpQuantized().weights;
    for (uint32_t id = 0; id < a.networkCount(); ++id) {
        const auto& sa = a.mlpOptimStates()[id];
        const auto& sb = b.mlpOptimStates()[id];
        same = same && sa.step == sb.step && sa.currentLossScale == sb.currentLossScale &&
               sameBits(sa.m, sb.m) && sameBits(sa.v, sb.v) &&
               a.encOptimStates()[id].step == b.encOptimStates()[id].step &&
               sameBits(a.encOptimStates()[id].m, b.encOptimStates()[id].m);
    }
    return same;
}

// Training-mode forward (master weights, QAT fake quantization when enabled)
std::vector<float> trainingForward(const CpuNetwork& net, const std::vector<float>& in, uint32_t n, uint32_t id) {
    const uint64_t encPer = net.encParamsPerNetwork();
    std::vector<float> encoded(static_cast<size_t>(n) * net.encodedDim());
    net.encoding().forward(in, std::span<const float>(net.encMasterParams()).subspan(id * encPer, encPer), encoded, n);
    std::vector<float> y(static_cast<size_t>(n) * kOutD);
    MlpForwardCache cache;
    net.mlp().forwardTrain(encoded, net.mlpMasterParams(), y, cache, n, id, net.config().qat);
    return y;
}

} // namespace

TEST_CASE("tryInfer / tryInferMultiNetwork validate and match the legacy calls") {
    const CpuNetwork net = makeNet(apiConfig(LossType::L2));
    constexpr uint32_t N = 300;
    const auto in = randomVec(N * kInD, 1, 0.0f, 1.0f);
    std::vector<float> ref(N * kOutD), out(N * kOutD);
    net.infer(in, ref, N, true, CpuPrecisionMode::Fp16Emulated, 1);
    REQUIRE(net.tryInfer(in, out, N, true, CpuPrecisionMode::Fp16Emulated, 1).ok());
    CHECK(sameBits(ref, out));

    CHECK(net.tryInfer(in, out, N, true, CpuPrecisionMode::Fp32, 2).code == StatusCode::OutOfRange);
    CHECK(net.tryInfer(std::span<const float>(in).first(N * kInD - 1), out, N).code == StatusCode::InvalidArgument);
    CHECK(net.tryInfer(in, std::span<float>(out).first(10), N).code == StatusCode::InvalidArgument);
    CHECK(net.tryInfer(in, out, N, true, static_cast<CpuPrecisionMode>(9)).code == StatusCode::InvalidArgument);
    CHECK(net.tryInfer({}, {}, 0).ok());

    std::vector<uint32_t> ids(N, 1u);
    REQUIRE(net.tryInferMultiNetwork(in, ids, out, N, true, CpuPrecisionMode::Fp16Emulated).ok());
    CHECK(sameBits(ref, out));
    ids[17] = 2;
    CHECK_FALSE(net.tryInferMultiNetwork(in, ids, out, N).ok());
    CHECK_FALSE(net.tryInferMultiNetwork(in, std::span<const uint32_t>(ids).first(N - 1), out, N).ok());
}

TEST_CASE("tryTrainStep validates arguments and never applies a non-finite update") {
    auto a = makeNet(apiConfig(LossType::RelativeL2));
    auto b = makeNet(apiConfig(LossType::RelativeL2));
    constexpr uint32_t N = 1500;
    const auto in = randomVec(N * kInD, 2, 0.0f, 1.0f);
    auto tgt = randomVec(N * kOutD, 3, 0.1f, 0.9f);

    // Success path == legacy trainStep
    for (uint32_t id : {1u, 0u, 1u}) {
        const float la = a.trainStep(in, tgt, N, id);
        auto lb = b.tryTrainStep(in, tgt, N, id);
        REQUIRE(lb.ok());
        CHECK(la == lb.value());
    }
    CHECK(sameState(a, b));

    // Argument errors: no change
    CHECK(b.tryTrainStep(in, tgt, N, 2).status().code == StatusCode::OutOfRange);
    CHECK(b.tryTrainStep(std::span<const float>(in).first(N * kInD - 1), tgt, N).status().code == StatusCode::InvalidArgument);
    CHECK(b.tryTrainStep(in, std::span<const float>(tgt).first(N * kOutD - 1), N).status().code == StatusCode::InvalidArgument);
    auto zero = b.tryTrainStep({}, {}, 0);
    REQUIRE(zero.ok());
    CHECK(zero.value() == 0.0f);
    CHECK(sameState(a, b));

    // Non-finite loss (NaN target): error, nothing changes (not even the loss scale)
    auto bad = tgt;
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(b.tryTrainStep(in, bad, N, 1).status().code == StatusCode::InvalidArgument);
    CHECK(sameState(a, b));

    // Finite loss but overflowing gradients: parameters unchanged, shared loss scale halves
    b.mlpOptimStates()[1].currentLossScale = 3.0e38f;
    a.mlpOptimStates()[1].currentLossScale = 3.0e38f;
    auto far = tgt;
    for (auto& t : far) t = 1.0e4f;
    auto overflow = b.tryTrainStep(in, far, N, 1);
    CHECK(overflow.status().code == StatusCode::OutOfRange);
    CHECK(b.mlpOptimStates()[1].currentLossScale == 1.5e38f);
    CHECK(b.encOptimStates()[1].currentLossScale == 1.5e38f);
    b.mlpOptimStates()[1].currentLossScale = 3.0e38f;
    b.encOptimStates()[1].currentLossScale = a.encOptimStates()[1].currentLossScale;
    CHECK(sameState(a, b));

    // External loss is refused by tryTrainStep
    auto ext = makeNet(apiConfig(LossType::External));
    CHECK(ext.tryTrainStep(in, tgt, N).status().code == StatusCode::InvalidArgument);
}

TEST_CASE("trainStepFromOutputGrad with dL/dy = 2(y - t), gradScale = 1/(N*D) == L2 trainStep") {
    for (bool qat : {false, true}) {
        CAPTURE(qat);
        auto a = makeNet(apiConfig(LossType::L2, qat));
        auto b = makeNet(apiConfig(LossType::External, qat));
        for (uint32_t step = 0; step < 4; ++step) {
            const uint32_t N = 700 + 900 * step;
            const uint32_t id = step % 2u;
            const auto in = randomVec(static_cast<size_t>(N) * kInD, 10 + step, 0.0f, 1.0f);
            const auto tgt = randomVec(static_cast<size_t>(N) * kOutD, 20 + step, 0.1f, 0.9f);

            const auto y = trainingForward(b, in, N, id);
            std::vector<float> dLdOut(y.size());
            for (size_t i = 0; i < y.size(); ++i) dLdOut[i] = 2.0f * (y[i] - tgt[i]);

            const float la = a.trainStep(in, tgt, N, id);
            auto lb = b.trainStepFromOutputGrad(in, dLdOut, N, id, gradScaleMeanPerOutput(N, kOutD), la);
            REQUIRE(lb.ok());
            CHECK(lb.value() == la);
        }
        CHECK(sameState(a, b));
    }

    auto net = makeNet(apiConfig(LossType::External));
    std::vector<float> in(10 * kInD, 0.5f), d(10 * kOutD, 0.1f);
    CHECK(net.trainStepFromOutputGrad(in, std::span<const float>(d).first(29), 10, 0, 0.1f).status().code ==
          StatusCode::InvalidArgument);
    CHECK(net.trainStepFromOutputGrad(in, d, 10, 0, std::numeric_limits<float>::infinity()).status().code ==
          StatusCode::InvalidArgument);
    d[3] = std::numeric_limits<float>::quiet_NaN();
    const auto before = net.mlpMasterParams();
    CHECK(net.trainStepFromOutputGrad(in, d, 10, 0, 0.1f).status().code == StatusCode::InvalidArgument);
    CHECK(sameBits(before, net.mlpMasterParams()));
    CHECK(net.trainStepFromOutputGrad(in, d, 10, 5, 0.1f).status().code == StatusCode::OutOfRange);
    CHECK(gradScaleMean(4) == 0.25f);
    CHECK(gradScaleMeanPerOutput(3, 7) == static_cast<float>(1.0 / 21.0));
}

TEST_CASE("gatherIndex golden values (GPU port reference)") {
    CHECK(pcgHash(0u) == 129708002u);
    CHECK(pcgHash(1u) == 2831084092u);
    CHECK(pcgHash(0xDEADBEEFu) == 1730779506u);
    CHECK(gatherIndex(0, 0, 1000) == 65u);
    CHECK(gatherIndex(0, 1, 1000) == 271u);
    CHECK(gatherIndex(1, 0, 1000) == 750u);
    CHECK(gatherIndex(0x123456789ABCDEF0ull, 7, 65536) == 41552u);
    CHECK(gatherIndex(42, 123456, 4294967295u) == 1779701255u);
    CHECK(gatherIndex(~0ull, 5, 97) == 4u);
    CHECK(gatherIndex(9, 9, 0) == 0u);
    static_assert(gatherIndex(0, 0, 1000) == 65u);

    // Roughly uniform
    std::vector<uint32_t> hist(16, 0);
    for (uint32_t i = 0; i < 16000; ++i) ++hist[gatherIndex(1234, i, 16)];
    for (uint32_t h : hist) CHECK((h > 850 && h < 1150));
}

TEST_CASE("trainStepGather == tryTrainStep on the gathered batch") {
    constexpr uint32_t pool = 3000;
    const auto poolIn = randomVec(pool * kInD, 30, 0.0f, 1.0f);
    const auto poolTgt = randomVec(pool * kOutD, 31, 0.1f, 0.9f);

    auto a = makeNet(apiConfig(LossType::L1));
    auto b = makeNet(apiConfig(LossType::L1));
    constexpr uint32_t batch = 1200;
    constexpr uint64_t seed = 0xABCDEF0123ull;
    std::vector<float> in(batch * kInD), tgt(batch * kOutD);
    for (uint32_t i = 0; i < batch; ++i) {
        const uint32_t k = gatherIndex(seed, i, pool);
        std::copy_n(poolIn.begin() + k * kInD, kInD, in.begin() + i * kInD);
        std::copy_n(poolTgt.begin() + k * kOutD, kOutD, tgt.begin() + i * kOutD);
    }
    auto la = a.tryTrainStep(in, tgt, batch, 1);
    auto lb = b.trainStepGather(poolIn, poolTgt, pool, batch, seed, true, 1);
    REQUIRE(la.ok());
    REQUIRE(lb.ok());
    CHECK(la.value() == lb.value());
    CHECK(sameState(a, b));

    // Pool fits in the batch: sequential, whole pool once
    auto c = makeNet(apiConfig(LossType::L1));
    auto d = makeNet(apiConfig(LossType::L1));
    auto lc = c.tryTrainStep(poolIn, poolTgt, 800, 0);
    auto ld = d.trainStepGather(poolIn, poolTgt, 800, 1024, 5, true, 0);
    REQUIRE(lc.ok());
    REQUIRE(ld.ok());
    CHECK(lc.value() == ld.value());
    CHECK(sameState(c, d));

    CHECK(d.trainStepGather(poolIn, poolTgt, pool + 1, 64, 1, false).status().code == StatusCode::InvalidArgument);
    CHECK(d.trainStepGather(poolIn, poolTgt, pool, 64, 1, false, 3).status().code == StatusCode::OutOfRange);
}
