// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/core/qat.hpp"

#include <algorithm>

#include <cmath>
#include <limits>
#include <vector>

using namespace cynnl;

TEST_CASE("QAT INT8 training + Int8Dp4aEmulated & Fp16Emulated inference parity") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeFrequency(2, 3, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 2;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 1.5e-2f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.95f;
    cfg.qat.enabled = true;
    cfg.qat.quantizeHiddenActivations = true;
    cfg.seed = 314;

    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();

    constexpr uint32_t N = 128;
    std::vector<float> inputs(N * 2);
    std::vector<float> targets(N * 2);
    Rng rng(4004);
    for (uint32_t i = 0; i < N; ++i) {
        const float x = rng.nextUniform(-1.0f, 1.0f);
        const float y = rng.nextUniform(-1.0f, 1.0f);
        inputs[i * 2 + 0] = x;
        inputs[i * 2 + 1] = y;
        targets[i * 2 + 0] = std::sin(2.0f * x) + 0.5f * y;
        targets[i * 2 + 1] = std::cos(2.0f * y) - 0.5f * x;
    }

    const float loss0 = net.trainStep(inputs, targets, N);
    float lossEnd = loss0;
    for (int s = 0; s < 100; ++s) {
        lossEnd = net.trainStep(inputs, targets, N);
    }
    CHECK(lossEnd < loss0 * 0.1f);

    std::vector<float> outFp32(N * 2), outFp16(N * 2), outDp4a(N * 2);
    net.infer(inputs, outFp32, N, true, CpuPrecisionMode::Fp32);
    net.infer(inputs, outFp16, N, true, CpuPrecisionMode::Fp16Emulated);
    net.infer(inputs, outDp4a, N, true, CpuPrecisionMode::Int8Dp4aEmulated);

    float maxDiffFp16 = 0.0f;
    float meanDiffDp4a = 0.0f;
    for (size_t i = 0; i < outFp32.size(); ++i) {
        maxDiffFp16 = std::max(maxDiffFp16, std::fabs(outFp32[i] - outFp16[i]));
        meanDiffDp4a += std::fabs(outFp32[i] - outDp4a[i]);
    }
    meanDiffDp4a /= static_cast<float>(outFp32.size());

    const float lossDp4a = computeLossAndGrad(outDp4a, targets, {}, N, 2, {LossType::L2, 1e-2f, 1.0f, 1.0f});
    INFO("maxDiffFp16=" << maxDiffFp16 << " meanDiffDp4a=" << meanDiffDp4a << " lossDp4a=" << lossDp4a);
    CHECK(maxDiffFp16 < 1e-2f);
    CHECK(meanDiffDp4a < 0.08f);
    CHECK(lossDp4a < 0.06f);
}

TEST_CASE("EMA temporal stability under noisy online targets") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeIdentity(2);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 1;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 4e-2f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.96f;
    cfg.ema.biasCorrectedWarmup = true;
    cfg.seed = 55;

    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();

    constexpr uint32_t N = 32;
    std::vector<float> inputs(N * 2);
    std::vector<float> cleanTargets(N);
    Rng rng(5005);
    for (uint32_t i = 0; i < N; ++i) {
        inputs[i * 2 + 0] = rng.nextUniform(-1.0f, 1.0f);
        inputs[i * 2 + 1] = rng.nextUniform(-1.0f, 1.0f);
        cleanTargets[i] = 1.0f + 0.5f * inputs[i * 2 + 0];
    }

    // Warm up first
    for (int s = 0; s < 30; ++s) {
        net.trainStep(inputs, cleanTargets, N);
    }

    // Measure frame-to-frame prediction jitter with noisy targets
    std::vector<float> prevRaw(N), curRaw(N), prevEma(N), curEma(N);
    net.infer(inputs, prevRaw, N, false);
    net.infer(inputs, prevEma, N, true);

    double rawJitter = 0.0;
    double emaJitter = 0.0;
    std::vector<float> noisyTargets(N);

    for (int f = 0; f < 25; ++f) {
        for (uint32_t i = 0; i < N; ++i) {
            noisyTargets[i] = cleanTargets[i] + rng.nextUniform(-0.8f, 0.8f);
        }
        net.trainStep(inputs, noisyTargets, N);
        net.infer(inputs, curRaw, N, false);
        net.infer(inputs, curEma, N, true);

        for (uint32_t i = 0; i < N; ++i) {
            rawJitter += std::fabs(curRaw[i] - prevRaw[i]);
            emaJitter += std::fabs(curEma[i] - prevEma[i]);
        }
        prevRaw = curRaw;
        prevEma = curEma;
    }

    INFO("rawJitter=" << rawJitter << " emaJitter=" << emaJitter);
    CHECK(emaJitter < rawJitter * 0.4);
}

TEST_CASE("Optimizer SGD+momentum & dynamic loss scaling NaN guard") {
    OptimizerConfig cfg;
    cfg.type = OptimizerType::SGD;
    cfg.momentum = 0.9f;
    cfg.lossScale = 256.0f;
    cfg.dynamicLossScale = true;

    std::vector<float> params = {1.0f, -2.0f, 3.0f};
    OptimizerState st;
    st.init(params.size(), cfg);

    // Inject NaN gradient -> step must be skipped and lossScale halved
    std::vector<float> nanGrads = {0.1f, std::numeric_limits<float>::quiet_NaN(), 0.2f};
    const bool okNan = stepOptimizer(params, nanGrads, st, cfg, 0.1f);
    CHECK_FALSE(okNan);
    CHECK(st.currentLossScale == doctest::Approx(128.0f));
    CHECK(params[0] == 1.0f);

    // Valid gradient -> step succeeds
    std::vector<float> validGrads = {128.0f, -128.0f, 256.0f}; // scaled by 128 -> true grads {1, -1, 2}
    const bool okValid = stepOptimizer(params, validGrads, st, cfg, 0.1f);
    CHECK(okValid);
    CHECK(params[0] == doctest::Approx(0.9f).epsilon(1e-5));
    CHECK(params[1] == doctest::Approx(-1.9f).epsilon(1e-5));
    CHECK(params[2] == doctest::Approx(2.8f).epsilon(1e-5));
}

TEST_CASE("A huge finite gradient never freezes parameters") {
    for (const OptimizerType type : {OptimizerType::Adam, OptimizerType::SGD}) {
        CAPTURE(static_cast<int>(type));
        OptimizerConfig cfg;
        cfg.type = type;
        cfg.dynamicLossScale = true;
        std::vector<float> params(37, 1.0f);
        std::vector<float> grads(params.size(), 1.0f);
        OptimizerState st;
        st.init(params.size(), cfg);
        CHECK(stepOptimizer(params, grads, st, cfg, 1e-3f));

        // Its square does not fit in a float: the step is refused like one with an infinite gradient.
        for (const float huge : {1e25f, -3e38f}) {
            const auto before = params;
            const float scale = st.currentLossScale;
            grads[5] = huge;
            CHECK_FALSE(stepOptimizer(params, grads, st, cfg, 1e-3f));
            CHECK(params == before);
            CHECK(st.step == 1u);
            CHECK(st.currentLossScale == scale * 0.5f);
        }

        // A caller that applies it all the same gets finite moments and parameters.
        for (const float lossScale : {1.0f, 1e-10f}) {
            applyOptimizerStep(params, grads, st, cfg, 1e-3f, lossScale);
            for (const auto* values : {&st.m, &st.v}) {
                CHECK(std::all_of(values->begin(), values->end(), [](float x) { return std::isfinite(x); }));
            }
            CHECK(std::all_of(params.begin(), params.end(), [](float x) { return std::isfinite(x); }));
        }
    }

    // A whole network: one absurd target does not stop the training.
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeFrequency(2, 3, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 1;
    cfg.loss = LossType::L2;
    auto res = CpuNetwork::create(cfg);
    REQUIRE(res.ok());
    auto& net = res.value();
    const std::vector<float> in = {0.1f, 0.7f, 0.4f, 0.2f};
    const std::vector<float> normal = {0.5f, -0.5f};
    const std::vector<float> absurd = {1e25f, -0.5f};
    (void)net.trainStep(in, normal, 2);
    const auto before = net.mlpMasterParams();
    (void)net.trainStep(in, absurd, 2);
    CHECK(net.mlpMasterParams() == before);
    CHECK(net.mlpOptimStates()[0].step == 1u);
    CHECK(std::all_of(net.mlpOptimStates()[0].v.begin(), net.mlpOptimStates()[0].v.end(),
                      [](float x) { return std::isfinite(x); }));
}

TEST_CASE("Public QAT fake quantization == INT8 DP4a weight quantization, QAT forward ~ Int8 inference") {
    MlpConfig cfg;
    cfg.hiddenWidth = 32;
    cfg.hiddenLayers = 2;
    cfg.outputDim = 3;
    cfg.hiddenActivation = cynnl::Activation::SiLU;
    auto res = CpuMlp::create(16, cfg, 2);
    REQUIRE(res.ok());
    const CpuMlp& mlp = res.value();
    std::vector<float> params(static_cast<size_t>(mlp.totalParamCount()));
    mlp.initParams(params, 5);
    QuantizedMlpWeights q;
    mlp.quantizeInt8(params, q);

    // Weights: fq(row) == q * scale bit for bit, scales identical
    const float* net1 = params.data() + mlp.paramsPerNetwork();
    uint32_t wOff = 0, sOff = 0;
    for (const auto& lay : mlp.layers()) {
        for (uint32_t o = 0; o < lay.outDim; ++o) {
            std::vector<float> fq(lay.inDim);
            const float scale = fakeQuantizeWeightsRow({net1 + lay.weightOffset + o * lay.inDim, lay.inDim}, fq);
            CHECK(scale == q.scales[q.scalesPerNetwork + sOff + o]);
            for (uint32_t i = 0; i < lay.inDim; ++i) {
                const float ref = static_cast<float>(q.weights[q.weightsPerNetwork + wOff + o * lay.inDim + i]) * scale;
                CHECK(fq[i] == ref);
            }
        }
        wOff += lay.outDim * lay.inDim;
        sOff += lay.outDim;
    }

    // Activations: values on the 127-level grid, max element preserved, NaN -> 0
    std::vector<float> act = {0.3f, -1.27f, 0.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f};
    std::vector<float> fqAct(act.size());
    const float aScale = fakeQuantizeActivations(act, fqAct);
    CHECK(aScale == 1.27f / 127.0f);
    CHECK(fqAct[1] == -127.0f * aScale);
    CHECK(fqAct[3] == 0.0f);
    CHECK(int8SymmetricScale(0.0f) == 1.0f);

    // QAT training forward (fake quant weights + activations) vs Int8Dp4aEmulated inference
    constexpr uint32_t N = 256;
    std::vector<float> in(N * 16);
    Rng rng(6);
    for (auto& x : in) x = rng.nextUniform(-1.0f, 1.0f);
    QatConfig qat;
    qat.enabled = true;
    qat.quantizeHiddenActivations = true;
    std::vector<float> yQat(N * 3), yInt8(N * 3);
    MlpForwardCache cache;
    mlp.forwardTrain(in, params, yQat, cache, N, 1, qat);
    mlp.forward(in, params, yInt8, N, 1, CpuPrecisionMode::Int8Dp4aEmulated, &q);
    float worst = 0.0f;
    for (size_t i = 0; i < yQat.size(); ++i) {
        worst = std::max(worst, std::fabs(yQat[i] - yInt8[i]) / std::max(1.0f, std::fabs(yInt8[i])));
    }
    CAPTURE(worst);
    CHECK(worst < 1e-4f);
}
