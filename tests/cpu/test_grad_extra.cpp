// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Additional finite-difference / reference gradient checks (0.3, N5): QAT straight-through
// estimator, piecewise-linear hidden activations, encoder inputs exactly at 0 and 1,
// multi-network slicing and hidden width 48.

#include <doctest/doctest.h>

#include "cynnl/core/grad_check.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/core/numerics.hpp"

#include <cmath>
#include <vector>

using namespace cynnl;

namespace {

std::vector<float> randomVec(size_t n, float lo, float hi, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> v(n);
    for (auto& x : v) x = rng.nextUniform(lo, hi);
    return v;
}

// Reference per-output-channel fake quantization (same rule as the CPU QAT / DP4a path).
void refFakeQuantRow(const float* src, float* dst, uint32_t n) {
    float maxAbs = 0.0f;
    for (uint32_t i = 0; i < n; ++i) maxAbs = std::max(maxAbs, std::fabs(src[i]));
    const float scale = (maxAbs > 1e-8f) ? (maxAbs / 127.0f) : 1.0f;
    const float inv = 1.0f / scale;
    for (uint32_t i = 0; i < n; ++i) dst[i] = static_cast<float>(quantizeToInt8(src[i] * inv)) * scale;
}

std::vector<float> fakeQuantizedParams(const CpuMlp& mlp, const std::vector<float>& params, uint32_t net) {
    std::vector<float> q = params;
    const size_t base = static_cast<size_t>(net) * mlp.paramsPerNetwork();
    for (const auto& lay : mlp.layers()) {
        for (uint32_t o = 0; o < lay.outDim; ++o) {
            const size_t off = base + lay.weightOffset + static_cast<size_t>(o) * lay.inDim;
            refFakeQuantRow(params.data() + off, q.data() + off, lay.inDim);
        }
    }
    return q;
}

double maxRelDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        m = std::max(m, d / std::max(1.0, std::fabs(static_cast<double>(b[i]))));
    }
    return m;
}

} // namespace

TEST_CASE("QAT (weights only): STE gradient == gradient of the fake-quantized network") {
    MlpConfig cfg;
    cfg.hiddenWidth = 16;
    cfg.hiddenLayers = 2;
    cfg.outputDim = 3;
    cfg.hiddenActivation = Activation::SiLU;
    auto mlpRes = CpuMlp::create(8, cfg, 2);
    REQUIRE(mlpRes.ok());
    const auto& mlp = mlpRes.value();
    std::vector<float> params(static_cast<size_t>(mlp.totalParamCount()));
    mlp.initParams(params, 77);
    const auto inputs = randomVec(5 * 8, -1.0f, 1.0f, 78);
    const auto dOut = randomVec(5 * 3, -1.0f, 1.0f, 79);
    const uint32_t net = 1;

    QatConfig qat;
    qat.enabled = true;
    qat.quantizeHiddenActivations = false;

    std::vector<float> outQat(5 * 3), outRef(5 * 3);
    MlpForwardCache cacheQat, cacheRef;
    mlp.forwardTrain(inputs, params, outQat, cacheQat, 5, net, qat);
    const auto qParams = fakeQuantizedParams(mlp, params, net);
    mlp.forwardTrain(inputs, qParams, outRef, cacheRef, 5, net);
    CHECK(outQat == outRef);

    std::vector<float> dQat(params.size(), 0.0f), dRef(params.size(), 0.0f);
    std::vector<float> dInQat(5 * 8), dInRef(5 * 8);
    mlp.backward(inputs, params, cacheQat, dOut, dQat, dInQat, net, qat);
    mlp.backward(inputs, qParams, cacheRef, dOut, dRef, dInRef, net);
    CHECK(maxRelDiff(dQat, dRef) < 1e-6);
    CHECK(maxRelDiff(dInQat, dInRef) < 1e-6);

    // And that gradient is the true gradient of the (plain) network at the quantized weights.
    GradCheckOptions opt;
    opt.eps = 1e-3f;
    opt.absTol = 2e-3;
    opt.relTol = 1e-2;
    auto rep = checkMlpWeightGradient(mlp, inputs, qParams, 5, net, opt);
    INFO(rep.detail);
    CHECK(rep.passed);
}

TEST_CASE("QAT (weights + activations): STE backward matches a hand-written reference") {
    MlpConfig cfg;
    cfg.hiddenWidth = 16;
    cfg.hiddenLayers = 1;
    cfg.outputDim = 2;
    cfg.hiddenActivation = Activation::LeakyReLU;
    cfg.leakyReluAlpha = 0.1f;
    cfg.outputActivation = Activation::None;
    constexpr uint32_t inD = 5, H = 16, outD = 2, N = 3;
    auto mlpRes = CpuMlp::create(inD, cfg, 1);
    REQUIRE(mlpRes.ok());
    const auto& mlp = mlpRes.value();
    std::vector<float> params(static_cast<size_t>(mlp.totalParamCount()));
    mlp.initParams(params, 5);
    for (size_t i = 0; i < params.size(); ++i) params[i] += 0.01f * static_cast<float>(i % 7); // non-zero biases
    const auto inputs = randomVec(N * inD, -1.0f, 1.0f, 6);
    const auto dOut = randomVec(N * outD, -1.0f, 1.0f, 7);

    QatConfig qat;
    qat.enabled = true;
    qat.quantizeHiddenActivations = true;
    std::vector<float> out(N * outD);
    MlpForwardCache cache;
    mlp.forwardTrain(inputs, params, out, cache, N, 0, qat);
    std::vector<float> dParams(params.size(), 0.0f), dIn(N * inD);
    mlp.backward(inputs, params, cache, dOut, dParams, dIn, 0, qat);

    const auto& L0 = mlp.layers()[0];
    const auto& L1 = mlp.layers()[1];
    const auto qp = fakeQuantizedParams(mlp, params, 0);
    std::vector<float> refD(params.size(), 0.0f), refDIn(N * inD, 0.0f), refOut(N * outD);
    auto fqVec = [](const float* src, float* dst, uint32_t n) { refFakeQuantRow(src, dst, n); };
    for (uint32_t s = 0; s < N; ++s) {
        float a0[inD], z0[H], h[H], a1[H], g0[H];
        fqVec(&inputs[s * inD], a0, inD);
        for (uint32_t o = 0; o < H; ++o) {
            float acc = params[L0.biasOffset + o];
            for (uint32_t i = 0; i < inD; ++i) acc += qp[L0.weightOffset + o * inD + i] * a0[i];
            z0[o] = acc;
            h[o] = acc > 0.0f ? acc : 0.1f * acc;
        }
        fqVec(h, a1, H);
        const float* g1 = &dOut[s * outD];
        for (uint32_t o = 0; o < outD; ++o) {
            float acc = params[L1.biasOffset + o];
            for (uint32_t i = 0; i < H; ++i) acc += qp[L1.weightOffset + o * H + i] * a1[i];
            refOut[s * outD + o] = acc;
            refD[L1.biasOffset + o] += g1[o];
            for (uint32_t i = 0; i < H; ++i) refD[L1.weightOffset + o * H + i] += g1[o] * a1[i];
        }
        for (uint32_t i = 0; i < H; ++i) {
            float dh = 0.0f;
            for (uint32_t o = 0; o < outD; ++o) dh += g1[o] * qp[L1.weightOffset + o * H + i];
            g0[i] = z0[i] > 0.0f ? dh : 0.1f * dh; // STE through the activation fake-quant
        }
        for (uint32_t o = 0; o < H; ++o) {
            refD[L0.biasOffset + o] += g0[o];
            for (uint32_t i = 0; i < inD; ++i) refD[L0.weightOffset + o * inD + i] += g0[o] * a0[i];
        }
        for (uint32_t i = 0; i < inD; ++i) {
            float acc = 0.0f;
            for (uint32_t o = 0; o < H; ++o) acc += g0[o] * qp[L0.weightOffset + o * inD + i];
            refDIn[s * inD + i] = acc;
        }
    }
    CHECK(maxRelDiff(out, refOut) < 1e-5);
    CHECK(maxRelDiff(dParams, refD) < 1e-5);
    CHECK(maxRelDiff(dIn, refDIn) < 1e-5);
}

TEST_CASE("MLP gradients with piecewise-linear hidden activations (ReLU, LeakyReLU, HardSwish)") {
    for (Activation act : {Activation::ReLU, Activation::LeakyReLU, Activation::HardSwish}) {
        MlpConfig cfg;
        cfg.hiddenWidth = 32;
        cfg.hiddenLayers = 2;
        cfg.outputDim = 3;
        cfg.hiddenActivation = act;
        cfg.leakyReluAlpha = 0.05f;
        auto mlpRes = CpuMlp::create(16, cfg, 1);
        REQUIRE(mlpRes.ok());
        const auto& mlp = mlpRes.value();
        std::vector<float> params(static_cast<size_t>(mlp.totalParamCount()));
        mlp.initParams(params, 300 + static_cast<uint64_t>(act));
        for (size_t i = 0; i < params.size(); ++i) params[i] *= (act == Activation::HardSwish) ? 2.0f : 1.0f;
        const auto inputs = randomVec(4 * 16, -1.0f, 1.0f, 400 + static_cast<uint64_t>(act));

        // eps = 1e-3: no pre-activation lies within the perturbation of a kink for this seed
        // (smaller eps is dominated by float32 round-off in the central difference).
        GradCheckOptions opt;
        opt.eps = 1e-3f;
        opt.absTol = 3e-3;
        opt.relTol = 1e-2;
        opt.maxIndicesToCheck = 256;
        auto repW = checkMlpWeightGradient(mlp, inputs, params, 4, 0, opt);
        INFO("act=" << static_cast<int>(act) << " W: " << repW.detail);
        CHECK(repW.passed);
        auto repX = checkMlpInputGradient(mlp, inputs, params, 4, 0, opt);
        INFO("act=" << static_cast<int>(act) << " X: " << repX.detail);
        CHECK(repX.passed);
    }
}

TEST_CASE("Encoder gradients with inputs exactly at 0 and 1") {
    const std::vector<float> in2 = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.37f};
    const std::vector<float> in3 = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.41f, 1.0f, 0.23f, 0.0f};

    struct Case { EncodingConfig cfg; const std::vector<float>* inputs; uint32_t n; };
    const Case cases[] = {
        {EncodingConfig::makeGrid2D(4, 2, 4, 1.5f), &in2, 4},
        {EncodingConfig::makeHashGrid3D(5, 2, 4, 1.7f, 8), &in3, 4},
    };
    for (const auto& c : cases) {
        auto encRes = createEncoding(c.cfg);
        REQUIRE(encRes.ok());
        const auto& enc = *encRes.value();
        const auto params = randomVec(static_cast<size_t>(enc.paramCount()), -0.5f, 0.5f, 901);
        const uint32_t inD = enc.inputDim();

        // Parameter gradients: the inputs are fixed, central differences are exact here.
        GradCheckOptions opt;
        opt.eps = 1e-3f;
        opt.absTol = 1e-3;
        opt.relTol = 1e-2;
        auto repP = checkEncodingParamGradient(enc, *c.inputs, params, c.n, opt);
        INFO("type=" << static_cast<int>(c.cfg.type) << " params: " << repP.detail);
        CHECK(repP.passed);

        // Input gradients: the clamp makes 0 and 1 kinks, so compare with the inward one-sided
        // difference (the analytical gradient uses the interior cell).
        const auto dOut = randomVec(c.n * enc.outputDim(), -1.0f, 1.0f, 902);
        std::vector<float> dIn(c.n * inD);
        enc.backward(*c.inputs, params, dOut, {}, dIn, c.n);
        std::vector<float> base(c.n * enc.outputDim()), pert(c.n * enc.outputDim());
        enc.forward(*c.inputs, params, base, c.n);
        const float h = 1e-3f;
        for (size_t i = 0; i < c.inputs->size(); ++i) {
            auto mutated = *c.inputs;
            const float x = mutated[i];
            const float step = (x >= 1.0f) ? -h : h;
            mutated[i] = x + step;
            enc.forward(mutated, params, pert, c.n);
            double num = 0.0;
            for (size_t k = 0; k < pert.size(); ++k) num += (static_cast<double>(pert[k]) - base[k]) * dOut[k];
            num /= static_cast<double>(step);
            INFO("input index " << i << " x=" << x);
            CHECK(std::fabs(num - dIn[i]) <= 2e-3 + 1e-2 * std::fabs(num));
        }
    }

    // Smooth encodings: central differences straddling 0 and 1 are fine.
    for (const auto& cfg : {EncodingConfig::makeOneBlob(2, 16), EncodingConfig::makeFrequency(2, 4, true)}) {
        auto encRes = createEncoding(cfg);
        REQUIRE(encRes.ok());
        GradCheckOptions opt;
        opt.eps = 5e-4f;
        opt.absTol = 3e-3;
        opt.relTol = 2e-2;
        auto rep = checkEncodingInputGradient(*encRes.value(), in2, {}, 4, opt);
        INFO("type=" << static_cast<int>(cfg.type) << " " << rep.detail);
        CHECK(rep.passed);
    }
}

TEST_CASE("End-to-end gradients: networkCount = 3, networkId = 2, hidden width 48") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeGrid2D(3, 2, 4, 1.5f)},
        {2, EncodingConfig::makeFrequency(3, 3, false)}}, true);
    cfg.mlp.hiddenWidth = 48;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 2;
    cfg.mlp.hiddenActivation = Activation::SiLU;
    cfg.loss = LossType::L2;
    cfg.networkCount = 3;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();
    Rng rng(4242);
    for (auto& p : net.encMasterParams()) p = rng.nextUniform(-0.4f, 0.4f);

    const auto inputs = randomVec(4 * 5, 0.05f, 0.95f, 31);
    const auto targets = randomVec(4 * 2, -1.0f, 1.0f, 32);

    GradCheckOptions opt;
    opt.eps = 1e-3f;
    opt.absTol = 1e-3;
    opt.relTol = 2e-2;
    opt.maxIndicesToCheck = 192;
    auto repMlp = checkNetworkEndToEndGradient(net, inputs, targets, 4, false, 2, opt);
    INFO("MLP: " << repMlp.detail);
    CHECK(repMlp.passed);
    auto repEnc = checkNetworkEndToEndGradient(net, inputs, targets, 4, true, 2, opt);
    INFO("Encoding: " << repEnc.detail);
    CHECK(repEnc.passed);

    // Width 48 MLP alone (weights and inputs)
    auto repW = checkMlpWeightGradient(net.mlp(), randomVec(4 * net.encodedDim(), -1.0f, 1.0f, 33),
                                       net.mlpMasterParams(), 4, 2, opt);
    INFO("W48: " << repW.detail);
    CHECK(repW.passed);
}

TEST_CASE("Grad check reports 'nothing checked' as not passed") {
    auto idRes = createEncoding(EncodingConfig::makeIdentity(3));
    REQUIRE(idRes.ok());
    std::vector<float> in(6, 0.5f);
    auto rep = checkEncodingParamGradient(*idRes.value(), in, {}, 2);
    CHECK_FALSE(rep.passed);
    CHECK(rep.checkedCount == 0u);
    CHECK(rep.detail.find("nothing checked") != std::string::npos);

    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeFrequency(2, 2, false);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 1;
    cfg.mlp.outputDim = 1;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    std::vector<float> x(4, 0.2f), t(2, 0.1f);
    auto repEnc = checkNetworkEndToEndGradient(netRes.value(), x, t, 2, true);
    CHECK_FALSE(repEnc.passed);
    CHECK(repEnc.detail.find("nothing checked") != std::string::npos);

    GradCheckOptions zero;
    zero.maxIndicesToCheck = 0;
    auto repZero = checkMlpWeightGradient(netRes.value().mlp(), std::vector<float>(2 * 8, 0.3f),
                                          netRes.value().mlpMasterParams(), 2, 0, zero);
    CHECK_FALSE(repZero.passed);
    CHECK(repZero.checkedCount == 0u);
}
