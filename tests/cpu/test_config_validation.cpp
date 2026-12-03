// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/config.hpp"
#include "cynnl/core/loss.hpp"
#include "cynnl/core/network.hpp"

#include <cmath>
#include <limits>
#include <vector>

using namespace cynnl;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

NetworkConfig smallConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeFrequency(2, 4, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 2;
    return cfg;
}

} // namespace

TEST_CASE("validateNetworkConfig: enum ranges") {
    CHECK(validateNetworkConfig(smallConfig()).ok());
    {
        auto c = smallConfig();
        c.loss = static_cast<LossType>(99);
        CHECK_FALSE(validateNetworkConfig(c).ok());
        c.loss = LossType::External;
        CHECK(validateNetworkConfig(c).ok());
    }
    {
        auto c = smallConfig();
        c.optimizer.type = static_cast<OptimizerType>(7);
        CHECK_FALSE(validateNetworkConfig(c).ok());
    }
    {
        auto c = smallConfig();
        c.mlp.hiddenActivation = static_cast<Activation>(42);
        CHECK_FALSE(validateNetworkConfig(c).ok());
        c = smallConfig();
        c.mlp.outputActivation = static_cast<Activation>(8);
        CHECK_FALSE(validateNetworkConfig(c).ok());
    }
    {
        auto c = smallConfig();
        c.encoding.type = static_cast<EncodingType>(200);
        CHECK_FALSE(validateNetworkConfig(c).ok());
        c.encoding = EncodingConfig::makeComposite(3, {{0, EncodingConfig::makeIdentity(3)}}, false);
        c.encoding.slices[0].config.type = static_cast<EncodingType>(9);
        CHECK_FALSE(validateNetworkConfig(c).ok());
    }
}

TEST_CASE("validateNetworkConfig: non-finite and out-of-range floats") {
    std::vector<float NetworkConfig::*> topFloats = {&NetworkConfig::lossEpsilon, &NetworkConfig::huberDelta};
    for (auto m : topFloats) {
        for (float bad : {kNaN, kInf, -kInf, 0.0f, -1.0f}) {
            auto c = smallConfig();
            c.*m = bad;
            CHECK_FALSE(validateNetworkConfig(c).ok());
        }
    }

    std::vector<float OptimizerConfig::*> optFloats = {
        &OptimizerConfig::learningRate, &OptimizerConfig::encodingLearningRate, &OptimizerConfig::beta1,
        &OptimizerConfig::beta2, &OptimizerConfig::epsilon, &OptimizerConfig::momentum,
        &OptimizerConfig::weightDecay, &OptimizerConfig::lossScale};
    for (auto m : optFloats) {
        for (float bad : {kNaN, kInf, -kInf, -0.5f}) {
            auto c = smallConfig();
            c.optimizer.*m = bad;
            CHECK_FALSE(validateNetworkConfig(c).ok());
        }
    }

    std::vector<float MlpConfig::*> mlpFloats = {
        &MlpConfig::leakyReluAlpha, &MlpConfig::softplusBeta, &MlpConfig::safeExpMaxLog,
        &MlpConfig::outputLayerInitScale};
    for (auto m : mlpFloats) {
        for (float bad : {kNaN, kInf, -kInf}) {
            auto c = smallConfig();
            c.mlp.*m = bad;
            CHECK_FALSE(validateNetworkConfig(c).ok());
        }
    }

    auto check = [](auto mutate, bool expectOk) {
        auto c = smallConfig();
        mutate(c);
        CHECK(validateNetworkConfig(c).ok() == expectOk);
    };
    check([](NetworkConfig& c) { c.optimizer.beta1 = 1.0f; }, false);
    check([](NetworkConfig& c) { c.optimizer.beta1 = 0.0f; }, true);
    check([](NetworkConfig& c) { c.optimizer.beta2 = 1.0f; }, false);
    check([](NetworkConfig& c) { c.optimizer.epsilon = 0.0f; }, false);
    check([](NetworkConfig& c) { c.optimizer.momentum = 1.0f; }, false);
    check([](NetworkConfig& c) { c.optimizer.momentum = 0.0f; }, true);
    check([](NetworkConfig& c) { c.optimizer.weightDecay = 0.0f; }, true);
    check([](NetworkConfig& c) { c.optimizer.learningRate = 0.0f; }, true);
    check([](NetworkConfig& c) { c.optimizer.lossScale = 0.0f; }, false);
    check([](NetworkConfig& c) { c.mlp.softplusBeta = 0.0f; }, false);
    check([](NetworkConfig& c) { c.mlp.outputLayerInitScale = 0.0f; }, false);
    check([](NetworkConfig& c) { c.mlp.leakyReluAlpha = -0.2f; }, true);
    check([](NetworkConfig& c) { c.ema.decay = 1.0f; }, false);
    check([](NetworkConfig& c) { c.ema.decay = kNaN; }, false);
    check([](NetworkConfig& c) { c.ema.decay = 0.0f; }, true);
    check([](NetworkConfig& c) { c.encoding = EncodingConfig::makeGrid2D(2, 2, 4, kNaN); }, false);
}

TEST_CASE("validateNetworkConfig: size caps") {
    auto check = [](const EncodingConfig& enc, bool expectOk, uint32_t networkCount = 1) {
        auto c = smallConfig();
        c.encoding = enc;
        c.networkCount = networkCount;
        const Status st = validateNetworkConfig(c);
        INFO(st.message);
        CHECK(st.ok() == expectOk);
    };

    check(EncodingConfig::makeIdentity(64), true);
    check(EncodingConfig::makeIdentity(65), false);
    check(EncodingConfig::makeOneBlob(65, 2), false);
    check(EncodingConfig::makeFrequency(4, 16, false), true);  // 4 * 32 = 128
    check(EncodingConfig::makeFrequency(1, 17, false), false); // > 16 octaves
    check(EncodingConfig::makeFrequency(8, 16, false), false); // 256 > 128 encoded dims
    check(EncodingConfig::makeOneBlob(2, 64), true);           // 128
    check(EncodingConfig::makeOneBlob(3, 64), false);          // 192

    // Grid2D: per-level resolution <= 65536, parameters <= 2^31 per network
    check(EncodingConfig::makeGrid2D(8, 2, 2, 8.0f), false);   // 2 * 8^7 > 65536
    check(EncodingConfig::makeGrid2D(2, 2, 4, 8.5f), false);   // perLevelScale > 8
    check(EncodingConfig::makeGrid2D(2, 2, 4, 0.5f), false);   // perLevelScale < 1
    check(EncodingConfig::makeGrid2D(3, 8, 32768, 2.0f), false); // 65537^2 * 8 floats > 2^31
    check(EncodingConfig::makeGrid2D(4, 2, 16, 2.0f), true);

    // HashGrid3D: per-axis resolution <= 2^21
    check(EncodingConfig::makeHashGrid3D(18, 2, 16, 2.0f, 19), true);  // 16 * 2^17 = 2^21
    check(EncodingConfig::makeHashGrid3D(19, 2, 16, 2.0f, 19), false); // 2^22
    check(EncodingConfig::makeHashGrid3D(4, 2, 16, 2.0f, 25), false);  // log2HashmapSize

    // Total parameter budget across networks (validation only, nothing is allocated)
    const auto bigHash = EncodingConfig::makeHashGrid3D(16, 2, 16, 2.0f, 24); // ~2^29 floats
    check(bigHash, true, 4);
    check(bigHash, false, 11);
    check(EncodingConfig::makeIdentity(3), true, 4096);
    check(EncodingConfig::makeIdentity(3), false, 4097);
    check(EncodingConfig::makeIdentity(3), false, 0);
}

TEST_CASE("validateNetworkConfig: Composite offsets and nesting") {
    auto c = smallConfig();
    c.encoding = EncodingConfig::makeComposite(4, {{0xFFFFFFFFu, EncodingConfig::makeIdentity(2)}}, false);
    CHECK_FALSE(validateNetworkConfig(c).ok()); // inputOffset + inputDim overflows 32 bits

    c.encoding = EncodingConfig::makeComposite(4, {{2, EncodingConfig::makeIdentity(2)}}, false);
    CHECK(validateNetworkConfig(c).ok());
    c.encoding = EncodingConfig::makeComposite(4, {{3, EncodingConfig::makeIdentity(2)}}, false);
    CHECK_FALSE(validateNetworkConfig(c).ok());

    auto nest = [](uint32_t depth) {
        EncodingConfig e = EncodingConfig::makeIdentity(2);
        for (uint32_t i = 0; i < depth; ++i) {
            e = EncodingConfig::makeComposite(2, {{0, e}}, false);
        }
        return e;
    };
    c.encoding = nest(9); // top level = depth 0 .. innermost composite = depth 8
    CHECK(validateNetworkConfig(c).ok());
    c.encoding = nest(10);
    CHECK_FALSE(validateNetworkConfig(c).ok());

    // The 16-aligned composite output counts towards the 128 cap:
    // 4 * 31 + 1 = 125 -> aligned 128 accepted, 125 + 4 = 129 rejected.
    c.encoding = EncodingConfig::makeComposite(5, {{0, EncodingConfig::makeTriangleWave(4, 30, true)},
                                                   {4, EncodingConfig::makeIdentity(1)}}, true);
    CHECK(computeEncodingOutputDim(c.encoding) == 128u);
    CHECK(validateNetworkConfig(c).ok());
    c.encoding.slices.push_back({0, EncodingConfig::makeIdentity(4)});
    CHECK_FALSE(validateNetworkConfig(c).ok());
}

TEST_CASE("Hidden width: any multiple of 16 in [16, 128] (width 48 trains on CPU)") {
    for (uint32_t w : {16u, 48u, 80u, 112u, 128u}) {
        MlpConfig m;
        m.hiddenWidth = w;
        CHECK(validateMlpConfig(m).ok());
    }
    for (uint32_t w : {0u, 8u, 40u, 144u, 256u}) {
        MlpConfig m;
        m.hiddenWidth = w;
        CHECK_FALSE(validateMlpConfig(m).ok());
    }

    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeIdentity(2);
    cfg.mlp.hiddenWidth = 48;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 1;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 1e-2f;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();
    CHECK(net.mlp().layers()[0].outDim == 48u);

    constexpr uint32_t N = 64;
    std::vector<float> in(N * 2), tgt(N);
    Rng rng(9);
    for (uint32_t i = 0; i < N; ++i) {
        in[i * 2] = rng.nextUniform(-1.0f, 1.0f);
        in[i * 2 + 1] = rng.nextUniform(-1.0f, 1.0f);
        tgt[i] = 0.5f * in[i * 2] - 0.25f * in[i * 2 + 1];
    }
    const float l0 = net.trainStep(in, tgt, N);
    float l = l0;
    for (int s = 0; s < 60; ++s) {
        l = net.trainStep(in, tgt, N);
    }
    CHECK(l < l0 * 0.2f);
}

TEST_CASE("MlpConfig::outputLayerInitScale scales only the output layer") {
    NetworkConfig cfg = smallConfig();
    auto a = CpuNetwork::create(cfg);
    REQUIRE(a.ok());
    cfg.mlp.outputLayerInitScale = 1.0f;
    auto b = CpuNetwork::create(cfg);
    REQUIRE(b.ok());
    CHECK(a.value().mlpMasterParams() == b.value().mlpMasterParams()); // default is bit-identical

    cfg.mlp.outputLayerInitScale = 0.25f;
    auto c = CpuNetwork::create(cfg);
    REQUIRE(c.ok());
    const auto& ref = a.value().mlpMasterParams();
    const auto& scaled = c.value().mlpMasterParams();
    const auto layers = a.value().mlp().layers();
    const auto& last = layers.back();
    for (size_t i = 0; i < ref.size(); ++i) {
        const bool inLastWeights = i >= last.weightOffset && i < last.weightOffset + last.outDim * last.inDim;
        CHECK(scaled[i] == (inLastWeights ? ref[i] * 0.25f : ref[i]));
    }
}

TEST_CASE("checkCompatible compares topology, not hyperparameters") {
    NetworkConfig a;
    a.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}}, true);
    a.mlp.hiddenWidth = 32;
    NetworkConfig b = a;
    CHECK(checkCompatible(a, b).ok());

    b.optimizer.learningRate = 0.5f;
    b.loss = LossType::L1;
    b.seed = 7;
    b.mlp.outputLayerInitScale = 0.1f;
    b.encoding.slices[0].config.numBins = 77; // field unused by HashGrid3D
    CHECK(checkCompatible(a, b).ok());

    auto expectDiff = [&](auto mutate) {
        NetworkConfig c = a;
        mutate(c);
        const Status st = checkCompatible(a, c);
        INFO(st.message);
        CHECK_FALSE(st.ok());
    };
    expectDiff([](NetworkConfig& c) { c.mlp.hiddenWidth = 64; });
    expectDiff([](NetworkConfig& c) { c.mlp.hiddenLayers = 3; });
    expectDiff([](NetworkConfig& c) { c.mlp.outputDim = 4; });
    expectDiff([](NetworkConfig& c) { c.mlp.hiddenActivation = Activation::SiLU; });
    expectDiff([](NetworkConfig& c) { c.mlp.useBias = false; });
    expectDiff([](NetworkConfig& c) { c.networkCount = 2; });
    expectDiff([](NetworkConfig& c) { c.ema.enabled = false; });
    expectDiff([](NetworkConfig& c) { c.encoding.slices[0].config.perLevelScale = 1.7f; });
    expectDiff([](NetworkConfig& c) { c.encoding.slices[1].inputOffset = 2; });
    expectDiff([](NetworkConfig& c) { c.encoding.alignOutputTo16 = false; });
}

TEST_CASE("LossType::External is rejected by computeLossAndGrad") {
    std::vector<float> pred = {1.0f, 2.0f}, tgt = {0.0f, 0.0f}, d = {5.0f, 5.0f};
    LossParams lp;
    lp.type = LossType::External;
    const float l = computeLossAndGrad(pred, tgt, d, 1, 2, lp);
    CHECK(std::isnan(l));
    CHECK(d[0] == 0.0f);
    CHECK(d[1] == 0.0f);
}
