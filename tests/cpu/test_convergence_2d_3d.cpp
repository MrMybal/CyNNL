// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

using namespace cynnl;

TEST_CASE("Convergence 2D: MultiResGrid2D + MLP reconstructs 2D RGB field") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeGrid2D(4, 2, 4, 1.8f);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.loss = LossType::L2;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 2e-2f;
    cfg.optimizer.encodingLearningRate = 3e-2f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.95f;
    cfg.seed = 42;

    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();

    // Generate 256 samples of a smooth 2D RGB texture function
    constexpr uint32_t N = 256;
    std::vector<float> inputs(N * 2);
    std::vector<float> targets(N * 3);
    Rng rng(1001);
    for (uint32_t i = 0; i < N; ++i) {
        const float u = rng.nextUniform(0.02f, 0.98f);
        const float v = rng.nextUniform(0.02f, 0.98f);
        inputs[i * 2 + 0] = u;
        inputs[i * 2 + 1] = v;
        targets[i * 3 + 0] = 0.5f + 0.4f * std::sin(6.283185f * u) * std::cos(3.141592f * v);
        targets[i * 3 + 1] = 0.3f + 0.5f * u * v;
        targets[i * 3 + 2] = 0.5f + 0.35f * std::cos(6.283185f * (u - v));
    }

    const float initialLoss = net.trainStep(inputs, targets, N);
    float finalLoss = initialLoss;
    for (int step = 0; step < 120; ++step) {
        finalLoss = net.trainStep(inputs, targets, N);
    }

    INFO("2D initialLoss=" << initialLoss << " finalLoss=" << finalLoss);
    CHECK(finalLoss < initialLoss * 0.03f);
    CHECK(finalLoss < 0.005f);

    // Check EMA inference accuracy
    std::vector<float> pred(N * 3);
    net.infer(inputs, pred, N, true, CpuPrecisionMode::Fp32);
    const float emaLoss = computeLossAndGrad(pred, targets, {}, N, 3, {LossType::L2, 1e-2f, 1.0f, 1.0f});
    INFO("2D emaLoss=" << emaLoss);
    CHECK(emaLoss < 0.01f);
}

TEST_CASE("Convergence 3D HDR (NRC-like): HashGrid3D + SH + OneBlob + SafeExp + RelativeL2 + EMA") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(6, 2, 4, 1.5f, 10)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.mlp.safeExpMaxLog = 8.0f;
    cfg.loss = LossType::RelativeL2;
    cfg.lossEpsilon = 1e-2f;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 1.5e-2f;
    cfg.optimizer.encodingLearningRate = 2.5e-2f;
    cfg.optimizer.epsilon = 1e-12f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.95f;
    cfg.seed = 2026;

    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();

    // Synthetic 3D HDR radiance field spanning ~3 orders of magnitude [0.05 .. 40.0]
    constexpr uint32_t N = 256;
    std::vector<float> inputs(N * 7);
    std::vector<float> targets(N * 3);
    Rng rng(2002);
    for (uint32_t i = 0; i < N; ++i) {
        const float px = rng.nextUniform(0.05f, 0.95f);
        const float py = rng.nextUniform(0.05f, 0.95f);
        const float pz = rng.nextUniform(0.05f, 0.95f);
        const float dx = rng.nextUniform(-1.0f, 1.0f);
        const float dy = rng.nextUniform(-1.0f, 1.0f);
        const float dz = rng.nextUniform(-1.0f, 1.0f) + 0.25f;
        const float invLen = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
        const float nx = dx * invLen;
        const float ny = dy * invLen;
        const float nz = dz * invLen;
        const float rough = rng.nextUniform(0.05f, 0.95f);

        inputs[i * 7 + 0] = px;
        inputs[i * 7 + 1] = py;
        inputs[i * 7 + 2] = pz;
        inputs[i * 7 + 3] = nx;
        inputs[i * 7 + 4] = ny;
        inputs[i * 7 + 5] = nz;
        inputs[i * 7 + 6] = rough;

        const float spec = std::pow(std::max(0.0f, nz), 4.0f) * (1.0f - rough);
        targets[i * 3 + 0] = 0.08f + 15.0f * px * px + 20.0f * spec;
        targets[i * 3 + 1] = 0.10f + 8.0f * py + 12.0f * spec;
        targets[i * 3 + 2] = 0.05f + 5.0f * (1.0f - pz) + 8.0f * spec;
    }

    const float initialLoss = net.trainStep(inputs, targets, N);
    float finalLoss = initialLoss;
    for (int step = 0; step < 150; ++step) {
        finalLoss = net.trainStep(inputs, targets, N);
    }

    INFO("3D HDR NRC initialLoss=" << initialLoss << " finalLoss=" << finalLoss);
    CHECK(finalLoss < initialLoss * 0.05f);
    CHECK(finalLoss < 0.08f);
}

TEST_CASE("Networks created together start from grids of their own") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 8, 1.6f, 10)},
        {3, EncodingConfig::makeGrid2D(2, 2, 16, 2.0f)}}, true);
    cfg.networkCount = 4;
    cfg.seed = 77;
    auto res = CpuNetwork::create(cfg);
    REQUIRE(res.ok());
    const auto& net = res.value();
    const auto& all = net.encMasterParams();
    const size_t per = static_cast<size_t>(net.encParamsPerNetwork());
    REQUIRE(all.size() == per * 4u);

    // No grid is another one, shifted by a few values or not (equal values by chance: 1 in 10^7).
    constexpr size_t kShift = 8u;
    for (size_t a = 0; a < 4u; ++a) {
        for (size_t b = 0; b < 4u; ++b) {
            if (a == b) continue;
            for (size_t shift = 0; shift <= kShift; ++shift) {
                size_t equal = 0;
                for (size_t i = 0; i + shift < per; ++i) {
                    equal += all[a * per + i] == all[b * per + i + shift] ? 1u : 0u;
                }
                CAPTURE(a);
                CAPTURE(b);
                CAPTURE(shift);
                CHECK(equal < per / 100u);
            }
        }
    }

    // The first network does not depend on how many are created with it.
    cfg.networkCount = 1;
    auto single = CpuNetwork::create(cfg);
    REQUIRE(single.ok());
    CHECK(std::equal(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(per),
                     single.value().encMasterParams().begin()));
}

TEST_CASE("Multi-network isolation: independent networks trained in shared CpuNetwork") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeFrequency(2, 3, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 1;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 2e-2f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.ema.enabled = false;
    cfg.networkCount = 2;
    cfg.seed = 77;

    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();

    constexpr uint32_t N = 64;
    std::vector<float> inputs(N * 2);
    std::vector<float> target0(N);
    std::vector<float> target1(N);
    Rng rng(3003);
    for (uint32_t i = 0; i < N; ++i) {
        const float x = rng.nextUniform(-1.0f, 1.0f);
        const float y = rng.nextUniform(-1.0f, 1.0f);
        inputs[i * 2 + 0] = x;
        inputs[i * 2 + 1] = y;
        target0[i] = 2.0f + 0.5f * x;  // Positive branch
        target1[i] = -2.0f + 0.5f * y; // Negative branch
    }

    for (int step = 0; step < 80; ++step) {
        net.trainStep(inputs, target0, N, 0);
        net.trainStep(inputs, target1, N, 1);
    }

    // Evaluate heterogeneous batch mixing networkId 0 and 1
    std::vector<uint32_t> ids(N);
    for (uint32_t i = 0; i < N; ++i) ids[i] = (i % 2u);
    std::vector<float> mixedOut(N);
    net.inferMultiNetwork(inputs, ids, mixedOut, N, false, CpuPrecisionMode::Fp32);

    float mse = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        const float expected = (ids[i] == 0u) ? target0[i] : target1[i];
        const float d = mixedOut[i] - expected;
        mse += d * d;
    }
    mse /= static_cast<float>(N);
    INFO("Multi-network mixed MSE=" << mse);
    CHECK(mse < 0.05f);
}
