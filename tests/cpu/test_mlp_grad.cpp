// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/grad_check.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/network.hpp"

#include <vector>

using namespace cynnl;

TEST_CASE("CpuMlp finite-difference gradients across widths, depths, bias, and multi-network") {
    const uint32_t widths[] = {16u, 32u, 64u};
    const uint32_t depths[] = {1u, 3u};

    for (uint32_t w : widths) {
        for (uint32_t d : depths) {
            for (bool useBias : {false, true}) {
                MlpConfig cfg;
                cfg.hiddenWidth = w;
                cfg.hiddenLayers = d;
                cfg.outputDim = 3;
                cfg.hiddenActivation = Activation::SiLU; // Smooth everywhere for tight FD tolerance
                cfg.outputActivation = Activation::Softplus;
                cfg.useBias = useBias;

                auto mlpRes = CpuMlp::create(16, cfg, 2);
                REQUIRE(mlpRes.ok());
                const auto& mlp = mlpRes.value();

                std::vector<float> params(static_cast<size_t>(mlp.totalParamCount()));
                mlp.initParams(params, 900 + w * 7 + d * 3 + (useBias ? 1 : 0));

                Rng rng(1234 + w);
                std::vector<float> inputs(4u * 16u);
                for (auto& x : inputs) x = rng.nextUniform(-1.0f, 1.0f);

                GradCheckOptions opt;
                opt.eps = 1e-3f;
                opt.absTol = 3e-3;
                opt.relTol = 2e-2;
                opt.maxIndicesToCheck = 128;

                // Test networkId = 1 to also verify multi-network slicing
                auto repW = checkMlpWeightGradient(mlp, inputs, params, 4, 1, opt);
                INFO("w=" << w << " d=" << d << " bias=" << useBias << " W: " << repW.detail);
                CHECK(repW.passed);

                auto repIn = checkMlpInputGradient(mlp, inputs, params, 4, 1, opt);
                INFO("w=" << w << " d=" << d << " bias=" << useBias << " X: " << repIn.detail);
                CHECK(repIn.passed);
            }
        }
    }
}

TEST_CASE("End-to-end CpuNetwork finite-difference gradients (Composite NRC + MLP + RelativeL2)") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::SiLU;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.mlp.safeExpMaxLog = 6.0f;
    cfg.loss = LossType::RelativeL2;
    cfg.lossEpsilon = 1e-2f;
    cfg.networkCount = 2;
    cfg.seed = 2026;

    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& net = netRes.value();

    // Give hash grid non-trivial initial magnitudes so gradients are clear
    Rng rng(808);
    for (auto& p : net.encMasterParams()) p = rng.nextUniform(-0.3f, 0.3f);

    std::vector<float> inputs = {
        0.137f, 0.291f, 0.613f,   0.4f, -0.7f, 0.5f,   0.25f,
        0.742f, 0.183f, 0.419f,  -0.6f,  0.3f, 0.7f,   0.63f,
        0.517f, 0.821f, 0.279f,   0.2f,  0.8f,-0.4f,   0.48f,
        0.221f, 0.431f, 0.719f,  -0.3f, -0.5f, 0.8f,   0.77f
    };
    std::vector<float> targets = {
        0.5f, 2.3f, 1.1f,
        4.2f, 0.8f, 3.6f,
        1.7f, 5.1f, 0.3f,
        0.9f, 1.4f, 2.8f
    };

    GradCheckOptions opt;
    opt.eps = 1e-3f;
    opt.absTol = 3e-3;
    opt.relTol = 2e-2;
    opt.maxIndicesToCheck = 128;

    auto repMlp = checkNetworkEndToEndGradient(net, inputs, targets, 4, false, 1, opt);
    INFO("E2E MLP weights: " << repMlp.detail);
    CHECK(repMlp.passed);

    auto repEnc = checkNetworkEndToEndGradient(net, inputs, targets, 4, true, 1, opt);
    INFO("E2E HashGrid params: " << repEnc.detail);
    CHECK(repEnc.passed);
}
