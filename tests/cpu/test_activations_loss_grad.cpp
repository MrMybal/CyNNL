// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/grad_check.hpp"
#include "cynnl/core/loss.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/types.hpp"

#include <cmath>
#include <limits>
#include <vector>

using namespace cynnl;

TEST_CASE("Activation finite-difference gradients (all 8 activations)") {
    // Points safely away from piecewise kinks (0, -3, 3, -10, maxLog)
    const std::vector<float> pts = {-4.2f, -1.7f, -0.45f, 0.35f, 1.4f, 4.1f};
    const std::vector<Activation> allActs = {
        Activation::None,
        Activation::ReLU,
        Activation::LeakyReLU,
        Activation::HardSwish,
        Activation::SiLU,
        Activation::Sigmoid,
        Activation::Softplus,
        Activation::SafeExp
    };

    GradCheckOptions opt;
    opt.eps = 5e-4f;
    opt.absTol = 2e-3;
    opt.relTol = 1e-2;

    for (Activation act : allActs) {
        auto rep = checkActivationGradient(act, pts, 0.05f, 1.2f, 6.0f, opt);
        INFO("Activation=" << static_cast<int>(act) << " " << rep.detail);
        CHECK(rep.passed);
    }

    // Verify SafeExp clamps smoothly without overflow/NaN
    const float bigVal = activateForward(Activation::SafeExp, 500.0f, 0.01f, 1.0f, 8.0f);
    CHECK(std::isfinite(bigVal));
    CHECK(bigVal == doctest::Approx(std::exp(8.0f)).epsilon(1e-5));
    CHECK(activateBackward(Activation::SafeExp, 500.0f, 1.0f, 0.01f, 1.0f, 8.0f) == 0.0f);
}

TEST_CASE("Loss finite-difference gradients (all 5 losses incl. RelativeL2 stopgrad)") {
    const std::vector<float> pred = {0.15f, 1.85f, 12.4f, -0.72f, 3.2f, 0.44f};
    const std::vector<float> target = {0.42f, 1.12f, 10.1f,  0.31f, 2.5f, 1.35f};

    const std::vector<LossType> allLosses = {
        LossType::L2,
        LossType::RelativeL2,
        LossType::L1,
        LossType::RelativeL1,
        LossType::Huber
    };

    GradCheckOptions opt;
    opt.eps = 5e-4f;
    opt.absTol = 2e-3;
    opt.relTol = 1e-2;

    for (LossType lt : allLosses) {
        LossParams lp;
        lp.type = lt;
        lp.epsilon = 1e-2f;
        lp.huberDelta = 0.5f;

        auto rep = checkLossGradient(lp, pred, target, 2, 3, opt);
        INFO("LossType=" << static_cast<int>(lt) << " " << rep.detail);
        CHECK(rep.passed);
    }
}

TEST_CASE("IEEE-754 FP16 conversion accuracy") {
    const std::vector<float> values = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, 65504.0f, -65504.0f, 1e-5f, 1e-4f
    };
    for (float v : values) {
        const float rt = roundToFp16(v);
        if (std::fabs(v) >= 6.1e-5f) {
            CHECK(rt == doctest::Approx(v).epsilon(1e-3));
        } else {
            CHECK(std::fabs(rt - v) <= 1e-5f);
        }
    }
    CHECK(std::isinf(halfBitsToFloat(floatToHalfBits(1e10f))));
    CHECK(std::isnan(halfBitsToFloat(floatToHalfBits(std::numeric_limits<float>::quiet_NaN()))));
}
