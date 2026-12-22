// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/optimizer.hpp"

#include "portable_math.hpp"

#include <algorithm>
#include <cmath>

namespace cynnl {

void OptimizerState::init(size_t paramCount, const OptimizerConfig& cfg) {
    step = 0;
    currentLossScale = cfg.lossScale;
    goodStepsSinceOverflow = 0;
    m.assign(paramCount, 0.0f);
    if (cfg.type == OptimizerType::Adam) {
        v.assign(paramCount, 0.0f);
    } else {
        v.clear();
    }
}

bool allFinite(std::span<const float> values) noexcept {
    for (const float v : values) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

void lossScaleOnOverflow(OptimizerState& state, const OptimizerConfig& cfg) noexcept {
    if (cfg.dynamicLossScale) {
        state.currentLossScale = std::max(1.0f, state.currentLossScale * 0.5f);
        state.goodStepsSinceOverflow = 0;
    }
}

void lossScaleOnGoodStep(OptimizerState& state, const OptimizerConfig& cfg) noexcept {
    if (cfg.dynamicLossScale) {
        ++state.goodStepsSinceOverflow;
        if (state.goodStepsSinceOverflow >= 200u) {
            state.currentLossScale = std::min(65536.0f, state.currentLossScale * 2.0f);
            state.goodStepsSinceOverflow = 0;
        }
    }
}

void applyOptimizerStep(std::span<float> params,
                        std::span<const float> grads,
                        OptimizerState& state,
                        const OptimizerConfig& cfg,
                        float learningRate,
                        float lossScale,
                        std::span<const uint8_t> weightDecayMask) noexcept {
    const size_t n = params.size();
    if (n == 0u) {
        return;
    }

    const float invLossScale = 1.0f / std::max(lossScale, 1e-12f);

    ++state.step;
    const bool hasMask = (weightDecayMask.size() == n);
    const float wd = cfg.weightDecay;

    if (cfg.type == OptimizerType::SGD) {
        const float mu = cfg.momentum;
        for (size_t i = 0; i < n; ++i) {
            float g = grads[i] * invLossScale;
            if (wd > 0.0f && (!hasMask || weightDecayMask[i] != 0u)) {
                g += wd * params[i];
            }
            const float vel = mu * state.m[i] + g;
            state.m[i] = vel;
            params[i] -= learningRate * vel;
        }
    } else {
        // Adam (with decoupled weight decay on weights matching weightDecayMask)
        const float b1 = cfg.beta1;
        const float b2 = cfg.beta2;
        const float eps = cfg.epsilon;

        const float biasCorr1 = static_cast<float>(1.0 - detail::portablePow(static_cast<double>(b1), state.step));
        const float biasCorr2 = static_cast<float>(1.0 - detail::portablePow(static_cast<double>(b2), state.step));
        const float invBc1 = 1.0f / std::max(biasCorr1, 1e-12f);
        const float invBc2 = 1.0f / std::max(biasCorr2, 1e-12f);

        for (size_t i = 0; i < n; ++i) {
            const float g = grads[i] * invLossScale;
            const float mNew = b1 * state.m[i] + (1.0f - b1) * g;
            const float vNew = b2 * state.v[i] + (1.0f - b2) * (g * g);
            state.m[i] = mNew;
            state.v[i] = vNew;

            const float mHat = mNew * invBc1;
            const float vHat = vNew * invBc2;

            float p = params[i];
            if (wd > 0.0f && (!hasMask || weightDecayMask[i] != 0u)) {
                p *= (1.0f - learningRate * wd);
            }
            p -= learningRate * (mHat / (std::sqrt(vHat) + eps));
            params[i] = p;
        }
    }
}

bool stepOptimizer(std::span<float> params,
                   std::span<const float> grads,
                   OptimizerState& state,
                   const OptimizerConfig& cfg,
                   float learningRate,
                   std::span<const uint8_t> weightDecayMask) {
    if (params.empty()) {
        return true;
    }
    if (!allFinite(grads.first(params.size()))) {
        lossScaleOnOverflow(state, cfg);
        return false;
    }
    applyOptimizerStep(params, grads, state, cfg, learningRate, state.currentLossScale, weightDecayMask);
    lossScaleOnGoodStep(state, cfg);
    return true;
}

void updateEma(std::span<float> emaParams,
               std::span<const float> masterParams,
               const EmaConfig& cfg,
               uint64_t step) noexcept {
    if (!cfg.enabled || emaParams.empty()) {
        return;
    }

    float beta = cfg.decay;
    if (cfg.biasCorrectedWarmup) {
        const float warmup = static_cast<float>(1.0 + static_cast<double>(step)) /
                             static_cast<float>(10.0 + static_cast<double>(step));
        beta = std::min(beta, warmup);
    }
    const float oneMinusBeta = 1.0f - beta;

    const size_t n = std::min(emaParams.size(), masterParams.size());
    for (size_t i = 0; i < n; ++i) {
        emaParams[i] = beta * emaParams[i] + oneMinusBeta * masterParams[i];
    }
}

} // namespace cynnl
