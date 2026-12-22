// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/host_allocator.hpp"

#include "cynnl/core/config.hpp"
#include "cynnl/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynnl {

struct OptimizerState {
    uint64_t step = 0;
    float currentLossScale = 128.0f;
    uint32_t goodStepsSinceOverflow = 0;
    Vector<float> m; // First moment (Adam) or velocity (SGD momentum)
    Vector<float> v; // Second moment (Adam)

    void init(size_t paramCount, const OptimizerConfig& cfg);
};

// Runs one optimizer step: SGD + momentum (weight decay is L2, coupled into the gradient
// before momentum) or Adam (AdamW-style decoupled weight decay: p *= 1 - lr * wd), on FP32
// master weights, with loss unscaling (grads are divided by state.currentLossScale) and
// optional dynamic loss scaling. Weight decay only applies where weightDecayMask != 0
// (all parameters if the mask is empty or of a different size).
// Returns false if gradients contained NaN/Inf or a value beyond kMaxGradient: the step is skipped
// (no parameter, moment or step-count change) and, with dynamicLossScale, the loss scale backs off.
// Large arrays are split over the threads of parallelFor (executor.hpp); each parameter is updated on
// its own, so the bits do not depend on the thread count. Moments below the smallest normal float
// are stored as zero.
// Equivalent to: gradientsUsable ? (applyOptimizerStep + lossScaleOnGoodStep) : lossScaleOnOverflow.
bool stepOptimizer(std::span<float> params,
                   std::span<const float> grads,
                   OptimizerState& state,
                   const OptimizerConfig& cfg,
                   float learningRate,
                   std::span<const uint8_t> weightDecayMask = {});

// Largest gradient of a step, once divided by the loss scale: Adam squares it, and a square that is
// no longer finite would freeze the parameter for good (its second moment stays infinite).
inline constexpr float kMaxGradient = 1e18f;

// Building blocks used when several parameter groups share one loss scale (encoding + MLP):
// check every group first, then update all of them or none.

// True when every value is finite.
[[nodiscard]] bool allFinite(std::span<const float> values) noexcept;

// True when every gradient can be applied: finite, and within kMaxGradient once divided by lossScale.
[[nodiscard]] bool gradientsUsable(std::span<const float> grads, float lossScale) noexcept;

// Applies one update with grads divided by lossScale, then clamped to +/-kMaxGradient. Increments
// state.step. No check (see gradientsUsable), no loss-scale adaptation. No-op (step unchanged) when
// params is empty.
void applyOptimizerStep(std::span<float> params,
                        std::span<const float> grads,
                        OptimizerState& state,
                        const OptimizerConfig& cfg,
                        float learningRate,
                        float lossScale,
                        std::span<const uint8_t> weightDecayMask = {}) noexcept;

// Dynamic loss scaling (no-op when !cfg.dynamicLossScale):
//  overflow : scale = max(1, scale / 2), goodSteps = 0
//  good step: ++goodSteps; at 200: scale = min(65536, scale * 2), goodSteps = 0
void lossScaleOnOverflow(OptimizerState& state, const OptimizerConfig& cfg) noexcept;
void lossScaleOnGoodStep(OptimizerState& state, const OptimizerConfig& cfg) noexcept;

// Updates EMA parameters: W_ema <- beta * W_ema + (1 - beta) * W_master
void updateEma(std::span<float> emaParams,
               std::span<const float> masterParams,
               const EmaConfig& cfg,
               uint64_t step) noexcept;

} // namespace cynnl
