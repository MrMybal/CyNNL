// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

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
    std::vector<float> m; // First moment (Adam) or velocity (SGD momentum)
    std::vector<float> v; // Second moment (Adam)

    void init(size_t paramCount, const OptimizerConfig& cfg);
};

// Runs one optimizer step (SGD+momentum or Adam with FP32 master weights,
// loss unscaling, optional dynamic loss scaling backoff, and decoupled weight decay).
// Returns false if gradients contained NaN/Inf and the step was skipped.
bool stepOptimizer(std::span<float> params,
                   std::span<const float> grads,
                   OptimizerState& state,
                   const OptimizerConfig& cfg,
                   float learningRate,
                   std::span<const uint8_t> weightDecayMask = {});

// Updates EMA parameters: W_ema <- beta * W_ema + (1 - beta) * W_master
void updateEma(std::span<float> emaParams,
               std::span<const float> masterParams,
               const EmaConfig& cfg,
               uint64_t step) noexcept;

} // namespace cynnl
