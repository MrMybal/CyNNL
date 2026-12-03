// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"

#include <cstdint>
#include <span>

namespace cynnl {

struct LossParams {
    LossType type = LossType::RelativeL2;
    float epsilon = 1e-2f;
    float huberDelta = 1.0f;
    float lossScale = 1.0f; // Applied to dPred only (unscaled in optimizer)
};

// Computes mean scalar loss over (sampleCount * outputDim) elements.
// If dPred is non-empty, writes d(loss)/d(pred) * lossScale into dPred.
// Normalization: every loss is a mean over all N*D elements, e.g. L2 writes
// dPred = 2 * (pred - target) * (1 / (N*D)) * lossScale with 1/(N*D) computed in double
// and rounded to float once (see gradScaleMeanPerOutput in network.hpp).
// LossType::External is rejected: returns NaN and zeroes dPred.
[[nodiscard]] float computeLossAndGrad(std::span<const float> pred,
                                       std::span<const float> target,
                                       std::span<float> dPred,
                                       uint32_t sampleCount,
                                       uint32_t outputDim,
                                       const LossParams& params) noexcept;

// Evaluates mean loss with an explicit detached denominator reference (for exact
// finite-difference verification of RelativeL2 / RelativeL1 with stopgrad).
[[nodiscard]] float computeLossDetachedRef(std::span<const float> pred,
                                           std::span<const float> target,
                                           std::span<const float> detachedPredRef,
                                           uint32_t sampleCount,
                                           uint32_t outputDim,
                                           const LossParams& params) noexcept;

} // namespace cynnl
