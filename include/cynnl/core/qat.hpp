// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace cynnl {

// ---------------------------------------------------------------------------
// Quantization-aware training (QAT): the reference INT8 scheme of CyNNL
// ---------------------------------------------------------------------------
// Symmetric INT8 with a dynamic scale per vector:
//   maxAbs   = max_i |x_i|                      (std::max fold starting at 0; NaN entries ignored)
//   scale    = maxAbs > 1e-8 ? maxAbs / 127 : 1  (float division)
//   invScale = 1 / scale
//   q_i      = quantizeToInt8(x_i * invScale)   (NaN -> 0, round half away from zero, clamp +-127)
//   fq(x)_i  = float(q_i) * scale
// Applied to
//   * weights: each output row of a layer weight matrix [outDim][inDim] (per-output-channel
//     scale), see fakeQuantizeWeightsRow;
//   * activations: the input vector of every layer, per sample (dynamic per-vector scale),
//     see fakeQuantizeActivations (QatConfig::quantizeHiddenActivations; layer 0 included).
// Biases stay FP32. Backward uses the straight-through estimator (STE): d fq(x) / dx = 1, i.e.
// gradients flow through fq unchanged, while the forward pass and the input gradients
// (dIn = W_fq^T * dPre) use the fake-quantized values.
// This is exactly the arithmetic of CpuPrecisionMode::Int8Dp4aEmulated inference
// (CpuMlp::quantizeInt8 + per-layer activation quantization) and of the Slang
// cynnlMlpEvalDp4a, up to the int32 dot product being computed in float here.

[[nodiscard]] inline float int8SymmetricScale(float maxAbs) noexcept {
    return (maxAbs > 1e-8f) ? (maxAbs / 127.0f) : 1.0f;
}

// out[i] = fq(src)[i] for min(src.size(), out.size()) entries; returns the scale used.
// src and out may alias.
inline float fakeQuantizeVector(std::span<const float> src, std::span<float> out) noexcept {
    const size_t n = std::min(src.size(), out.size());
    float maxAbs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        maxAbs = std::max(maxAbs, std::fabs(src[i]));
    }
    const float scale = int8SymmetricScale(maxAbs);
    const float invScale = 1.0f / scale;
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(quantizeToInt8(src[i] * invScale)) * scale;
    }
    return scale;
}

// One output channel (row) of a weight matrix.
inline float fakeQuantizeWeightsRow(std::span<const float> row, std::span<float> out) noexcept {
    return fakeQuantizeVector(row, out);
}

// The input activation vector of a layer (one sample).
inline float fakeQuantizeActivations(std::span<const float> activations, std::span<float> out) noexcept {
    return fakeQuantizeVector(activations, out);
}

} // namespace cynnl
