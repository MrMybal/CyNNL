// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace cynnl {

// ---------------------------------------------------------------------------
// Batch helpers for the training entry points
// ---------------------------------------------------------------------------

// gradScale giving the mean over samples: 1 / N.
[[nodiscard]] constexpr float gradScaleMean(uint32_t sampleCount) noexcept {
    return sampleCount == 0u ? 0.0f : static_cast<float>(1.0 / static_cast<double>(sampleCount));
}

// gradScale giving the mean over samples and outputs: 1 / (N * D), computed in double then
// rounded to float, exactly like the built-in losses (loss.cpp).
[[nodiscard]] constexpr float gradScaleMeanPerOutput(uint32_t sampleCount, uint32_t outputDim) noexcept {
    return (sampleCount == 0u || outputDim == 0u)
        ? 0.0f
        : static_cast<float>(1.0 / (static_cast<double>(sampleCount) * static_cast<double>(outputDim)));
}

// PCG-RXS-M-XS 32-bit hash (Jarzynski & Olano, "Hash Functions for GPU Rendering", 2020).
// Only 32-bit unsigned integer ops with wrap-around: ports bit-exactly to Slang/HLSL/GLSL.
[[nodiscard]] constexpr uint32_t pcgHash(uint32_t v) noexcept {
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Index of batch sample i in a pool of poolCount samples (trainStepGather, recordTrainStepGather):
//   s = pcgHash(uint32(seed) ^ pcgHash(uint32(seed >> 32)))
//   h = pcgHash(i ^ s)
//   return h % poolCount            (0 when poolCount == 0)
// Samples are drawn with replacement; the modulo bias (< poolCount / 2^32) is accepted.
[[nodiscard]] constexpr uint32_t gatherIndex(uint64_t seed, uint32_t i, uint32_t poolCount) noexcept {
    if (poolCount == 0u) {
        return 0u;
    }
    const uint32_t s = pcgHash(static_cast<uint32_t>(seed) ^ pcgHash(static_cast<uint32_t>(seed >> 32u)));
    return pcgHash(i ^ s) % poolCount;
}

} // namespace cynnl
