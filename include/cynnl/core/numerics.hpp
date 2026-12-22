// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Scalar numeric rules shared bit-for-bit by the CPU reference and the Slang shaders.
// Every function here is specified exactly so it can be mirrored on the GPU.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cynnl {

// ---------------------------------------------------------------------------
// Non-finite encoding inputs
//
// Every encoding (Identity included) replaces each input component with
//     x = isfinite(x) ? x : 0.0f
// BEFORE any index computation or arithmetic: NaN, +Inf and -Inf all become 0, so the
// encoded value of such a component equals the encoding of 0. In backward passes the input
// gradient of a non-finite component is 0; parameter gradients use the sanitized value.
// ---------------------------------------------------------------------------
[[nodiscard]] inline float sanitizeInput(float x) noexcept {
    return std::isfinite(x) ? x : 0.0f;
}

// ---------------------------------------------------------------------------
// Symmetric INT8 quantization of one value (weights and activations, CPU DP4a emulation,
// QAT fake-quant):
//     NaN               -> 0
//     otherwise         -> clamp(round_half_away_from_zero(v), -127, 127)
// round_half_away_from_zero is std::round (e.g. 2.5 -> 3, -2.5 -> -3, 0.49999997 -> 0).
// Exact GPU equivalent: t = trunc(v); if (abs(v - t) >= 0.5) t += sign(v); then clamp.
// (v - trunc(v) is exact in binary floating point; do NOT use floor(abs(v) + 0.5), which
// rounds 0.49999997 up because abs(v) + 0.5 is itself rounded.)
// ---------------------------------------------------------------------------
[[nodiscard]] inline int8_t quantizeToInt8(float v) noexcept {
    if (std::isnan(v)) {
        return 0;
    }
    const float r = std::round(v);
    const float c = r < -127.0f ? -127.0f : (r > 127.0f ? 127.0f : r);
    return static_cast<int8_t>(c);
}

// ---------------------------------------------------------------------------
// Frequency encoding with exact argument reduction (0.3)
//
// For input x (already sanitized) and octave k in [0, numFrequencies):
//     mathematical phase   = pi * 2^k * x  = 2*pi * t,  with t = x * 2^(k-1)
//     t     = x * 2^(k-1)                   (exact: multiplication by a power of two; 2^-1 = 0.5)
//     r     = |t| < 2^24 ? t - floor(t) : 0 (exact; r in [0, 1); |t| >= 2^24 is an integer)
//     sin_k = sin(2*pi * r),  cos_k = cos(2*pi * r)   with 2*pi * r evaluated in float as
//             kFrequencyTwoPi * r and sin/cos in float (CPU: the same bits on every platform).
// Derivative: d sin_k / dx = pi * 2^k * cos_k,  d cos_k / dx = -pi * 2^k * sin_k.
// Output layout per sample: [x_0..x_{D-1} if includeIdentity], then for each dimension d,
// for each k: (sin_k, cos_k).
// ---------------------------------------------------------------------------
inline constexpr float kFrequencyTwoPi = 6.28318530717958647692f;
inline constexpr float kFrequencyPi = 3.14159265358979323846f;

// r = |t| < 2^24 ? t - floor(t) : 0 (exact). Also maps +/-Inf and NaN to 0.
[[nodiscard]] inline float frequencyReduceTurns(float t) noexcept {
    return (std::fabs(t) < 16777216.0f) ? (t - std::floor(t)) : 0.0f;
}

// Returns r = frac(x * 2^(k-1)) in [0, 1) per the rule above (k <= 16 per validation).
[[nodiscard]] inline float frequencyPhaseTurns(float x, uint32_t k) noexcept {
    return frequencyReduceTurns(std::ldexp(x, static_cast<int>(k) - 1));
}

// ---------------------------------------------------------------------------
// Encodings that multiply their input: the input is bounded so that no product overflows
// ---------------------------------------------------------------------------
// Triangle wave: x * 2^k. From 2^24 on every float is an integer, whose phase is 0 in every octave:
// the bound changes no finite result.
inline constexpr float kTriangleWaveMaxInput = 16777216.0f; // 2^24

// Spherical harmonics without normalization: cubes of the input. Meant for unit vectors.
inline constexpr float kSphericalHarmonicsMaxInput = 1099511627776.0f; // 2^40

[[nodiscard]] inline float triangleWaveInput(float x) noexcept {
    return std::clamp(sanitizeInput(x), -kTriangleWaveMaxInput, kTriangleWaveMaxInput);
}

[[nodiscard]] inline float sphericalHarmonicsInput(float x) noexcept {
    return std::clamp(sanitizeInput(x), -kSphericalHarmonicsMaxInput, kSphericalHarmonicsMaxInput);
}

// ---------------------------------------------------------------------------
// Grid2D: position in [0, 1] and vertex after vertex i of N cells (EncodingConfig::periodic)
// ---------------------------------------------------------------------------
// x - floor(x) can round to 1 for a tiny negative x: it is then the last vertex, which is the first.
[[nodiscard]] inline float gridCoordinate(float x, bool periodic) noexcept {
    x = sanitizeInput(x);
    return periodic ? x - std::floor(x) : std::clamp(x, 0.0f, 1.0f);
}

[[nodiscard]] constexpr uint32_t gridNextVertex(uint32_t i, uint32_t N, bool periodic) noexcept {
    return periodic && i + 1u == N ? 0u : i + 1u;
}

} // namespace cynnl
