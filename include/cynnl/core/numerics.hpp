// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Scalar numeric rules shared bit-for-bit by the CPU reference and the Slang shaders.
// Every function here is specified exactly so it can be mirrored on the GPU.

#pragma once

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

} // namespace cynnl
