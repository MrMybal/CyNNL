// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Four float lanes (private header). Only instructions every x64 / ARM64 processor has: no compiler
// option of its own, no run-time detection, and never a fused multiply-add. Every operation is the
// IEEE one, lane by lane, so every variant gives the same bits as scalar code.

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define CYNNL_LANE4_SSE2 1
#elif (defined(__ARM_NEON) && defined(__aarch64__)) || defined(_M_ARM64)
#include <arm_neon.h>
#define CYNNL_LANE4_NEON 1
#endif

namespace cynnl::detail {

// normalBits(x): every bit set in the lanes that hold a normal number, an infinity or a NaN; 0 in
// those that hold a zero or a subnormal number. x & bits keeps or clears a lane.
// clampAbs(x, limit): x in [-limit, limit]; a NaN stays one.
#if defined(CYNNL_LANE4_SSE2)
struct Lane4 {
    __m128 v = _mm_setzero_ps();
    static Lane4 load(const float* p) noexcept { return {_mm_loadu_ps(p)}; }
    static Lane4 all(float x) noexcept { return {_mm_set1_ps(x)}; }
    void store(float* p) const noexcept { _mm_storeu_ps(p, v); }
    void addProduct(Lane4 a, Lane4 b) noexcept { v = _mm_add_ps(v, _mm_mul_ps(a.v, b.v)); }
};
inline Lane4 operator+(Lane4 a, Lane4 b) noexcept { return {_mm_add_ps(a.v, b.v)}; }
inline Lane4 operator-(Lane4 a, Lane4 b) noexcept { return {_mm_sub_ps(a.v, b.v)}; }
inline Lane4 operator*(Lane4 a, Lane4 b) noexcept { return {_mm_mul_ps(a.v, b.v)}; }
inline Lane4 operator/(Lane4 a, Lane4 b) noexcept { return {_mm_div_ps(a.v, b.v)}; }
inline Lane4 operator&(Lane4 a, Lane4 b) noexcept { return {_mm_and_ps(a.v, b.v)}; }
inline Lane4 operator|(Lane4 a, Lane4 b) noexcept { return {_mm_or_ps(a.v, b.v)}; }
inline Lane4 sqrt(Lane4 a) noexcept { return {_mm_sqrt_ps(a.v)}; }
inline Lane4 clampAbs(Lane4 a, Lane4 limit) noexcept {
    // minps / maxps return their second operand when one of the two is a NaN
    return {_mm_max_ps(_mm_sub_ps(_mm_setzero_ps(), limit.v), _mm_min_ps(limit.v, a.v))};
}
inline Lane4 normalBits(Lane4 a) noexcept {
    const __m128i exponent = _mm_and_si128(_mm_castps_si128(a.v), _mm_set1_epi32(0x7F800000));
    return {_mm_castsi128_ps(_mm_cmpgt_epi32(exponent, _mm_setzero_si128()))};
}
#elif defined(CYNNL_LANE4_NEON)
struct Lane4 {
    float32x4_t v = vdupq_n_f32(0.0f);
    static Lane4 load(const float* p) noexcept { return {vld1q_f32(p)}; }
    static Lane4 all(float x) noexcept { return {vdupq_n_f32(x)}; }
    void store(float* p) const noexcept { vst1q_f32(p, v); }
    void addProduct(Lane4 a, Lane4 b) noexcept { v = vaddq_f32(v, vmulq_f32(a.v, b.v)); }
};
inline Lane4 operator+(Lane4 a, Lane4 b) noexcept { return {vaddq_f32(a.v, b.v)}; }
inline Lane4 operator-(Lane4 a, Lane4 b) noexcept { return {vsubq_f32(a.v, b.v)}; }
inline Lane4 operator*(Lane4 a, Lane4 b) noexcept { return {vmulq_f32(a.v, b.v)}; }
inline Lane4 operator/(Lane4 a, Lane4 b) noexcept { return {vdivq_f32(a.v, b.v)}; }
inline Lane4 operator&(Lane4 a, Lane4 b) noexcept {
    return {vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a.v), vreinterpretq_u32_f32(b.v)))};
}
inline Lane4 operator|(Lane4 a, Lane4 b) noexcept {
    return {vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a.v), vreinterpretq_u32_f32(b.v)))};
}
inline Lane4 sqrt(Lane4 a) noexcept { return {vsqrtq_f32(a.v)}; }
inline Lane4 clampAbs(Lane4 a, Lane4 limit) noexcept { return {vmaxq_f32(vnegq_f32(limit.v), vminq_f32(limit.v, a.v))}; }
inline Lane4 normalBits(Lane4 a) noexcept {
    const uint32x4_t exponent = vandq_u32(vreinterpretq_u32_f32(a.v), vdupq_n_u32(0x7F800000u));
    return {vreinterpretq_f32_u32(vcgtq_u32(exponent, vdupq_n_u32(0u)))};
}
#else
struct Lane4 {
    float v[4] = {};
    static Lane4 load(const float* p) noexcept { return {{p[0], p[1], p[2], p[3]}}; }
    static Lane4 all(float x) noexcept { return {{x, x, x, x}}; }
    void store(float* p) const noexcept { std::memcpy(p, v, sizeof(v)); }
    void addProduct(Lane4 a, Lane4 b) noexcept {
        for (int k = 0; k < 4; ++k) {
            v[k] += a.v[k] * b.v[k];
        }
    }
};
template <typename Fn>
Lane4 eachLane(Lane4 a, Lane4 b, Fn fn) noexcept {
    return {{fn(a.v[0], b.v[0]), fn(a.v[1], b.v[1]), fn(a.v[2], b.v[2]), fn(a.v[3], b.v[3])}};
}
template <typename Fn>
Lane4 eachLaneBits(Lane4 a, Lane4 b, Fn fn) noexcept {
    return eachLane(a, b, [&](float x, float y) {
        return std::bit_cast<float>(fn(std::bit_cast<uint32_t>(x), std::bit_cast<uint32_t>(y)));
    });
}
inline Lane4 operator+(Lane4 a, Lane4 b) noexcept { return eachLane(a, b, [](float x, float y) { return x + y; }); }
inline Lane4 operator-(Lane4 a, Lane4 b) noexcept { return eachLane(a, b, [](float x, float y) { return x - y; }); }
inline Lane4 operator*(Lane4 a, Lane4 b) noexcept { return eachLane(a, b, [](float x, float y) { return x * y; }); }
inline Lane4 operator/(Lane4 a, Lane4 b) noexcept { return eachLane(a, b, [](float x, float y) { return x / y; }); }
inline Lane4 operator&(Lane4 a, Lane4 b) noexcept {
    return eachLaneBits(a, b, [](uint32_t x, uint32_t y) { return x & y; });
}
inline Lane4 operator|(Lane4 a, Lane4 b) noexcept {
    return eachLaneBits(a, b, [](uint32_t x, uint32_t y) { return x | y; });
}
inline Lane4 sqrt(Lane4 a) noexcept { return eachLane(a, a, [](float x, float) { return std::sqrt(x); }); }
inline Lane4 clampAbs(Lane4 a, Lane4 limit) noexcept {
    return eachLane(a, limit, [](float x, float l) { return x > l ? l : (x < -l ? -l : x); });
}
inline Lane4 normalBits(Lane4 a) noexcept {
    return eachLaneBits(a, a, [](uint32_t x, uint32_t) { return (x & 0x7F800000u) != 0u ? ~0u : 0u; });
}
#endif

} // namespace cynnl::detail
