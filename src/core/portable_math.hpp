// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Private to src/core: elementary functions with the same bits on every platform.
//
// std::exp, std::sin, std::pow... are not correctly rounded and differ in the last bit between the
// C runtimes of Windows, Linux and Android. These use only +, -, *, / and floor in double precision,
// which IEEE 754 defines exactly, and round to float once at the end: within 0.51 ulp of the exact
// value, the same bits everywhere provided the compiler does not contract a * b + c into an FMA
// (-ffp-contract=off, set by CyNNL's CMake and by Cyngine; MSVC never does it by default).

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace cynnl::detail {

// 2^(i / 32)
inline constexpr double kExp2Table[32] = {
    0x1.0p+0, 0x1.059b0d3158574p+0, 0x1.0b5586cf9890fp+0, 0x1.11301d0125b51p+0,
    0x1.172b83c7d517bp+0, 0x1.1d4873168b9aap+0, 0x1.2387a6e756238p+0, 0x1.29e9df51fdee1p+0,
    0x1.306fe0a31b715p+0, 0x1.371a7373aa9cbp+0, 0x1.3dea64c123422p+0, 0x1.44e086061892dp+0,
    0x1.4bfdad5362a27p+0, 0x1.5342b569d4f82p+0, 0x1.5ab07dd485429p+0, 0x1.6247eb03a5585p+0,
    0x1.6a09e667f3bcdp+0, 0x1.71f75e8ec5f74p+0, 0x1.7a11473eb0187p+0, 0x1.82589994cce13p+0,
    0x1.8ace5422aa0dbp+0, 0x1.93737b0cdc5e5p+0, 0x1.9c49182a3f090p+0, 0x1.a5503b23e255dp+0,
    0x1.ae89f995ad3adp+0, 0x1.b7f76f2fb5e47p+0, 0x1.c199bdd85529cp+0, 0x1.cb720dcef9069p+0,
    0x1.d5818dcfba487p+0, 0x1.dfc97337b9b5fp+0, 0x1.ea4afa2a490dap+0, 0x1.f50765b6e4540p+0,
};

// e^x for x in [-700, 700], relative error below 1e-11.
[[nodiscard]] inline double portableExpDouble(double x) noexcept {
    // x = (k + r) * ln(2) / 32 with k an integer and |r| <= 1/2
    const double z = x * 0x1.71547652b82fep+5; // 32 / ln(2)
    const double kd = std::floor(z + 0.5);
    const double r = z - kd;
    const int64_t k = static_cast<int64_t>(kd);
    // 2^(r / 32): Taylor series, next term below 2e-12
    const double p = 1.0 + r * (0x1.62e42fefa39efp-6 + r * (0x1.ebfbdff82c58fp-13 +
                           r * (0x1.c6b08d704a0c0p-20 + r * 0x1.3b2ab6fba4e77p-27)));
    const double scale = std::bit_cast<double>(static_cast<uint64_t>((k >> 5) + 1023) << 52);
    return kExp2Table[k & 31] * scale * p;
}

// e^x in float: +Inf above the float range, 0 below it, NaN for NaN.
[[nodiscard]] inline float portableExp(float x) noexcept {
    if (!(x >= -104.0f && x <= 0x1.62e42ep+6f)) { // e^88.72283 is the last finite value
        return x < 0.0f ? 0.0f : (x > 0.0f ? HUGE_VALF : x);
    }
    return static_cast<float>(portableExpDouble(static_cast<double>(x)));
}

// ln(1 + e^x) in float, for |x| <= 700.
[[nodiscard]] inline float portableLog1pExp(float x) noexcept {
    if (std::isnan(x)) {
        return x;
    }
    // ln(1 + e^x) = max(x, 0) + ln(1 + u) with u = e^-|x| in (0, 1]
    const double xd = static_cast<double>(x);
    const double u = portableExpDouble(xd > 0.0 ? -xd : xd);
    // ln(1 + u) = 2 atanh(s) with s = u / (2 + u) <= 1/3: next term below 2e-11
    const double s = u / (2.0 + u);
    const double q = s * s;
    double sum = 1.0 / 19.0;
    for (int n = 17; n >= 1; n -= 2) {
        sum = sum * q + 1.0 / static_cast<double>(n);
    }
    return static_cast<float>((xd > 0.0 ? xd : 0.0) + 2.0 * s * sum);
}

// sin(x) and cos(x) in float, for |x| <= 1000 (the encodings pass [0, 2 pi]).
inline void portableSinCos(float x, float& sinOut, float& cosOut) noexcept {
    const double xd = static_cast<double>(x);
    const double n = std::floor(xd * 0x1.45f306dc9c883p-1 + 0.5); // 2 / pi
    // pi / 2 in two parts: n * high is exact
    const double y = (xd - n * 0x1.921fb54400000p+0) - n * 0x1.0b4611a626331p-34;
    const double q = y * y;
    // Taylor series on |y| <= pi / 4: next terms below 3e-14
    const double s = y * (1.0 + q * (-1.0 / 6.0 + q * (1.0 / 120.0 + q * (-1.0 / 5040.0 +
                     q * (1.0 / 362880.0 + q * (-1.0 / 39916800.0 + q * (1.0 / 6227020800.0)))))));
    const double c = 1.0 + q * (-1.0 / 2.0 + q * (1.0 / 24.0 + q * (-1.0 / 720.0 + q * (1.0 / 40320.0 +
                     q * (-1.0 / 3628800.0 + q * (1.0 / 479001600.0 + q * (-1.0 / 87178291200.0)))))));
    switch (static_cast<int64_t>(n) & 3) {
    case 0: sinOut = static_cast<float>(s); cosOut = static_cast<float>(c); break;
    case 1: sinOut = static_cast<float>(c); cosOut = static_cast<float>(-s); break;
    case 2: sinOut = static_cast<float>(-s); cosOut = static_cast<float>(-c); break;
    default: sinOut = static_cast<float>(-c); cosOut = static_cast<float>(s); break;
    }
}

// base^exponent by squaring. For the levels of a grid it gives the resolutions std::pow gave
// (checked over 4.4 million base / scale / level combinations with three C runtimes).
[[nodiscard]] inline double portablePow(double base, uint64_t exponent) noexcept {
    double result = 1.0;
    for (; exponent != 0u; exponent >>= 1u) {
        if ((exponent & 1u) != 0u) {
            result *= base;
        }
        base *= base;
    }
    return result;
}

} // namespace cynnl::detail
