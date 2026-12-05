// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/types.hpp"

#include <array>
#include <bit>
#include <cmath>

namespace cynnl {

uint16_t floatToHalfBits(float value) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t exp = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x007FFFFFu;

    // NaN / Inf
    if (exp == 0xFFu) {
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    int32_t newExp = static_cast<int32_t>(exp) - 127 + 15;

    // Overflow -> Inf
    if (newExp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Subnormal or underflow
    if (newExp <= 0) {
        if (newExp < -10) {
            return static_cast<uint16_t>(sign);
        }
        uint32_t fullMant = mant | 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - newExp);
        uint32_t halfMant = fullMant >> shift;
        uint32_t remainder = fullMant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (halfMant & 1u) != 0u)) {
            ++halfMant;
        }
        return static_cast<uint16_t>(sign | halfMant);
    }

    // Normal number with round-to-nearest-even
    uint32_t halfMant = mant >> 13;
    uint32_t remainder = mant & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (halfMant & 1u) != 0u)) {
        ++halfMant;
        if (halfMant == 0x400u) {
            halfMant = 0u;
            ++newExp;
            if (newExp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }

    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(newExp) << 10) | halfMant);
}

float halfBitsToFloat(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;

    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            // Subnormal -> normalize
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

void floatToHalfBuffer(std::span<const float> src, std::span<uint16_t> dst) noexcept {
    const size_t n = std::min(src.size(), dst.size());
    for (size_t i = 0; i < n; ++i) {
        dst[i] = floatToHalfBits(src[i]);
    }
}

void halfToFloatBuffer(std::span<const uint16_t> src, std::span<float> dst) noexcept {
    const size_t n = std::min(src.size(), dst.size());
    for (size_t i = 0; i < n; ++i) {
        dst[i] = halfBitsToFloat(src[i]);
    }
}

namespace {
// Computed at compile time: no allocation, nothing initialised at run time.
constexpr std::array<uint32_t, 256> kCrc32Table = []() {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        tbl[i] = c;
    }
    return tbl;
}();
} // namespace

uint32_t crc32(std::span<const uint8_t> data, uint32_t seed) noexcept {
    const auto& kTable = kCrc32Table;

    uint32_t crc = ~seed;
    for (uint8_t byte : data) {
        crc = kTable[(crc ^ byte) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

} // namespace cynnl
