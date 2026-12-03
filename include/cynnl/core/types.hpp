// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cynnl {

// ---------------------------------------------------------------------------
// Error / Result handling (no exceptions required)
// ---------------------------------------------------------------------------
enum class StatusCode : uint32_t {
    Ok = 0,
    InvalidArgument,
    InvalidFormat,
    ChecksumMismatch,
    IoError,
    Unsupported,
    OutOfRange,
    DeviceError // A Vulkan call failed; Status::vkResult carries the raw VkResult (appended in 0.3)
};

struct Status {
    StatusCode code = StatusCode::Ok;
    std::string message;
    int32_t vkResult = 0; // Raw VkResult when code == DeviceError, 0 otherwise

    [[nodiscard]] bool ok() const noexcept { return code == StatusCode::Ok; }
    explicit operator bool() const noexcept { return ok(); }

    [[nodiscard]] static Status success() { return {}; }
    [[nodiscard]] static Status error(StatusCode c, std::string msg) { return {c, std::move(msg)}; }
    [[nodiscard]] static Status deviceError(int32_t vkResultCode, std::string msg) {
        return {StatusCode::DeviceError, std::move(msg), vkResultCode};
    }
};

// Value-or-error. Discarding a Result is a compile-time warning; calling value() on an
// error is a programming bug (asserts in Debug, returns a default-constructed T in Release).
template <typename T>
class [[nodiscard]] Result {
public:
    Result(T value) : status_(Status::success()), hasValue_(true), value_(std::move(value)) {}
    Result(Status err) : status_(std::move(err)), hasValue_(false) {}

    [[nodiscard]] bool ok() const noexcept { return hasValue_ && status_.ok(); }
    explicit operator bool() const noexcept { return ok(); }
    [[nodiscard]] const Status& status() const noexcept { return status_; }

    [[nodiscard]] T& value() & {
        assert(ok() && "Result::value() called on an error Result");
        return value_;
    }
    [[nodiscard]] const T& value() const& {
        assert(ok() && "Result::value() called on an error Result");
        return value_;
    }
    [[nodiscard]] T&& value() && {
        assert(ok() && "Result::value() called on an error Result");
        return std::move(value_);
    }

private:
    Status status_;
    bool hasValue_ = false;
    T value_{};
};

// ---------------------------------------------------------------------------
// Execution backends & precision modes
// ---------------------------------------------------------------------------
enum class ExecutionBackend : uint8_t {
    CpuRef = 0,
    GpuFp16 = 1,
    GpuDp4a = 2,
    GpuCoopMat = 3,
    GpuCoopVec = 4,
    Auto = 255
};

enum class CpuPrecisionMode : uint8_t {
    Fp32 = 0,
    Fp16Emulated = 1,
    Int8Dp4aEmulated = 2
};

// ---------------------------------------------------------------------------
// Alignment helpers
// ---------------------------------------------------------------------------
[[nodiscard]] constexpr uint32_t alignUp(uint32_t value, uint32_t alignment) noexcept {
    return (value + alignment - 1u) / alignment * alignment;
}

[[nodiscard]] constexpr uint64_t alignUp64(uint64_t value, uint64_t alignment) noexcept {
    return (value + alignment - 1ull) / alignment * alignment;
}

[[nodiscard]] constexpr uint32_t alignUp16(uint32_t value) noexcept {
    return alignUp(value, 16u);
}

// ---------------------------------------------------------------------------
// IEEE-754 binary16 (FP16) conversion utilities (exact round-to-nearest-even)
// ---------------------------------------------------------------------------
struct Half {
    uint16_t bits = 0;

    constexpr Half() noexcept = default;
    constexpr explicit Half(uint16_t rawBits) noexcept : bits(rawBits) {}
};

[[nodiscard]] uint16_t floatToHalfBits(float value) noexcept;
[[nodiscard]] float halfBitsToFloat(uint16_t bits) noexcept;
[[nodiscard]] inline Half floatToHalf(float value) noexcept { return Half{floatToHalfBits(value)}; }
[[nodiscard]] inline float halfToFloat(Half h) noexcept { return halfBitsToFloat(h.bits); }
[[nodiscard]] inline float roundToFp16(float value) noexcept { return halfBitsToFloat(floatToHalfBits(value)); }

void floatToHalfBuffer(std::span<const float> src, std::span<uint16_t> dst) noexcept;
void halfToFloatBuffer(std::span<const uint16_t> src, std::span<float> dst) noexcept;

// ---------------------------------------------------------------------------
// CRC32 (IEEE 802.3 polynomial 0xEDB88320)
// ---------------------------------------------------------------------------
[[nodiscard]] uint32_t crc32(std::span<const uint8_t> data, uint32_t seed = 0u) noexcept;

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------
class Rng {
public:
    explicit Rng(uint64_t seed = 42ull) noexcept : state_(seed) {}

    uint64_t nextU64() noexcept {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    uint32_t nextU32() noexcept { return static_cast<uint32_t>(nextU64() >> 32); }

    // Uniform float in [0, 1)
    float nextUniform01() noexcept {
        return static_cast<float>(nextU64() >> 40) * (1.0f / 16777216.0f);
    }

    // Uniform float in [lo, hi]
    float nextUniform(float lo, float hi) noexcept {
        return lo + (hi - lo) * nextUniform01();
    }

private:
    uint64_t state_;
};

// ---------------------------------------------------------------------------
// Lightweight C++20 parallel-for helper (deterministic work partitioning)
// ---------------------------------------------------------------------------
template <typename Fn>
void parallelFor(uint32_t count, Fn&& fn, uint32_t minGrain = 512u) {
    if (count == 0u) {
        return;
    }
    const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
    if (hwThreads <= 1u || count < minGrain * 2u) {
        fn(0u, count, 0u);
        return;
    }

    const uint32_t numWorkers = std::min(hwThreads, (count + minGrain - 1u) / minGrain);
    const uint32_t chunk = (count + numWorkers - 1u) / numWorkers;

    std::vector<std::thread> threads;
    threads.reserve(numWorkers - 1u);

    for (uint32_t t = 1u; t < numWorkers; ++t) {
        const uint32_t begin = t * chunk;
        const uint32_t end = std::min(count, begin + chunk);
        if (begin >= end) {
            break;
        }
        threads.emplace_back([&, begin, end, t]() { fn(begin, end, t); });
    }

    fn(0u, std::min(count, chunk), 0u);
    for (auto& th : threads) {
        th.join();
    }
}

} // namespace cynnl
