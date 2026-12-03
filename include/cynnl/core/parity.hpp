// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#include <limits>

namespace cynnl {

// ---------------------------------------------------------------------------
// CPU <-> GPU parity tolerances (inference outputs of a network)
// ---------------------------------------------------------------------------
// Metric (mixed absolute / relative), per output value:
//     parityError(a, b) = |a - b| / max(1, |a|, |b|)        (+inf if a or b is NaN)
// and a backend is "at parity" when parityError <= parityTolerance(backend) for every output.
//
// Reference to compare each backend against:
//   CpuRef      CpuNetwork, any CpuPrecisionMode, other thread count / batch split   1e-5
//   GpuFp16     CpuNetwork CpuPrecisionMode::Fp16Emulated                            2e-2
//   GpuCoopMat  CpuNetwork CpuPrecisionMode::Fp16Emulated                            5e-2
//   GpuCoopVec  CpuNetwork CpuPrecisionMode::Fp16Emulated                            5e-2
//   GpuDp4a     CpuNetwork CpuPrecisionMode::Int8Dp4aEmulated                        5e-2
//   Auto        the loosest of the above                                             5e-2
// Values are the bounds the 0.2 Vulkan parity tests already enforce as absolute errors on
// outputs of magnitude <= 1 (tests/vulkan/test_parity_mlp_backends.cpp, test_parity_coop.cpp);
// for |output| <= 1 the mixed metric equals that absolute error. Encodings alone (FP32 on both
// sides) are expected within the CpuRef tolerance. Training parity (losses, weights after
// several steps) drifts more and is not covered by these values.
[[nodiscard]] constexpr float parityTolerance(ExecutionBackend backend) noexcept {
    switch (backend) {
    case ExecutionBackend::CpuRef:     return 1e-5f;
    case ExecutionBackend::GpuFp16:    return 2e-2f;
    case ExecutionBackend::GpuCoopMat: return 5e-2f;
    case ExecutionBackend::GpuCoopVec: return 5e-2f;
    case ExecutionBackend::GpuDp4a:    return 5e-2f;
    case ExecutionBackend::Auto:       return 5e-2f;
    }
    return 5e-2f;
}

[[nodiscard]] constexpr float parityError(float a, float b) noexcept {
    if (a != a || b != b) {
        return std::numeric_limits<float>::infinity();
    }
    const float absA = a < 0.0f ? -a : a;
    const float absB = b < 0.0f ? -b : b;
    const float diff = a > b ? a - b : b - a;
    float denom = 1.0f;
    denom = absA > denom ? absA : denom;
    denom = absB > denom ? absB : denom;
    return diff / denom;
}

[[nodiscard]] constexpr bool withinParity(float a, float b, ExecutionBackend backend) noexcept {
    return parityError(a, b) <= parityTolerance(backend);
}

} // namespace cynnl
