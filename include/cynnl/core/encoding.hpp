// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynnl/core/numerics.hpp"
#include "cynnl/core/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cynnl {

struct GridLevelInfo {
    uint32_t resolution = 0;
    uint32_t entryCount = 0;
    uint32_t paramOffset = 0; // Offset in float elements
    bool isDense = true;
};

// Numeric contract shared with the Slang encodings:
//  * Non-finite inputs: every encoding first applies x = sanitizeInput(x), i.e.
//    isfinite(x) ? x : 0.0f, to each input component (see numerics.hpp). The input gradient
//    of a non-finite component is 0.
//  * Frequency: exact argument reduction, sin/cos(2*pi * frac(x * 2^(k-1))) for octave k
//    (exact formula in numerics.hpp, frequencyPhaseTurns).
//  * Grid encodings clamp the sanitized coordinate to [0, 1]; the input gradient is 0 outside
//    [0, 1] and one-sided (interior cell) at exactly 0 and 1.
//  * Thread safety: encodings are immutable after creation; forward/backward (and the
//    *WithScratch variants, given distinct scratch buffers) may be called concurrently.
class IEncoding {
public:
    virtual ~IEncoding() = default;

    [[nodiscard]] virtual const EncodingConfig& config() const noexcept = 0;
    [[nodiscard]] virtual uint32_t inputDim() const noexcept = 0;
    [[nodiscard]] virtual uint32_t rawOutputDim() const noexcept = 0;
    [[nodiscard]] virtual uint32_t outputDim() const noexcept = 0;
    [[nodiscard]] virtual uint64_t paramCount() const noexcept = 0;
    [[nodiscard]] bool hasTrainableParams() const noexcept { return paramCount() > 0; }

    // Initialize trainable parameters (e.g. uniform [-1e-4, 1e-4] for Grid2D / HashGrid3D)
    virtual void initParams(std::span<float> params, uint64_t seed) const = 0;

    // Forward: inputs [sampleCount * inputDim] -> outputs [sampleCount * outputDim]
    virtual void forward(std::span<const float> inputs,
                         std::span<const float> params,
                         std::span<float> outputs,
                         uint32_t sampleCount) const = 0;

    // Backward:
    //  - dParams (optional, if non-empty): ACCUMULATES (+=) parameter gradients.
    //  - dInputs (optional, if non-empty): WRITES (=) input gradients [sampleCount * inputDim].
    virtual void backward(std::span<const float> inputs,
                          std::span<const float> params,
                          std::span<const float> dOutputs,
                          std::span<float> dParams,
                          std::span<float> dInputs,
                          uint32_t sampleCount) const = 0;

    // Scratch size (in floats) needed by forwardWithScratch / backwardWithScratch for
    // `sampleCount` samples. 0 for every built-in encoding except Composite.
    [[nodiscard]] virtual uint64_t scratchFloatCount(uint32_t sampleCount) const noexcept {
        (void)sampleCount;
        return 0;
    }

    // Same contracts as forward / backward, but temporary buffers are carved out of `scratch`
    // (at least scratchFloatCount(sampleCount) floats): zero heap allocation for every
    // built-in encoding. The default implementations ignore `scratch`.
    virtual void forwardWithScratch(std::span<const float> inputs,
                                    std::span<const float> params,
                                    std::span<float> outputs,
                                    uint32_t sampleCount,
                                    std::span<float> scratch) const {
        (void)scratch;
        forward(inputs, params, outputs, sampleCount);
    }

    virtual void backwardWithScratch(std::span<const float> inputs,
                                     std::span<const float> params,
                                     std::span<const float> dOutputs,
                                     std::span<float> dParams,
                                     std::span<float> dInputs,
                                     uint32_t sampleCount,
                                     std::span<float> scratch) const {
        (void)scratch;
        backward(inputs, params, dOutputs, dParams, dInputs, sampleCount);
    }

    // Optional level metadata for Grid2D / HashGrid3D inspection & GPU upload
    [[nodiscard]] virtual std::span<const GridLevelInfo> gridLevels() const noexcept { return {}; }
};

[[nodiscard]] Result<std::unique_ptr<IEncoding>> createEncoding(const EncodingConfig& cfg);

// Spatial 3D prime hash shared between CPU reference and Slang shaders
[[nodiscard]] constexpr uint32_t hashGrid3DCoords(uint32_t x, uint32_t y, uint32_t z,
                                                  uint32_t tableMask) noexcept {
    constexpr uint32_t kPrime1 = 1u;
    constexpr uint32_t kPrime2 = 2654435761u;
    constexpr uint32_t kPrime3 = 805459861u;
    return ((x * kPrime1) ^ (y * kPrime2) ^ (z * kPrime3)) & tableMask;
}

} // namespace cynnl
