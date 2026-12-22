// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#include <cstdint>
#include <vector>

namespace cynnl {

enum class Activation : uint8_t {
    None = 0,
    ReLU = 1,
    LeakyReLU = 2,
    HardSwish = 3,
    SiLU = 4,
    Sigmoid = 5,
    Softplus = 6,
    SafeExp = 7
};

enum class LossType : uint8_t {
    L2 = 0,
    RelativeL2 = 1,
    L1 = 2,
    RelativeL1 = 3,
    Huber = 4,
    // The caller supplies dL/dOutput itself (CpuNetwork::trainStepFromOutputGrad).
    // computeLossAndGrad() rejects it (returns NaN, zero gradient). Appended last in 0.3
    // so the numeric values of the other enumerators (stored in .cynnl files) do not move.
    External = 5
};

enum class EncodingType : uint8_t {
    Identity = 0,
    Frequency = 1,
    TriangleWave = 2,
    OneBlob = 3,
    SphericalHarmonics = 4,
    MultiResGrid2D = 5,
    MultiResHashGrid3D = 6,
    Composite = 7
};

enum class OptimizerType : uint8_t {
    SGD = 0,
    Adam = 1
};

struct EncodingSlice;

struct EncodingConfig {
    using Slice = EncodingSlice;

    EncodingType type = EncodingType::Identity;
    uint32_t inputDim = 3;

    // Frequency / TriangleWave
    uint32_t numFrequencies = 6;
    bool includeIdentity = false;

    // OneBlob (quartic C2 kernel integrated per bin)
    uint32_t numBins = 16;

    // SphericalHarmonics (degree L in {2, 3, 4} -> 4, 9, 16 coeffs)
    uint32_t shDegree = 3;
    bool normalizeInput = true;

    // MultiResGrid2D / MultiResHashGrid3D
    uint32_t numLevels = 16;
    uint32_t featuresPerLevel = 2; // 1, 2, 4 or 8
    uint32_t baseResolution = 16;
    float perLevelScale = 1.5f;
    uint32_t log2HashmapSize = 19; // HashGrid3D only: T = 2^log2HashmapSize
    // Grid2D only (v0.4.2): the grid repeats, without a seam. The inputs are taken modulo 1 instead of
    // being clamped to [0, 1], and the last row and column of each level are its first ones (they keep
    // their place among the parameters, unused). For tiling textures.
    bool periodic = false;

    // CompositeEncoding
    std::vector<EncodingSlice> slices;
    bool alignOutputTo16 = true;

    EncodingConfig();
    ~EncodingConfig();
    EncodingConfig(const EncodingConfig&);
    EncodingConfig& operator=(const EncodingConfig&);
    EncodingConfig(EncodingConfig&&) noexcept;
    EncodingConfig& operator=(EncodingConfig&&) noexcept;

    // Convenience builders
    static EncodingConfig makeIdentity(uint32_t dim);
    static EncodingConfig makeFrequency(uint32_t dim, uint32_t numFreqs, bool includeId = false);
    static EncodingConfig makeTriangleWave(uint32_t dim, uint32_t numFreqs, bool includeId = false);
    static EncodingConfig makeOneBlob(uint32_t dim, uint32_t numBins = 16);
    static EncodingConfig makeSphericalHarmonics(uint32_t degree = 3, bool normalize = true);
    static EncodingConfig makeGrid2D(uint32_t levels, uint32_t featuresPerLevel,
                                     uint32_t baseRes, float perLevelScale, bool periodic = false);
    static EncodingConfig makeHashGrid3D(uint32_t levels, uint32_t featuresPerLevel,
                                         uint32_t baseRes, float perLevelScale,
                                         uint32_t log2HashmapSize);
    static EncodingConfig makeComposite(uint32_t totalInputDim, std::vector<EncodingSlice> slices,
                                        bool alignTo16 = true);
};

struct EncodingSlice {
    uint32_t inputOffset = 0;
    EncodingConfig config;
};

struct MlpConfig {
    uint32_t hiddenWidth = 64; // Any multiple of 16 in [16, 128] (e.g. 16, 32, 48, 64, ..., 128)
    uint32_t hiddenLayers = 4; // Must be in [1, 6]
    uint32_t outputDim = 3;    // Must be in [1, 128]
    Activation hiddenActivation = Activation::ReLU;
    Activation outputActivation = Activation::None;
    float leakyReluAlpha = 0.01f;
    float softplusBeta = 1.0f;
    float safeExpMaxLog = 10.0f;
    bool useBias = true;
    // Multiplies the output layer weights after the regular initialization (finite, > 0).
    // 1.0 keeps the exact 0.2 initialization. Initialization-only: not serialized and not
    // part of checkCompatible().
    float outputLayerInitScale = 1.0f;
};

struct OptimizerConfig {
    OptimizerType type = OptimizerType::Adam;
    float learningRate = 1e-2f;
    float encodingLearningRate = 1e-2f;
    float beta1 = 0.9f;
    float beta2 = 0.99f;
    float epsilon = 1e-15f;
    float momentum = 0.9f;
    float weightDecay = 1e-6f; // MLP weights only: never the biases nor the encoding parameters (grids)
    float lossScale = 128.0f;
    bool dynamicLossScale = false;
};

struct EmaConfig {
    bool enabled = true;
    float decay = 0.99f; // Must be in [0, 1)
    // When true, the effective decay at optimizer step t (t >= 1, counted after the step) is
    // min(decay, (1 + t) / (10 + t)), so the EMA follows the master weights closely at first.
    bool biasCorrectedWarmup = true;
};

struct QatConfig {
    bool enabled = false;
    bool quantizeHiddenActivations = false;
};

struct NetworkConfig {
    EncodingConfig encoding;
    MlpConfig mlp;
    LossType loss = LossType::RelativeL2;
    float lossEpsilon = 1e-2f;
    float huberDelta = 1.0f;
    OptimizerConfig optimizer;
    EmaConfig ema;
    QatConfig qat;
    uint32_t networkCount = 1; // Multi-network support (network_id / mlp_id)
    // Initial weights and grids, independent from one network to the next; network 0 is the one a
    // configuration with networkCount = 1 gives.
    uint64_t seed = 42;
};

// ---------------------------------------------------------------------------
// Validation limits (0.3). Configurations outside these limits are rejected by
// validate*Config(), CpuNetwork::create() and deserializeNetwork().
// ---------------------------------------------------------------------------
inline constexpr uint32_t kMaxEncodingInputDim = 64u;      // inputDim of every (sub-)encoding
inline constexpr uint32_t kMaxEncodedDim = 128u;           // computeEncodingOutputDim() at every level
inline constexpr uint32_t kMaxFrequencyOctaves = 16u;      // Frequency numFrequencies
inline constexpr uint32_t kMaxTriangleWaveOctaves = 32u;   // TriangleWave numFrequencies
inline constexpr uint32_t kMaxGrid2DResolution = 65536u;   // per-level resolution of MultiResGrid2D
inline constexpr uint32_t kMaxHashGrid3DResolution = 1u << 21; // per-axis resolution of MultiResHashGrid3D
inline constexpr float kMaxPerLevelScale = 8.0f;           // perLevelScale in [1, 8]
inline constexpr uint32_t kMaxCompositeDepth = 8u;         // nesting depth of Composite (top level = 0)
inline constexpr uint32_t kMaxCompositeSlices = 64u;
inline constexpr uint32_t kMaxNetworkCount = 4096u;
inline constexpr uint32_t kMinHiddenWidth = 16u;
inline constexpr uint32_t kMaxHiddenWidth = 128u;          // hiddenWidth: multiple of 16 in [16, 128]
inline constexpr uint32_t kMaxMlpOutputDim = 128u;
inline constexpr uint64_t kMaxParamsPerNetwork = 1ull << 31; // encoding + MLP floats, one network
inline constexpr uint64_t kMaxTotalParams = 1ull << 32;      // encoding + MLP floats, all networks

[[nodiscard]] Status validateEncodingConfig(const EncodingConfig& cfg);
[[nodiscard]] Status validateMlpConfig(const MlpConfig& cfg);
[[nodiscard]] Status validateNetworkConfig(const NetworkConfig& cfg);

// Topology compatibility: Ok when weights trained with `a` can be loaded into a network built
// from `b` (same encoding tree and parameters, MLP dims/layers/activations/bias, outputDim,
// networkCount and EMA enabled). Hyperparameters (learning rates, loss, optimizer, seed,
// outputLayerInitScale, QAT) are ignored. The message names the first difference.
[[nodiscard]] Status checkCompatible(const NetworkConfig& a, const NetworkConfig& b);

[[nodiscard]] uint32_t computeEncodingRawOutputDim(const EncodingConfig& cfg);
[[nodiscard]] uint32_t computeEncodingOutputDim(const EncodingConfig& cfg);

} // namespace cynnl
