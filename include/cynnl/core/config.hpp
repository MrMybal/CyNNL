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
    Huber = 4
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
    uint32_t featuresPerLevel = 2; // 2, 4, or 8
    uint32_t baseResolution = 16;
    float perLevelScale = 1.5f;
    uint32_t log2HashmapSize = 19; // HashGrid3D only: T = 2^log2HashmapSize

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
                                     uint32_t baseRes, float perLevelScale);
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
    uint32_t hiddenWidth = 64; // Must be 16, 32, 64, or 128
    uint32_t hiddenLayers = 4; // Must be in [1, 6]
    uint32_t outputDim = 3;
    Activation hiddenActivation = Activation::ReLU;
    Activation outputActivation = Activation::None;
    float leakyReluAlpha = 0.01f;
    float softplusBeta = 1.0f;
    float safeExpMaxLog = 10.0f;
    bool useBias = true;
};

struct OptimizerConfig {
    OptimizerType type = OptimizerType::Adam;
    float learningRate = 1e-2f;
    float encodingLearningRate = 1e-2f;
    float beta1 = 0.9f;
    float beta2 = 0.99f;
    float epsilon = 1e-15f;
    float momentum = 0.9f;
    float weightDecay = 1e-6f;
    float lossScale = 128.0f;
    bool dynamicLossScale = false;
};

struct EmaConfig {
    bool enabled = true;
    float decay = 0.99f;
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
    uint64_t seed = 42;
};

[[nodiscard]] Status validateEncodingConfig(const EncodingConfig& cfg);
[[nodiscard]] Status validateMlpConfig(const MlpConfig& cfg);
[[nodiscard]] Status validateNetworkConfig(const NetworkConfig& cfg);

[[nodiscard]] uint32_t computeEncodingRawOutputDim(const EncodingConfig& cfg);
[[nodiscard]] uint32_t computeEncodingOutputDim(const EncodingConfig& cfg);

} // namespace cynnl
