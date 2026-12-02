// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/config.hpp"

#include <cmath>
#include <string>

namespace cynnl {

EncodingConfig::EncodingConfig() = default;
EncodingConfig::~EncodingConfig() = default;
EncodingConfig::EncodingConfig(const EncodingConfig&) = default;
EncodingConfig& EncodingConfig::operator=(const EncodingConfig&) = default;
EncodingConfig::EncodingConfig(EncodingConfig&&) noexcept = default;
EncodingConfig& EncodingConfig::operator=(EncodingConfig&&) noexcept = default;

EncodingConfig EncodingConfig::makeIdentity(uint32_t dim) {
    EncodingConfig c;
    c.type = EncodingType::Identity;
    c.inputDim = dim;
    c.alignOutputTo16 = false;
    return c;
}

EncodingConfig EncodingConfig::makeFrequency(uint32_t dim, uint32_t numFreqs, bool includeId) {
    EncodingConfig c;
    c.type = EncodingType::Frequency;
    c.inputDim = dim;
    c.numFrequencies = numFreqs;
    c.includeIdentity = includeId;
    c.alignOutputTo16 = false;
    return c;
}

EncodingConfig EncodingConfig::makeTriangleWave(uint32_t dim, uint32_t numFreqs, bool includeId) {
    EncodingConfig c;
    c.type = EncodingType::TriangleWave;
    c.inputDim = dim;
    c.numFrequencies = numFreqs;
    c.includeIdentity = includeId;
    c.alignOutputTo16 = false;
    return c;
}

EncodingConfig EncodingConfig::makeOneBlob(uint32_t dim, uint32_t numBins) {
    EncodingConfig c;
    c.type = EncodingType::OneBlob;
    c.inputDim = dim;
    c.numBins = numBins;
    c.alignOutputTo16 = false;
    return c;
}

EncodingConfig EncodingConfig::makeSphericalHarmonics(uint32_t degree, bool normalize) {
    EncodingConfig c;
    c.type = EncodingType::SphericalHarmonics;
    c.inputDim = 3;
    c.shDegree = degree;
    c.normalizeInput = normalize;
    c.alignOutputTo16 = false;
    return c;
}

EncodingConfig EncodingConfig::makeGrid2D(uint32_t levels, uint32_t featuresPerLevel,
                                          uint32_t baseRes, float perLevelScale) {
    EncodingConfig c;
    c.type = EncodingType::MultiResGrid2D;
    c.inputDim = 2;
    c.numLevels = levels;
    c.featuresPerLevel = featuresPerLevel;
    c.baseResolution = baseRes;
    c.perLevelScale = perLevelScale;
    c.alignOutputTo16 = false;
    return c;
}

EncodingConfig EncodingConfig::makeHashGrid3D(uint32_t levels, uint32_t featuresPerLevel,
                                              uint32_t baseRes, float perLevelScale,
                                              uint32_t log2HashmapSize) {
    EncodingConfig c;
    c.type = EncodingType::MultiResHashGrid3D;
    c.inputDim = 3;
    c.numLevels = levels;
    c.featuresPerLevel = featuresPerLevel;
    c.baseResolution = baseRes;
    c.perLevelScale = perLevelScale;
    c.log2HashmapSize = log2HashmapSize;
    c.alignOutputTo16 = false;
    return c;
}

EncodingConfig EncodingConfig::makeComposite(uint32_t totalInputDim, std::vector<Slice> slices,
                                             bool alignTo16) {
    EncodingConfig c;
    c.type = EncodingType::Composite;
    c.inputDim = totalInputDim;
    c.slices = std::move(slices);
    c.alignOutputTo16 = alignTo16;
    return c;
}

uint32_t computeEncodingRawOutputDim(const EncodingConfig& cfg) {
    switch (cfg.type) {
    case EncodingType::Identity:
        return cfg.inputDim;
    case EncodingType::Frequency:
        return cfg.inputDim * (2u * cfg.numFrequencies + (cfg.includeIdentity ? 1u : 0u));
    case EncodingType::TriangleWave:
        return cfg.inputDim * (cfg.numFrequencies + (cfg.includeIdentity ? 1u : 0u));
    case EncodingType::OneBlob:
        return cfg.inputDim * cfg.numBins;
    case EncodingType::SphericalHarmonics:
        return cfg.shDegree * cfg.shDegree;
    case EncodingType::MultiResGrid2D:
    case EncodingType::MultiResHashGrid3D:
        return cfg.numLevels * cfg.featuresPerLevel;
    case EncodingType::Composite: {
        uint32_t total = 0u;
        for (const auto& s : cfg.slices) {
            total += computeEncodingOutputDim(s.config);
        }
        return total;
    }
    }
    return 0u;
}

uint32_t computeEncodingOutputDim(const EncodingConfig& cfg) {
    const uint32_t raw = computeEncodingRawOutputDim(cfg);
    if (cfg.type == EncodingType::Composite && cfg.alignOutputTo16) {
        return alignUp16(raw);
    }
    return raw;
}

Status validateEncodingConfig(const EncodingConfig& cfg) {
    if (cfg.inputDim == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Encoding inputDim must be > 0");
    }

    switch (cfg.type) {
    case EncodingType::Identity:
        return Status::success();

    case EncodingType::Frequency:
    case EncodingType::TriangleWave:
        if (cfg.numFrequencies == 0u || cfg.numFrequencies > 32u) {
            return Status::error(StatusCode::InvalidArgument, "numFrequencies must be in [1, 32]");
        }
        return Status::success();

    case EncodingType::OneBlob:
        if (cfg.numBins < 2u || cfg.numBins > 128u) {
            return Status::error(StatusCode::InvalidArgument, "OneBlob numBins must be in [2, 128]");
        }
        return Status::success();

    case EncodingType::SphericalHarmonics:
        if (cfg.inputDim != 3u) {
            return Status::error(StatusCode::InvalidArgument, "SphericalHarmonics requires inputDim == 3");
        }
        if (cfg.shDegree < 2u || cfg.shDegree > 4u) {
            return Status::error(StatusCode::InvalidArgument, "SphericalHarmonics shDegree must be in {2, 3, 4}");
        }
        return Status::success();

    case EncodingType::MultiResGrid2D:
        if (cfg.inputDim != 2u) {
            return Status::error(StatusCode::InvalidArgument, "MultiResGrid2D requires inputDim == 2");
        }
        if (cfg.numLevels == 0u || cfg.numLevels > 32u) {
            return Status::error(StatusCode::InvalidArgument, "MultiResGrid2D numLevels must be in [1, 32]");
        }
        if (cfg.featuresPerLevel != 1u && cfg.featuresPerLevel != 2u &&
            cfg.featuresPerLevel != 4u && cfg.featuresPerLevel != 8u) {
            return Status::error(StatusCode::InvalidArgument, "MultiResGrid2D featuresPerLevel must be in {1, 2, 4, 8}");
        }
        if (cfg.baseResolution < 2u || cfg.perLevelScale < 1.0f || !std::isfinite(cfg.perLevelScale)) {
            return Status::error(StatusCode::InvalidArgument, "Invalid Grid2D resolution or scale");
        }
        return Status::success();

    case EncodingType::MultiResHashGrid3D:
        if (cfg.inputDim != 3u) {
            return Status::error(StatusCode::InvalidArgument, "MultiResHashGrid3D requires inputDim == 3");
        }
        if (cfg.numLevels == 0u || cfg.numLevels > 32u) {
            return Status::error(StatusCode::InvalidArgument, "MultiResHashGrid3D numLevels must be in [1, 32]");
        }
        if (cfg.featuresPerLevel != 1u && cfg.featuresPerLevel != 2u &&
            cfg.featuresPerLevel != 4u && cfg.featuresPerLevel != 8u) {
            return Status::error(StatusCode::InvalidArgument, "MultiResHashGrid3D featuresPerLevel must be in {1, 2, 4, 8}");
        }
        if (cfg.baseResolution < 2u || cfg.perLevelScale < 1.0f || !std::isfinite(cfg.perLevelScale)) {
            return Status::error(StatusCode::InvalidArgument, "Invalid HashGrid3D resolution or scale");
        }
        if (cfg.log2HashmapSize < 4u || cfg.log2HashmapSize > 24u) {
            return Status::error(StatusCode::InvalidArgument, "log2HashmapSize must be in [4, 24]");
        }
        return Status::success();

    case EncodingType::Composite:
        if (cfg.slices.empty()) {
            return Status::error(StatusCode::InvalidArgument, "CompositeEncoding must contain at least one slice");
        }
        for (size_t i = 0; i < cfg.slices.size(); ++i) {
            const auto& s = cfg.slices[i];
            if (auto st = validateEncodingConfig(s.config); !st.ok()) {
                return Status::error(st.code, "Slice " + std::to_string(i) + ": " + st.message);
            }
            if (s.inputOffset + s.config.inputDim > cfg.inputDim) {
                return Status::error(StatusCode::OutOfRange,
                    "Composite slice " + std::to_string(i) + " exceeds total inputDim");
            }
        }
        return Status::success();
    }

    return Status::error(StatusCode::InvalidArgument, "Unknown EncodingType");
}

Status validateMlpConfig(const MlpConfig& cfg) {
    if (cfg.hiddenWidth != 16u && cfg.hiddenWidth != 32u &&
        cfg.hiddenWidth != 64u && cfg.hiddenWidth != 128u) {
        return Status::error(StatusCode::InvalidArgument, "MlpConfig hiddenWidth must be 16, 32, 64, or 128");
    }
    if (cfg.hiddenLayers < 1u || cfg.hiddenLayers > 6u) {
        return Status::error(StatusCode::InvalidArgument, "MlpConfig hiddenLayers must be in [1, 6]");
    }
    if (cfg.outputDim == 0u || cfg.outputDim > 128u) {
        return Status::error(StatusCode::InvalidArgument, "MlpConfig outputDim must be in [1, 128]");
    }
    if (cfg.safeExpMaxLog <= 0.0f || !std::isfinite(cfg.safeExpMaxLog)) {
        return Status::error(StatusCode::InvalidArgument, "safeExpMaxLog must be positive and finite");
    }
    return Status::success();
}

Status validateNetworkConfig(const NetworkConfig& cfg) {
    if (auto st = validateEncodingConfig(cfg.encoding); !st.ok()) {
        return st;
    }
    if (auto st = validateMlpConfig(cfg.mlp); !st.ok()) {
        return st;
    }
    if (cfg.networkCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "networkCount must be >= 1");
    }
    if (cfg.lossEpsilon <= 0.0f || !std::isfinite(cfg.lossEpsilon)) {
        return Status::error(StatusCode::InvalidArgument, "lossEpsilon must be > 0");
    }
    if (cfg.huberDelta <= 0.0f || !std::isfinite(cfg.huberDelta)) {
        return Status::error(StatusCode::InvalidArgument, "huberDelta must be > 0");
    }
    if (cfg.optimizer.learningRate < 0.0f || cfg.optimizer.encodingLearningRate < 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "learningRate must be >= 0");
    }
    if (cfg.optimizer.lossScale <= 0.0f || !std::isfinite(cfg.optimizer.lossScale)) {
        return Status::error(StatusCode::InvalidArgument, "lossScale must be > 0");
    }
    if (cfg.ema.decay < 0.0f || cfg.ema.decay >= 1.0f) {
        return Status::error(StatusCode::InvalidArgument, "EMA decay must be in [0, 1)");
    }
    return Status::success();
}

} // namespace cynnl
