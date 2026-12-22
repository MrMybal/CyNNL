// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/config.hpp"

#include "portable_math.hpp"

#include <algorithm>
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
                                          uint32_t baseRes, float perLevelScale, bool periodic) {
    EncodingConfig c;
    c.type = EncodingType::MultiResGrid2D;
    c.periodic = periodic;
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

namespace {

Status invalid(std::string msg) {
    return Status::error(StatusCode::InvalidArgument, std::move(msg));
}

bool isFiniteNonNegative(float v) noexcept { return std::isfinite(v) && v >= 0.0f; }
bool isFinitePositive(float v) noexcept { return std::isfinite(v) && v > 0.0f; }
bool isUnitInterval(float v) noexcept { return std::isfinite(v) && v >= 0.0f && v < 1.0f; } // [0, 1)

bool isValidActivation(Activation a) noexcept {
    return static_cast<uint32_t>(a) <= static_cast<uint32_t>(Activation::SafeExp);
}

// Per-level resolution exactly as the grid encodings compute it:
// res_l = max(2, floor(baseResolution * perLevelScale^l)) (double precision).
// Returns the unclamped double so callers can range-check before any integer conversion.
double gridLevelResolution(const EncodingConfig& cfg, uint32_t level) noexcept {
    const double resD = static_cast<double>(cfg.baseResolution) *
                        detail::portablePow(static_cast<double>(cfg.perLevelScale), level);
    return std::max(2.0, std::floor(resD));
}

struct EncodingFacts {
    uint64_t outputDim = 0;  // computeEncodingOutputDim (aligned for Composite)
    uint64_t paramCount = 0; // trainable floats for one network
};

Status checkGridCommon(const EncodingConfig& cfg, const char* name, uint32_t requiredInputDim,
                       uint32_t maxResolution) {
    const std::string n(name);
    if (cfg.inputDim != requiredInputDim) {
        return invalid(n + " requires inputDim == " + std::to_string(requiredInputDim));
    }
    if (cfg.numLevels == 0u || cfg.numLevels > 32u) {
        return invalid(n + " numLevels must be in [1, 32]");
    }
    if (cfg.featuresPerLevel != 1u && cfg.featuresPerLevel != 2u &&
        cfg.featuresPerLevel != 4u && cfg.featuresPerLevel != 8u) {
        return invalid(n + " featuresPerLevel must be in {1, 2, 4, 8}");
    }
    if (cfg.baseResolution < 2u) {
        return invalid(n + " baseResolution must be >= 2");
    }
    if (!std::isfinite(cfg.perLevelScale) || cfg.perLevelScale < 1.0f ||
        cfg.perLevelScale > kMaxPerLevelScale) {
        return invalid(n + " perLevelScale must be finite and in [1, 8]");
    }
    // Resolution grows monotonically with the level: checking the finest level is enough.
    const double maxRes = gridLevelResolution(cfg, cfg.numLevels - 1u);
    if (!(maxRes <= static_cast<double>(maxResolution))) {
        return Status::error(StatusCode::OutOfRange,
            n + " finest level resolution exceeds " + std::to_string(maxResolution));
    }
    return Status::success();
}

Status validateEncodingImpl(const EncodingConfig& cfg, uint32_t depth, EncodingFacts& facts) {
    facts = {};
    if (cfg.inputDim == 0u) {
        return invalid("Encoding inputDim must be > 0");
    }
    if (cfg.inputDim > kMaxEncodingInputDim) {
        return invalid("Encoding inputDim must be <= " + std::to_string(kMaxEncodingInputDim));
    }
    if (cfg.periodic && cfg.type != EncodingType::MultiResGrid2D) {
        return invalid("periodic is for MultiResGrid2D only");
    }

    const uint64_t inD = cfg.inputDim;
    switch (cfg.type) {
    case EncodingType::Identity:
        facts.outputDim = inD;
        break;

    case EncodingType::Frequency:
        if (cfg.numFrequencies == 0u || cfg.numFrequencies > kMaxFrequencyOctaves) {
            return invalid("Frequency numFrequencies must be in [1, 16]");
        }
        facts.outputDim = inD * (2ull * cfg.numFrequencies + (cfg.includeIdentity ? 1ull : 0ull));
        break;

    case EncodingType::TriangleWave:
        if (cfg.numFrequencies == 0u || cfg.numFrequencies > kMaxTriangleWaveOctaves) {
            return invalid("numFrequencies must be in [1, 32]");
        }
        facts.outputDim = inD * (static_cast<uint64_t>(cfg.numFrequencies) + (cfg.includeIdentity ? 1ull : 0ull));
        break;

    case EncodingType::OneBlob:
        if (cfg.numBins < 2u || cfg.numBins > 128u) {
            return invalid("OneBlob numBins must be in [2, 128]");
        }
        facts.outputDim = inD * cfg.numBins;
        break;

    case EncodingType::SphericalHarmonics:
        if (cfg.inputDim != 3u) {
            return invalid("SphericalHarmonics requires inputDim == 3");
        }
        if (cfg.shDegree < 2u || cfg.shDegree > 4u) {
            return invalid("SphericalHarmonics shDegree must be in {2, 3, 4}");
        }
        facts.outputDim = static_cast<uint64_t>(cfg.shDegree) * cfg.shDegree;
        break;

    case EncodingType::MultiResGrid2D: {
        if (auto st = checkGridCommon(cfg, "MultiResGrid2D", 2u, kMaxGrid2DResolution); !st.ok()) {
            return st;
        }
        uint64_t params = 0;
        for (uint32_t l = 0; l < cfg.numLevels; ++l) {
            const uint64_t side = static_cast<uint64_t>(gridLevelResolution(cfg, l)) + 1ull;
            params += side * side * cfg.featuresPerLevel; // <= 32 * 65537^2 * 8: no overflow
        }
        facts.outputDim = static_cast<uint64_t>(cfg.numLevels) * cfg.featuresPerLevel;
        facts.paramCount = params;
        break;
    }

    case EncodingType::MultiResHashGrid3D: {
        if (auto st = checkGridCommon(cfg, "MultiResHashGrid3D", 3u, kMaxHashGrid3DResolution); !st.ok()) {
            return st;
        }
        if (cfg.log2HashmapSize < 4u || cfg.log2HashmapSize > 24u) {
            return invalid("log2HashmapSize must be in [4, 24]");
        }
        const uint64_t maxEntries = 1ull << cfg.log2HashmapSize;
        uint64_t params = 0;
        for (uint32_t l = 0; l < cfg.numLevels; ++l) {
            const uint64_t side = static_cast<uint64_t>(gridLevelResolution(cfg, l)) + 1ull;
            const uint64_t dense = side * side * side; // side <= 2^21 + 1: fits in 64 bits
            params += std::min(dense, maxEntries) * cfg.featuresPerLevel;
        }
        facts.outputDim = static_cast<uint64_t>(cfg.numLevels) * cfg.featuresPerLevel;
        facts.paramCount = params;
        break;
    }

    case EncodingType::Composite: {
        if (depth > kMaxCompositeDepth) {
            return invalid("CompositeEncoding nesting depth exceeds " + std::to_string(kMaxCompositeDepth));
        }
        if (cfg.slices.empty()) {
            return invalid("CompositeEncoding must contain at least one slice");
        }
        if (cfg.slices.size() > kMaxCompositeSlices) {
            return invalid("CompositeEncoding supports at most " + std::to_string(kMaxCompositeSlices) + " slices");
        }
        uint64_t rawOut = 0;
        uint64_t params = 0;
        for (size_t i = 0; i < cfg.slices.size(); ++i) {
            const auto& s = cfg.slices[i];
            EncodingFacts sub;
            if (auto st = validateEncodingImpl(s.config, depth + 1u, sub); !st.ok()) {
                return Status::error(st.code, "Slice " + std::to_string(i) + ": " + st.message);
            }
            if (static_cast<uint64_t>(s.inputOffset) + s.config.inputDim > inD) {
                return Status::error(StatusCode::OutOfRange,
                    "Composite slice " + std::to_string(i) + " exceeds total inputDim");
            }
            rawOut += sub.outputDim; // each <= 128, at most 64 slices: no overflow
            params += sub.paramCount;
            if (params > kMaxParamsPerNetwork) {
                return Status::error(StatusCode::OutOfRange,
                    "Encoding parameter count exceeds 2^31 floats per network");
            }
        }
        facts.outputDim = cfg.alignOutputTo16 ? alignUp64(rawOut, 16ull) : rawOut;
        facts.paramCount = params;
        break;
    }

    default:
        return invalid("Unknown EncodingType");
    }

    if (facts.outputDim > kMaxEncodedDim) {
        return Status::error(StatusCode::OutOfRange,
            "Encoded output dimension " + std::to_string(facts.outputDim) + " exceeds " +
            std::to_string(kMaxEncodedDim));
    }
    if (facts.paramCount > kMaxParamsPerNetwork) {
        return Status::error(StatusCode::OutOfRange,
            "Encoding parameter count exceeds 2^31 floats per network");
    }
    return Status::success();
}

// MLP parameter count of one network (weights + optional biases) in 64-bit arithmetic.
uint64_t mlpParamCount64(uint64_t inputDim, const MlpConfig& cfg) noexcept {
    const uint64_t h = cfg.hiddenWidth;
    const uint64_t out = cfg.outputDim;
    const uint64_t bias = cfg.useBias ? 1ull : 0ull;
    uint64_t total = (inputDim + bias) * h;                                  // input layer
    total += static_cast<uint64_t>(cfg.hiddenLayers - 1u) * (h + bias) * h;  // hidden -> hidden
    total += (h + bias) * out;                                               // output layer
    return total;
}

} // namespace

Status validateEncodingConfig(const EncodingConfig& cfg) {
    EncodingFacts facts;
    return validateEncodingImpl(cfg, 0u, facts);
}

Status validateMlpConfig(const MlpConfig& cfg) {
    if (cfg.hiddenWidth < kMinHiddenWidth || cfg.hiddenWidth > kMaxHiddenWidth ||
        (cfg.hiddenWidth % 16u) != 0u) {
        return invalid("MlpConfig hiddenWidth must be a multiple of 16 in [16, 128]");
    }
    if (cfg.hiddenLayers < 1u || cfg.hiddenLayers > 6u) {
        return invalid("MlpConfig hiddenLayers must be in [1, 6]");
    }
    if (cfg.outputDim == 0u || cfg.outputDim > kMaxMlpOutputDim) {
        return invalid("MlpConfig outputDim must be in [1, 128]");
    }
    if (!isValidActivation(cfg.hiddenActivation) || !isValidActivation(cfg.outputActivation)) {
        return invalid("MlpConfig activation is not a valid Activation value");
    }
    if (!std::isfinite(cfg.leakyReluAlpha)) {
        return invalid("leakyReluAlpha must be finite");
    }
    if (!isFinitePositive(cfg.softplusBeta)) {
        return invalid("softplusBeta must be positive and finite");
    }
    if (!isFinitePositive(cfg.safeExpMaxLog)) {
        return invalid("safeExpMaxLog must be positive and finite");
    }
    if (!isFinitePositive(cfg.outputLayerInitScale)) {
        return invalid("outputLayerInitScale must be positive and finite");
    }
    return Status::success();
}

Status validateNetworkConfig(const NetworkConfig& cfg) {
    EncodingFacts enc;
    if (auto st = validateEncodingImpl(cfg.encoding, 0u, enc); !st.ok()) {
        return st;
    }
    if (auto st = validateMlpConfig(cfg.mlp); !st.ok()) {
        return st;
    }
    if (cfg.networkCount == 0u || cfg.networkCount > kMaxNetworkCount) {
        return invalid("networkCount must be in [1, " + std::to_string(kMaxNetworkCount) + "]");
    }
    if (static_cast<uint32_t>(cfg.loss) > static_cast<uint32_t>(LossType::External)) {
        return invalid("loss is not a valid LossType value");
    }
    if (static_cast<uint32_t>(cfg.optimizer.type) > static_cast<uint32_t>(OptimizerType::Adam)) {
        return invalid("optimizer.type is not a valid OptimizerType value");
    }
    if (!isFinitePositive(cfg.lossEpsilon)) {
        return invalid("lossEpsilon must be > 0");
    }
    if (!isFinitePositive(cfg.huberDelta)) {
        return invalid("huberDelta must be > 0");
    }

    const auto& o = cfg.optimizer;
    if (!isFiniteNonNegative(o.learningRate) || !isFiniteNonNegative(o.encodingLearningRate)) {
        return invalid("learningRate must be finite and >= 0");
    }
    if (!isUnitInterval(o.beta1) || !isUnitInterval(o.beta2)) {
        return invalid("Adam beta1 / beta2 must be in [0, 1)");
    }
    if (!isFinitePositive(o.epsilon)) {
        return invalid("optimizer epsilon must be finite and > 0");
    }
    if (!isUnitInterval(o.momentum)) {
        return invalid("SGD momentum must be in [0, 1)");
    }
    if (!isFiniteNonNegative(o.weightDecay)) {
        return invalid("weightDecay must be finite and >= 0");
    }
    if (!isFinitePositive(o.lossScale)) {
        return invalid("lossScale must be > 0");
    }
    if (!isUnitInterval(cfg.ema.decay)) {
        return invalid("EMA decay must be in [0, 1)");
    }

    const uint64_t perNetwork = enc.paramCount + mlpParamCount64(enc.outputDim, cfg.mlp);
    if (perNetwork > kMaxParamsPerNetwork) {
        return Status::error(StatusCode::OutOfRange, "Parameter count exceeds 2^31 floats per network");
    }
    if (perNetwork * cfg.networkCount > kMaxTotalParams) { // <= 2^31 * 4096: no overflow
        return Status::error(StatusCode::OutOfRange, "Total parameter count exceeds 2^32 floats");
    }
    return Status::success();
}

namespace {

std::string mismatch(const std::string& path, const char* what) {
    return "Incompatible configs: " + path + std::string(what) + " differs";
}

Status compareEncoding(const EncodingConfig& a, const EncodingConfig& b, const std::string& path) {
    auto diff = [&](const char* what) {
        return Status::error(StatusCode::InvalidArgument, mismatch(path, what));
    };
    if (a.type != b.type) return diff("encoding.type");
    if (a.inputDim != b.inputDim) return diff("encoding.inputDim");

    switch (a.type) {
    case EncodingType::Identity:
        break;
    case EncodingType::Frequency:
    case EncodingType::TriangleWave:
        if (a.numFrequencies != b.numFrequencies) return diff("encoding.numFrequencies");
        if (a.includeIdentity != b.includeIdentity) return diff("encoding.includeIdentity");
        break;
    case EncodingType::OneBlob:
        if (a.numBins != b.numBins) return diff("encoding.numBins");
        break;
    case EncodingType::SphericalHarmonics:
        if (a.shDegree != b.shDegree) return diff("encoding.shDegree");
        if (a.normalizeInput != b.normalizeInput) return diff("encoding.normalizeInput");
        break;
    case EncodingType::MultiResGrid2D:
    case EncodingType::MultiResHashGrid3D:
        if (a.numLevels != b.numLevels) return diff("encoding.numLevels");
        if (a.featuresPerLevel != b.featuresPerLevel) return diff("encoding.featuresPerLevel");
        if (a.baseResolution != b.baseResolution) return diff("encoding.baseResolution");
        if (a.perLevelScale != b.perLevelScale) return diff("encoding.perLevelScale");
        if (a.periodic != b.periodic) return diff("encoding.periodic");
        if (a.type == EncodingType::MultiResHashGrid3D && a.log2HashmapSize != b.log2HashmapSize) {
            return diff("encoding.log2HashmapSize");
        }
        break;
    case EncodingType::Composite:
        if (a.alignOutputTo16 != b.alignOutputTo16) return diff("encoding.alignOutputTo16");
        if (a.slices.size() != b.slices.size()) return diff("encoding.slices.size()");
        for (size_t i = 0; i < a.slices.size(); ++i) {
            const std::string sub = path + "slices[" + std::to_string(i) + "].";
            if (a.slices[i].inputOffset != b.slices[i].inputOffset) {
                return Status::error(StatusCode::InvalidArgument, mismatch(sub, "inputOffset"));
            }
            if (auto st = compareEncoding(a.slices[i].config, b.slices[i].config, sub); !st.ok()) {
                return st;
            }
        }
        break;
    default:
        return diff("encoding.type (unknown)");
    }
    return Status::success();
}

bool usesActivation(const MlpConfig& m, Activation act) noexcept {
    return m.hiddenActivation == act || m.outputActivation == act;
}

} // namespace

Status checkCompatible(const NetworkConfig& a, const NetworkConfig& b) {
    if (auto st = compareEncoding(a.encoding, b.encoding, ""); !st.ok()) {
        return st;
    }
    auto diff = [](const char* what) {
        return Status::error(StatusCode::InvalidArgument, mismatch("", what));
    };
    const auto& ma = a.mlp;
    const auto& mb = b.mlp;
    if (ma.hiddenWidth != mb.hiddenWidth) return diff("mlp.hiddenWidth");
    if (ma.hiddenLayers != mb.hiddenLayers) return diff("mlp.hiddenLayers");
    if (ma.outputDim != mb.outputDim) return diff("mlp.outputDim");
    if (ma.hiddenActivation != mb.hiddenActivation) return diff("mlp.hiddenActivation");
    if (ma.outputActivation != mb.outputActivation) return diff("mlp.outputActivation");
    if (ma.useBias != mb.useBias) return diff("mlp.useBias");
    if (usesActivation(ma, Activation::LeakyReLU) && ma.leakyReluAlpha != mb.leakyReluAlpha) {
        return diff("mlp.leakyReluAlpha");
    }
    if (usesActivation(ma, Activation::Softplus) && ma.softplusBeta != mb.softplusBeta) {
        return diff("mlp.softplusBeta");
    }
    if (usesActivation(ma, Activation::SafeExp) && ma.safeExpMaxLog != mb.safeExpMaxLog) {
        return diff("mlp.safeExpMaxLog");
    }
    if (a.networkCount != b.networkCount) return diff("networkCount");
    if (a.ema.enabled != b.ema.enabled) return diff("ema.enabled");
    return Status::success();
}

} // namespace cynnl
