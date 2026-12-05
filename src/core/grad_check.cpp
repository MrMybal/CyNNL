// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/grad_check.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

namespace cynnl {

namespace {

inline double dotProduct(std::span<const float> a, std::span<const float> b) noexcept {
    double sum = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

std::vector<float> makeRandomWeights(size_t n, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> w(n);
    for (size_t i = 0; i < n; ++i) {
        w[i] = rng.nextUniform(-1.0f, 1.0f);
    }
    return w;
}

std::vector<size_t> selectIndices(std::span<const float> analytical, uint32_t maxChecks, uint64_t seed) {
    const size_t n = analytical.size();
    std::vector<size_t> indices;
    if (maxChecks == 0u) {
        return indices; // reported as "nothing checked" (not passed)
    }
    if (n <= maxChecks) {
        indices.resize(n);
        for (size_t i = 0; i < n; ++i) indices[i] = i;
        return indices;
    }

    // Prioritize non-zero analytical entries so sparse tables (e.g. HashGrid3D) are thoroughly tested
    std::vector<size_t> nonZero;
    std::vector<size_t> zero;
    nonZero.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(analytical[i]) > 1e-8f) {
            nonZero.push_back(i);
        } else {
            zero.push_back(i);
        }
    }

    Rng rng(seed);
    auto sampleFrom = [&](const std::vector<size_t>& pool, size_t count) {
        if (pool.size() <= count) {
            indices.insert(indices.end(), pool.begin(), pool.end());
            return;
        }
        const size_t stride = std::max<size_t>(1, pool.size() / count);
        size_t offset = static_cast<size_t>(rng.nextU32()) % stride;
        for (size_t k = 0; k < count && (k * stride + offset) < pool.size(); ++k) {
            indices.push_back(pool[k * stride + offset]);
        }
    };

    const size_t zeroQuota = std::min<size_t>(zero.size(), maxChecks / 8u + 1u);
    const size_t nonZeroQuota = maxChecks - zeroQuota;
    sampleFrom(nonZero, nonZeroQuota);
    sampleFrom(zero, zeroQuota);
    return indices;
}

void updateReport(GradCheckReport& rep, size_t idx, double analytical, double numerical,
                  const GradCheckOptions& opt) {
    const double absErr = std::fabs(analytical - numerical);
    const double magnitude = std::max(std::fabs(analytical), std::fabs(numerical));
    const double relErr = absErr / std::max(1.0, magnitude);
    ++rep.checkedCount;

    // Mixed tolerance: both absTol and relTol contribute (NaN errors always fail).
    const bool failedThis = !(absErr <= opt.absTol + opt.relTol * magnitude);
    if (absErr > rep.maxAbsError) {
        rep.maxAbsError = absErr;
        rep.worstIndex = idx;
        rep.worstAnalytical = analytical;
        rep.worstNumerical = numerical;
    }
    if (relErr > rep.maxRelError) {
        rep.maxRelError = relErr;
    }
    if (failedThis) {
        rep.passed = false;
    }
}

void finalizeReport(GradCheckReport& rep, const char* nothingCheckedReason = nullptr) {
    std::ostringstream oss;
    if (rep.checkedCount == 0u) {
        // An empty check proves nothing: never report it as passed.
        rep.passed = false;
        oss << "nothing checked"
            << (nothingCheckedReason ? std::string(": ") + nothingCheckedReason : std::string()) << "; ";
    }
    oss << "checked=" << rep.checkedCount
        << " maxAbsErr=" << rep.maxAbsError
        << " maxRelErr=" << rep.maxRelError
        << " worstIdx=" << rep.worstIndex
        << " (ana=" << rep.worstAnalytical << ", num=" << rep.worstNumerical << ")";
    rep.detail = oss.str();
}

} // namespace

GradCheckReport checkActivationGradient(Activation act, std::span<const float> testPoints,
                                        float leakyAlpha, float softplusBeta, float safeExpMaxLog,
                                        const GradCheckOptions& opt) {
    GradCheckReport rep;
    rep.passed = true;
    const float eps = opt.eps;

    for (size_t i = 0; i < testPoints.size(); ++i) {
        const float x = testPoints[i];
        const double ana = activateBackward(act, x, 1.0f, leakyAlpha, softplusBeta, safeExpMaxLog);
        const double fPlus = activateForward(act, x + eps, leakyAlpha, softplusBeta, safeExpMaxLog);
        const double fMinus = activateForward(act, x - eps, leakyAlpha, softplusBeta, safeExpMaxLog);
        const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
        updateReport(rep, i, ana, num, opt);
    }

    finalizeReport(rep);
    return rep;
}

GradCheckReport checkLossGradient(const LossParams& lossParams, std::span<const float> pred,
                                  std::span<const float> target, uint32_t sampleCount,
                                  uint32_t outputDim, const GradCheckOptions& opt) {
    GradCheckReport rep;
    rep.passed = true;

    const size_t total = static_cast<size_t>(sampleCount) * outputDim;
    std::vector<float> dPred(total, 0.0f);
    LossParams lp = lossParams;
    lp.lossScale = 1.0f;
    (void)computeLossAndGrad(pred, target, dPred, sampleCount, outputDim, lp);

    std::vector<float> predMut(pred.begin(), pred.end());
    const float eps = opt.eps;

    for (size_t i = 0; i < total; ++i) {
        const float orig = predMut[i];
        predMut[i] = orig + eps;
        const double fPlus = computeLossDetachedRef(predMut, target, pred, sampleCount, outputDim, lp);
        predMut[i] = orig - eps;
        const double fMinus = computeLossDetachedRef(predMut, target, pred, sampleCount, outputDim, lp);
        predMut[i] = orig;

        const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
        updateReport(rep, i, dPred[i], num, opt);
    }

    finalizeReport(rep);
    return rep;
}

GradCheckReport checkEncodingInputGradient(const IEncoding& encoding,
                                           std::span<const float> inputs,
                                           std::span<const float> params,
                                           uint32_t sampleCount,
                                           const GradCheckOptions& opt) {
    GradCheckReport rep;
    rep.passed = true;

    const size_t outTotal = static_cast<size_t>(sampleCount) * encoding.outputDim();
    const size_t inTotal = static_cast<size_t>(sampleCount) * encoding.inputDim();
    const auto dOut = makeRandomWeights(outTotal, opt.seed);

    std::vector<float> dIn(inTotal, 0.0f);
    encoding.backward(inputs, params, dOut, {}, dIn, sampleCount);

    std::vector<float> inMut(inputs.begin(), inputs.end());
    std::vector<float> outBuf(outTotal, 0.0f);
    const float eps = opt.eps;

    const auto indices = selectIndices(dIn, opt.maxIndicesToCheck, opt.seed + 1u);
    for (size_t idx : indices) {
        const float orig = inMut[idx];
        inMut[idx] = orig + eps;
        encoding.forward(inMut, params, outBuf, sampleCount);
        const double fPlus = dotProduct(outBuf, dOut);

        inMut[idx] = orig - eps;
        encoding.forward(inMut, params, outBuf, sampleCount);
        const double fMinus = dotProduct(outBuf, dOut);
        inMut[idx] = orig;

        const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
        updateReport(rep, idx, dIn[idx], num, opt);
    }

    finalizeReport(rep);
    return rep;
}

GradCheckReport checkEncodingParamGradient(const IEncoding& encoding,
                                           std::span<const float> inputs,
                                           std::span<const float> params,
                                           uint32_t sampleCount,
                                           const GradCheckOptions& opt) {
    GradCheckReport rep;
    rep.passed = true;
    if (!encoding.hasTrainableParams()) {
        finalizeReport(rep, "encoding has no trainable parameters");
        return rep;
    }

    const size_t outTotal = static_cast<size_t>(sampleCount) * encoding.outputDim();
    const auto dOut = makeRandomWeights(outTotal, opt.seed + 7u);

    std::vector<float> dParams(params.size(), 0.0f);
    encoding.backward(inputs, params, dOut, dParams, {}, sampleCount);

    std::vector<float> pMut(params.begin(), params.end());
    std::vector<float> outBuf(outTotal, 0.0f);
    const float eps = opt.eps;

    const auto indices = selectIndices(dParams, opt.maxIndicesToCheck, opt.seed + 11u);
    for (size_t idx : indices) {
        const float orig = pMut[idx];
        pMut[idx] = orig + eps;
        encoding.forward(inputs, pMut, outBuf, sampleCount);
        const double fPlus = dotProduct(outBuf, dOut);

        pMut[idx] = orig - eps;
        encoding.forward(inputs, pMut, outBuf, sampleCount);
        const double fMinus = dotProduct(outBuf, dOut);
        pMut[idx] = orig;

        const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
        updateReport(rep, idx, dParams[idx], num, opt);
    }

    finalizeReport(rep);
    return rep;
}

GradCheckReport checkMlpWeightGradient(const CpuMlp& mlp, std::span<const float> inputs,
                                       std::span<const float> allParams, uint32_t sampleCount,
                                       uint32_t networkId, const GradCheckOptions& opt) {
    GradCheckReport rep;
    rep.passed = true;

    const size_t outTotal = static_cast<size_t>(sampleCount) * mlp.outputDim();
    const auto dOut = makeRandomWeights(outTotal, opt.seed + 19u);

    std::vector<float> outBuf(outTotal, 0.0f);
    MlpForwardCache cache;
    mlp.forwardTrain(inputs, allParams, outBuf, cache, sampleCount, networkId);

    std::vector<float> dAllParams(allParams.size(), 0.0f);
    mlp.backward(inputs, allParams, cache, dOut, dAllParams, {}, networkId);

    const size_t baseOff = static_cast<size_t>(networkId) * mlp.paramsPerNetwork();
    auto dNetSpan = std::span<const float>(dAllParams).subspan(baseOff, mlp.paramsPerNetwork());

    std::vector<float> pMut(allParams.begin(), allParams.end());
    const float eps = opt.eps;

    const auto indices = selectIndices(dNetSpan, opt.maxIndicesToCheck, opt.seed + 23u);
    for (size_t localIdx : indices) {
        const size_t globalIdx = baseOff + localIdx;
        const float orig = pMut[globalIdx];

        pMut[globalIdx] = orig + eps;
        mlp.forward(inputs, pMut, outBuf, sampleCount, networkId);
        const double fPlus = dotProduct(outBuf, dOut);

        pMut[globalIdx] = orig - eps;
        mlp.forward(inputs, pMut, outBuf, sampleCount, networkId);
        const double fMinus = dotProduct(outBuf, dOut);
        pMut[globalIdx] = orig;

        const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
        updateReport(rep, localIdx, dNetSpan[localIdx], num, opt);
    }

    finalizeReport(rep);
    return rep;
}

GradCheckReport checkMlpInputGradient(const CpuMlp& mlp, std::span<const float> inputs,
                                      std::span<const float> allParams, uint32_t sampleCount,
                                      uint32_t networkId, const GradCheckOptions& opt) {
    GradCheckReport rep;
    rep.passed = true;

    const size_t outTotal = static_cast<size_t>(sampleCount) * mlp.outputDim();
    const size_t inTotal = static_cast<size_t>(sampleCount) * mlp.inputDim();
    const auto dOut = makeRandomWeights(outTotal, opt.seed + 31u);

    std::vector<float> outBuf(outTotal, 0.0f);
    MlpForwardCache cache;
    mlp.forwardTrain(inputs, allParams, outBuf, cache, sampleCount, networkId);

    std::vector<float> dInputs(inTotal, 0.0f);
    mlp.backward(inputs, allParams, cache, dOut, {}, dInputs, networkId);

    std::vector<float> inMut(inputs.begin(), inputs.end());
    const float eps = opt.eps;

    const auto indices = selectIndices(dInputs, opt.maxIndicesToCheck, opt.seed + 37u);
    for (size_t idx : indices) {
        const float orig = inMut[idx];

        inMut[idx] = orig + eps;
        mlp.forward(inMut, allParams, outBuf, sampleCount, networkId);
        const double fPlus = dotProduct(outBuf, dOut);

        inMut[idx] = orig - eps;
        mlp.forward(inMut, allParams, outBuf, sampleCount, networkId);
        const double fMinus = dotProduct(outBuf, dOut);
        inMut[idx] = orig;

        const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
        updateReport(rep, idx, dInputs[idx], num, opt);
    }

    finalizeReport(rep);
    return rep;
}

GradCheckReport checkNetworkEndToEndGradient(const CpuNetwork& network,
                                             std::span<const float> inputs,
                                             std::span<const float> targets,
                                             uint32_t sampleCount,
                                             bool checkEncodingParams,
                                             uint32_t networkId,
                                             const GradCheckOptions& opt) {
    GradCheckReport rep;
    rep.passed = true;

    const auto& enc = network.encoding();
    const auto& mlp = network.mlp();
    const uint32_t encOut = enc.outputDim();
    const uint32_t outD = mlp.outputDim();
    const uint64_t encPerNet = enc.paramCount();
    const uint32_t mlpPerNet = mlp.paramsPerNetwork();

    std::vector<float> encoded(static_cast<size_t>(sampleCount) * encOut, 0.0f);
    std::vector<float> predRef(static_cast<size_t>(sampleCount) * outD, 0.0f);
    std::vector<float> dPred(static_cast<size_t>(sampleCount) * outD, 0.0f);

    std::span<const float> encSlice{};
    if (encPerNet > 0) {
        encSlice = std::span<const float>(network.encMasterParams())
                       .subspan(static_cast<size_t>(networkId * encPerNet),
                                static_cast<size_t>(encPerNet));
    }

    enc.forward(inputs, encSlice, encoded, sampleCount);

    MlpForwardCache cache;
    mlp.forwardTrain(encoded, network.mlpMasterParams(), predRef, cache, sampleCount, networkId);

    LossParams lp;
    lp.type = network.config().loss;
    lp.epsilon = network.config().lossEpsilon;
    lp.huberDelta = network.config().huberDelta;
    lp.lossScale = 1.0f;

    (void)computeLossAndGrad(predRef, targets, dPred, sampleCount, outD, lp);

    std::vector<float> dMlpAll(network.mlpMasterParams().size(), 0.0f);
    std::vector<float> dEncoded(checkEncodingParams ? encoded.size() : 0u, 0.0f);
    mlp.backward(encoded, network.mlpMasterParams(), cache, dPred, dMlpAll, dEncoded, networkId);

    const float eps = opt.eps;
    std::vector<float> predBuf(predRef.size(), 0.0f);

    if (!checkEncodingParams) {
        const size_t baseOff = static_cast<size_t>(networkId) * mlpPerNet;
        auto dNet = std::span<const float>(dMlpAll).subspan(baseOff, mlpPerNet);
        std::vector<float> pMut(network.mlpMasterParams().begin(), network.mlpMasterParams().end());

        const auto indices = selectIndices(dNet, opt.maxIndicesToCheck, opt.seed + 41u);
        for (size_t localIdx : indices) {
            const size_t globalIdx = baseOff + localIdx;
            const float orig = pMut[globalIdx];

            pMut[globalIdx] = orig + eps;
            mlp.forward(encoded, pMut, predBuf, sampleCount, networkId);
            const double fPlus = computeLossDetachedRef(predBuf, targets, predRef, sampleCount, outD, lp);

            pMut[globalIdx] = orig - eps;
            mlp.forward(encoded, pMut, predBuf, sampleCount, networkId);
            const double fMinus = computeLossDetachedRef(predBuf, targets, predRef, sampleCount, outD, lp);
            pMut[globalIdx] = orig;

            const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
            updateReport(rep, localIdx, dNet[localIdx], num, opt);
        }
    } else if (encPerNet > 0) {
        std::vector<float> dEnc(static_cast<size_t>(encPerNet), 0.0f);
        enc.backward(inputs, encSlice, dEncoded, dEnc, {}, sampleCount);

        std::vector<float> encMut(encSlice.begin(), encSlice.end());
        std::vector<float> encBuf(encoded.size(), 0.0f);

        const auto indices = selectIndices(dEnc, opt.maxIndicesToCheck, opt.seed + 43u);
        for (size_t idx : indices) {
            const float orig = encMut[idx];

            encMut[idx] = orig + eps;
            enc.forward(inputs, encMut, encBuf, sampleCount);
            mlp.forward(encBuf, network.mlpMasterParams(), predBuf, sampleCount, networkId);
            const double fPlus = computeLossDetachedRef(predBuf, targets, predRef, sampleCount, outD, lp);

            encMut[idx] = orig - eps;
            enc.forward(inputs, encMut, encBuf, sampleCount);
            mlp.forward(encBuf, network.mlpMasterParams(), predBuf, sampleCount, networkId);
            const double fMinus = computeLossDetachedRef(predBuf, targets, predRef, sampleCount, outD, lp);
            encMut[idx] = orig;

            const double num = (fPlus - fMinus) / (2.0 * static_cast<double>(eps));
            updateReport(rep, idx, dEnc[idx], num, opt);
        }
    }

    finalizeReport(rep, (checkEncodingParams && encPerNet == 0)
                            ? "checkEncodingParams requested but the encoding has no trainable parameters"
                            : nullptr);
    return rep;
}

} // namespace cynnl
