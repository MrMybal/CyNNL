// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/mlp.hpp"
#include "cynnl/core/numerics.hpp"
#include "cynnl/core/qat.hpp"

#include "portable_math.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define CYNNL_LANE4_SSE2 1
#elif (defined(__ARM_NEON) && defined(__aarch64__)) || defined(_M_ARM64)
#include <arm_neon.h>
#define CYNNL_LANE4_NEON 1
#endif

namespace cynnl {

namespace {

// Four float lanes. Only instructions every x64 / ARM64 processor has: no compiler option of its
// own, no run-time detection, and never a fused multiply-add, so every variant gives the same bits.
#if defined(CYNNL_LANE4_SSE2)
struct Lane4 {
    __m128 v = _mm_setzero_ps();
    static Lane4 load(const float* p) noexcept { return {_mm_loadu_ps(p)}; }
    void store(float* p) const noexcept { _mm_storeu_ps(p, v); }
    void addProduct(Lane4 a, Lane4 b) noexcept { v = _mm_add_ps(v, _mm_mul_ps(a.v, b.v)); }
};
#elif defined(CYNNL_LANE4_NEON)
struct Lane4 {
    float32x4_t v = vdupq_n_f32(0.0f);
    static Lane4 load(const float* p) noexcept { return {vld1q_f32(p)}; }
    void store(float* p) const noexcept { vst1q_f32(p, v); }
    void addProduct(Lane4 a, Lane4 b) noexcept { v = vaddq_f32(v, vmulq_f32(a.v, b.v)); }
};
#else
struct Lane4 {
    float v[4] = {};
    static Lane4 load(const float* p) noexcept { return {{p[0], p[1], p[2], p[3]}}; }
    void store(float* p) const noexcept { std::memcpy(p, v, sizeof(v)); }
    void addProduct(Lane4 a, Lane4 b) noexcept {
        for (int k = 0; k < 4; ++k) {
            v[k] += a.v[k] * b.v[k];
        }
    }
};
#endif

// End of a row: the last cols % 8 products, then the lanes in their fixed order.
inline float finishRow(Lane4 lo, Lane4 hi, const float* row, const float* x, uint32_t i, uint32_t cols) noexcept {
    float lane[8];
    lo.store(lane);
    hi.store(lane + 4);
    for (uint32_t k = 0; i < cols; ++i, ++k) {
        lane[k] += row[i] * x[i];
    }
    return ((lane[0] + lane[4]) + (lane[2] + lane[6])) + ((lane[1] + lane[5]) + (lane[3] + lane[7]));
}

// y[o] = bias[o] + sum_i w[o * cols + i] * x[i] (bias == nullptr: no bias). y must not alias x.
//
// Order of the sum, part of the CPU reference (the same bits on every machine):
//     lane[i % 8] += w[i] * x[i]   for i = 0 .. cols - 1, from 0
//     sum = ((lane0 + lane4) + (lane2 + lane6)) + ((lane1 + lane5) + (lane3 + lane7))
//     y   = bias + sum
void matVec(const float* w, const float* bias, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
    const uint32_t cols8 = cols & ~7u;
    uint32_t o = 0;
    // Four rows at once: enough independent sums to fill the adders.
    for (; o + 4u <= rows; o += 4u) {
        const float* w0 = w + static_cast<size_t>(o) * cols;
        const float* w1 = w0 + cols;
        const float* w2 = w1 + cols;
        const float* w3 = w2 + cols;
        Lane4 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
        for (uint32_t i = 0; i < cols8; i += 8u) {
            const Lane4 xLo = Lane4::load(x + i);
            const Lane4 xHi = Lane4::load(x + i + 4u);
            lo0.addProduct(Lane4::load(w0 + i), xLo);
            hi0.addProduct(Lane4::load(w0 + i + 4u), xHi);
            lo1.addProduct(Lane4::load(w1 + i), xLo);
            hi1.addProduct(Lane4::load(w1 + i + 4u), xHi);
            lo2.addProduct(Lane4::load(w2 + i), xLo);
            hi2.addProduct(Lane4::load(w2 + i + 4u), xHi);
            lo3.addProduct(Lane4::load(w3 + i), xLo);
            hi3.addProduct(Lane4::load(w3 + i + 4u), xHi);
        }
        y[o] = finishRow(lo0, hi0, w0, x, cols8, cols);
        y[o + 1u] = finishRow(lo1, hi1, w1, x, cols8, cols);
        y[o + 2u] = finishRow(lo2, hi2, w2, x, cols8, cols);
        y[o + 3u] = finishRow(lo3, hi3, w3, x, cols8, cols);
    }
    for (; o < rows; ++o) {
        const float* row = w + static_cast<size_t>(o) * cols;
        Lane4 lo, hi;
        for (uint32_t i = 0; i < cols8; i += 8u) {
            lo.addProduct(Lane4::load(row + i), Lane4::load(x + i));
            hi.addProduct(Lane4::load(row + i + 4u), Lane4::load(x + i + 4u));
        }
        y[o] = finishRow(lo, hi, row, x, cols8, cols);
    }
    if (bias != nullptr) {
        for (uint32_t r = 0; r < rows; ++r) {
            y[r] = bias[r] + y[r];
        }
    }
}

inline float sigmoidf(float x) noexcept {
    if (x >= 0.0f) {
        const float z = detail::portableExp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = detail::portableExp(x);
    return z / (1.0f + z);
}

// NaN -> 0, round half away from zero, clamp to [-127, 127] (see quantizeToInt8)
inline int8_t clampInt8(float v) noexcept {
    return quantizeToInt8(v);
}

// Per-output-channel symmetric INT8 fake quantization for a weight matrix [outD, inD] (qat.hpp)
void fakeQuantizeWeights(const float* srcW, float* dstW, uint32_t outD, uint32_t inD) {
    for (uint32_t o = 0; o < outD; ++o) {
        const size_t off = static_cast<size_t>(o) * inD;
        (void)fakeQuantizeWeightsRow({srcW + off, inD}, {dstW + off, inD});
    }
}

inline void fakeQuantizeActivationsRaw(const float* src, float* dst, uint32_t dim) noexcept {
    (void)fakeQuantizeActivations({src, dim}, {dst, dim});
}

} // namespace

// ===========================================================================
// Activations
// ===========================================================================
float activateForward(Activation act, float x,
                      float leakyAlpha, float softplusBeta, float safeExpMaxLog) noexcept {
    switch (act) {
    case Activation::None:
        return x;
    case Activation::ReLU:
        return x > 0.0f ? x : 0.0f;
    case Activation::LeakyReLU:
        return x > 0.0f ? x : leakyAlpha * x;
    case Activation::HardSwish:
        if (x <= -3.0f) return 0.0f;
        if (x >= 3.0f) return x;
        return x * (x + 3.0f) * (1.0f / 6.0f);
    case Activation::SiLU:
        return x * sigmoidf(x);
    case Activation::Sigmoid:
        return sigmoidf(x);
    case Activation::Softplus: {
        const float bx = softplusBeta * x;
        if (bx > 20.0f) return x;
        if (bx < -20.0f) return detail::portableExp(bx) / softplusBeta;
        return detail::portableLog1pExp(bx) / softplusBeta;
    }
    case Activation::SafeExp: {
        const float clamped = std::clamp(x, -10.0f, safeExpMaxLog);
        return detail::portableExp(clamped);
    }
    }
    return x;
}

float activateBackward(Activation act, float preAct, float dOut,
                       float leakyAlpha, float softplusBeta, float safeExpMaxLog) noexcept {
    switch (act) {
    case Activation::None:
        return dOut;
    case Activation::ReLU:
        return (preAct > 0.0f) ? dOut : 0.0f;
    case Activation::LeakyReLU:
        return (preAct > 0.0f) ? dOut : (leakyAlpha * dOut);
    case Activation::HardSwish:
        if (preAct <= -3.0f) return 0.0f;
        if (preAct >= 3.0f) return dOut;
        return dOut * ((2.0f * preAct + 3.0f) * (1.0f / 6.0f));
    case Activation::SiLU: {
        const float s = sigmoidf(preAct);
        return dOut * (s * (1.0f + preAct * (1.0f - s)));
    }
    case Activation::Sigmoid: {
        const float s = sigmoidf(preAct);
        return dOut * (s * (1.0f - s));
    }
    case Activation::Softplus:
        return dOut * sigmoidf(softplusBeta * preAct);
    case Activation::SafeExp:
        if (preAct <= -10.0f || preAct >= safeExpMaxLog) {
            return 0.0f;
        }
        return dOut * detail::portableExp(preAct);
    }
    return dOut;
}

namespace {

// post[i] = activateForward(pre[i]): the activations without a branch per value vectorize.
// pre and post may be the same row.
void activateRow(const MlpConfig& cfg, Activation act, const float* pre, float* post, uint32_t n) noexcept {
    switch (act) {
    case Activation::None:
        if (post != pre) {
            std::memcpy(post, pre, n * sizeof(float));
        }
        return;
    case Activation::ReLU:
        for (uint32_t i = 0; i < n; ++i) {
            post[i] = pre[i] > 0.0f ? pre[i] : 0.0f;
        }
        return;
    default:
        for (uint32_t i = 0; i < n; ++i) {
            post[i] = activateForward(act, pre[i], cfg.leakyReluAlpha, cfg.softplusBeta, cfg.safeExpMaxLog);
        }
        return;
    }
}

} // namespace

// ===========================================================================
// CpuMlp
// ===========================================================================
Result<CpuMlp> CpuMlp::create(uint32_t inputDim, const MlpConfig& cfg, uint32_t networkCount) {
    if (inputDim == 0u || inputDim > kMaxEncodedDim) {
        return Status::error(StatusCode::InvalidArgument, "CpuMlp inputDim must be in [1, 128]");
    }
    if (auto st = validateMlpConfig(cfg); !st.ok()) {
        return st;
    }
    if (networkCount == 0u || networkCount > kMaxNetworkCount) {
        return Status::error(StatusCode::InvalidArgument, "CpuMlp networkCount must be in [1, 4096]");
    }

    CpuMlp mlp;
    mlp.inputDim_ = inputDim;
    mlp.networkCount_ = networkCount;
    mlp.cfg_ = cfg;

    const uint32_t totalLayers = cfg.hiddenLayers + 1u;
    mlp.layers_.resize(totalLayers);

    uint32_t offset = 0;
    for (uint32_t l = 0; l < totalLayers; ++l) {
        const uint32_t inD = (l == 0u) ? inputDim : cfg.hiddenWidth;
        const uint32_t outD = (l + 1u == totalLayers) ? cfg.outputDim : cfg.hiddenWidth;
        const Activation act = (l + 1u == totalLayers) ? cfg.outputActivation : cfg.hiddenActivation;

        MlpLayerLayout layout;
        layout.inDim = inD;
        layout.outDim = outD;
        layout.weightOffset = offset;
        offset += outD * inD;

        if (cfg.useBias) {
            layout.biasOffset = offset;
            offset += outD;
        } else {
            layout.biasOffset = 0u;
        }
        layout.activation = act;
        mlp.layers_[l] = layout;
    }

    mlp.paramsPerNetwork_ = offset;
    mlp.weightMask_.assign(offset, 0u);
    for (const auto& lay : mlp.layers_) {
        const uint32_t wCount = lay.outDim * lay.inDim;
        std::memset(mlp.weightMask_.data() + lay.weightOffset, 1, wCount);
    }

    return mlp;
}

void CpuMlp::initParams(std::span<float> allParams, uint64_t seed) const {
    Rng rng(seed);
    for (uint32_t net = 0; net < networkCount_; ++net) {
        float* base = allParams.data() + static_cast<size_t>(net) * paramsPerNetwork_;
        for (const auto& lay : layers_) {
            const bool isReluLike = (lay.activation == Activation::ReLU ||
                                     lay.activation == Activation::LeakyReLU ||
                                     lay.activation == Activation::SiLU ||
                                     lay.activation == Activation::HardSwish);
            const float limit = isReluLike
                ? std::sqrt(6.0f / static_cast<float>(lay.inDim))
                : std::sqrt(6.0f / static_cast<float>(lay.inDim + lay.outDim));

            float* w = base + lay.weightOffset;
            const uint32_t wCount = lay.outDim * lay.inDim;
            for (uint32_t i = 0; i < wCount; ++i) {
                w[i] = rng.nextUniform(-limit, limit);
            }
            // Output layer: optional extra scale (same RNG sequence; 1.0 is bit-identical to 0.2)
            if (&lay == &layers_.back() && cfg_.outputLayerInitScale != 1.0f) {
                for (uint32_t i = 0; i < wCount; ++i) {
                    w[i] *= cfg_.outputLayerInitScale;
                }
            }
            if (cfg_.useBias) {
                float* b = base + lay.biasOffset;
                std::memset(b, 0, lay.outDim * sizeof(float));
            }
        }
    }
}

void CpuMlp::quantizeInt8(std::span<const float> allParams, QuantizedMlpWeights& dst) const {
    uint32_t wPerNet = 0;
    uint32_t sPerNet = 0;
    uint32_t bPerNet = 0;
    for (const auto& lay : layers_) {
        wPerNet += lay.outDim * lay.inDim;
        sPerNet += lay.outDim;
        if (cfg_.useBias) {
            bPerNet += lay.outDim;
        }
    }

    dst.weightsPerNetwork = wPerNet;
    dst.scalesPerNetwork = sPerNet;
    dst.biasesPerNetwork = bPerNet;
    dst.weights.resize(static_cast<size_t>(wPerNet) * networkCount_);
    dst.scales.resize(static_cast<size_t>(sPerNet) * networkCount_);
    dst.biases.resize(static_cast<size_t>(bPerNet) * networkCount_);

    for (uint32_t net = 0; net < networkCount_; ++net) {
        quantizeNetworkSlice(allParams.data() + static_cast<size_t>(net) * paramsPerNetwork_, dst, net);
    }
}

void CpuMlp::quantizeInt8Network(std::span<const float> allParams, QuantizedMlpWeights& dst,
                                 uint32_t networkId) const {
    uint32_t wPerNet = 0;
    uint32_t sPerNet = 0;
    uint32_t bPerNet = 0;
    for (const auto& lay : layers_) {
        wPerNet += lay.outDim * lay.inDim;
        sPerNet += lay.outDim;
        bPerNet += cfg_.useBias ? lay.outDim : 0u;
    }
    const bool laidOut = dst.weightsPerNetwork == wPerNet && dst.scalesPerNetwork == sPerNet &&
                         dst.biasesPerNetwork == bPerNet &&
                         dst.weights.size() == static_cast<size_t>(wPerNet) * networkCount_ &&
                         dst.scales.size() == static_cast<size_t>(sPerNet) * networkCount_ &&
                         dst.biases.size() == static_cast<size_t>(bPerNet) * networkCount_;
    if (!laidOut) {
        quantizeInt8(allParams, dst);
        return;
    }
    assert(networkId < networkCount_);
    quantizeNetworkSlice(allParams.data() + static_cast<size_t>(networkId) * paramsPerNetwork_, dst, networkId);
}

void CpuMlp::quantizeNetworkSlice(const float* srcBase, QuantizedMlpWeights& dst, uint32_t net) const noexcept {
    int8_t* wDst = dst.weights.data() + static_cast<size_t>(net) * dst.weightsPerNetwork;
    float* sDst = dst.scales.data() + static_cast<size_t>(net) * dst.scalesPerNetwork;
    float* bDst = cfg_.useBias ? (dst.biases.data() + static_cast<size_t>(net) * dst.biasesPerNetwork) : nullptr;

    uint32_t wOff = 0;
    uint32_t sOff = 0;
    uint32_t bOff = 0;
    for (const auto& lay : layers_) {
        const float* wSrc = srcBase + lay.weightOffset;
        for (uint32_t o = 0; o < lay.outDim; ++o) {
            const float* row = wSrc + static_cast<size_t>(o) * lay.inDim;
            float maxAbs = 0.0f;
            for (uint32_t i = 0; i < lay.inDim; ++i) {
                maxAbs = std::max(maxAbs, std::fabs(row[i]));
            }
            const float scale = int8SymmetricScale(maxAbs);
            const float invScale = 1.0f / scale;
            sDst[sOff + o] = scale;

            int8_t* qRow = wDst + wOff + static_cast<size_t>(o) * lay.inDim;
            for (uint32_t i = 0; i < lay.inDim; ++i) {
                qRow[i] = clampInt8(row[i] * invScale);
            }
        }
        wOff += lay.outDim * lay.inDim;
        sOff += lay.outDim;

        if (cfg_.useBias) {
            std::memcpy(bDst + bOff, srcBase + lay.biasOffset, lay.outDim * sizeof(float));
            bOff += lay.outDim;
        }
    }
}

void CpuMlp::roundParamsToFp16(std::span<const float> netParams, std::span<float> dst) const noexcept {
    const size_t n = std::min(netParams.size(), dst.size());
    for (size_t i = 0; i < n; ++i) {
        dst[i] = roundToFp16(netParams[i]);
    }
}

void CpuMlp::forward(std::span<const float> inputs,
                     std::span<const float> allParams,
                     std::span<float> outputs,
                     uint32_t sampleCount,
                     uint32_t networkId,
                     CpuPrecisionMode mode,
                     const QuantizedMlpWeights* quantizedWeights) const {
    if (sampleCount == 0u) {
        return;
    }
    assert(networkId < networkCount_);

    QuantizedMlpWeights localQuant;
    const QuantizedMlpWeights* qPtr = quantizedWeights;
    if (mode == CpuPrecisionMode::Int8Dp4aEmulated && qPtr == nullptr) {
        quantizeInt8(allParams, localQuant);
        qPtr = &localQuant;
    }

    auto netParams = allParams.subspan(static_cast<size_t>(networkId) * paramsPerNetwork_, paramsPerNetwork_);
    std::vector<float> rounded;
    if (mode == CpuPrecisionMode::Fp16Emulated) {
        // FP16-rounded weights computed once per call (not per weight per sample)
        rounded.resize(paramsPerNetwork_);
        roundParamsToFp16(netParams, rounded);
        netParams = rounded;
    }
    forwardNetwork(inputs, netParams, outputs, sampleCount, mode, qPtr, networkId);
}

void CpuMlp::forwardNetwork(std::span<const float> inputs,
                            std::span<const float> netParamSpan,
                            std::span<float> outputs,
                            uint32_t sampleCount,
                            CpuPrecisionMode mode,
                            const QuantizedMlpWeights* qPtr,
                            uint32_t networkId) const {
    if (sampleCount == 0u) {
        return;
    }
    assert(netParamSpan.size() >= paramsPerNetwork_);
    assert(mode != CpuPrecisionMode::Int8Dp4aEmulated || qPtr != nullptr);
    assert(inputs.size() >= static_cast<size_t>(sampleCount) * inputDim_);
    assert(outputs.size() >= static_cast<size_t>(sampleCount) * cfg_.outputDim);

    const float* netParams = netParamSpan.data();
    const size_t numLayers = layers_.size();

    parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
        // Every dimension is <= kMaxLayerDim (validated in create): no heap allocation.
        float bufA[kMaxLayerDim];
        float bufB[kMaxLayerDim];
        int8_t qAct[kMaxLayerDim];

        for (uint32_t s = begin; s < end; ++s) {
            const float* curIn = inputs.data() + static_cast<size_t>(s) * inputDim_;

            if (mode == CpuPrecisionMode::Fp16Emulated) {
                for (uint32_t i = 0; i < inputDim_; ++i) {
                    bufA[i] = roundToFp16(curIn[i]);
                }
                curIn = bufA;
            }

            uint32_t qWOff = 0;
            uint32_t qSOff = 0;
            uint32_t qBOff = 0;

            for (size_t l = 0; l < numLayers; ++l) {
                const auto& lay = layers_[l];
                const bool isLast = (l + 1u == numLayers);
                float* curOut = isLast
                    ? (outputs.data() + static_cast<size_t>(s) * cfg_.outputDim)
                    : ((curIn == bufA) ? bufB : bufA);

                if (mode == CpuPrecisionMode::Int8Dp4aEmulated) {
                    const int8_t* wBase = qPtr->weights.data() +
                        static_cast<size_t>(networkId) * qPtr->weightsPerNetwork + qWOff;
                    const float* sBase = qPtr->scales.data() +
                        static_cast<size_t>(networkId) * qPtr->scalesPerNetwork + qSOff;
                    const float* bBase = cfg_.useBias
                        ? (qPtr->biases.data() + static_cast<size_t>(networkId) * qPtr->biasesPerNetwork + qBOff)
                        : nullptr;

                    // Quantize activation vector to INT8 symmetric
                    float maxAct = 0.0f;
                    for (uint32_t i = 0; i < lay.inDim; ++i) {
                        maxAct = std::max(maxAct, std::fabs(curIn[i]));
                    }
                    const float actScale = int8SymmetricScale(maxAct);
                    const float invActScale = 1.0f / actScale;
                    for (uint32_t i = 0; i < lay.inDim; ++i) {
                        qAct[i] = clampInt8(curIn[i] * invActScale);
                    }

                    for (uint32_t o = 0; o < lay.outDim; ++o) {
                        const int8_t* wRow = wBase + static_cast<size_t>(o) * lay.inDim;
                        int32_t acc = 0;
                        for (uint32_t i = 0; i < lay.inDim; ++i) {
                            acc += static_cast<int32_t>(wRow[i]) * static_cast<int32_t>(qAct[i]);
                        }
                        float val = static_cast<float>(acc) * (sBase[o] * actScale);
                        if (bBase) {
                            val += bBase[o];
                        }
                        curOut[o] = activateForward(lay.activation, val,
                                                    cfg_.leakyReluAlpha, cfg_.softplusBeta, cfg_.safeExpMaxLog);
                    }

                    qWOff += lay.outDim * lay.inDim;
                    qSOff += lay.outDim;
                    if (cfg_.useBias) {
                        qBOff += lay.outDim;
                    }
                } else if (mode == CpuPrecisionMode::Fp16Emulated) {
                    // netParams are already FP16-rounded (roundToFp16 is idempotent)
                    const float* wBase = netParams + lay.weightOffset;
                    const float* bBase = cfg_.useBias ? (netParams + lay.biasOffset) : nullptr;
                    matVec(wBase, bBase, curIn, curOut, lay.outDim, lay.inDim);
                    for (uint32_t o = 0; o < lay.outDim; ++o) {
                        const float pre = roundToFp16(curOut[o]);
                        const float post = activateForward(lay.activation, pre,
                                                           cfg_.leakyReluAlpha, cfg_.softplusBeta, cfg_.safeExpMaxLog);
                        curOut[o] = isLast ? post : roundToFp16(post);
                    }
                } else {
                    const float* wBase = netParams + lay.weightOffset;
                    const float* bBase = cfg_.useBias ? (netParams + lay.biasOffset) : nullptr;
                    matVec(wBase, bBase, curIn, curOut, lay.outDim, lay.inDim);
                    activateRow(cfg_, lay.activation, curOut, curOut, lay.outDim);
                }

                curIn = curOut;
            }
        }
    });
}

void CpuMlp::forwardTrain(std::span<const float> inputs,
                          std::span<const float> allParams,
                          std::span<float> outputs,
                          MlpForwardCache& cache,
                          uint32_t sampleCount,
                          uint32_t networkId,
                          const QatConfig& qat) const {
    const size_t numLayers = layers_.size();
    cache.sampleCount = sampleCount;
    cache.preActs.resize(numLayers);
    cache.postActs.resize(numLayers);
    for (size_t l = 0; l < numLayers; ++l) {
        cache.preActs[l].resize(static_cast<size_t>(sampleCount) * layers_[l].outDim);
        cache.postActs[l].resize(static_cast<size_t>(sampleCount) * layers_[l].outDim);
    }

    const float* netParams = allParams.data() + static_cast<size_t>(networkId) * paramsPerNetwork_;

    // Fake-quantized layer weights (QAT), cached for backward
    auto& qatWeights = cache.qatWeights;
    cache.qatNetworkId = ~0u;
    if (qat.enabled) {
        qatWeights.resize(numLayers);
        for (size_t l = 0; l < numLayers; ++l) {
            const auto& lay = layers_[l];
            qatWeights[l].resize(static_cast<size_t>(lay.outDim) * lay.inDim);
            fakeQuantizeWeights(netParams + lay.weightOffset, qatWeights[l].data(), lay.outDim, lay.inDim);
        }
        cache.qatNetworkId = networkId;
    }

    parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
        float qActBuf[kMaxLayerDim];

        for (uint32_t s = begin; s < end; ++s) {
            const float* curIn = inputs.data() + static_cast<size_t>(s) * inputDim_;

            for (size_t l = 0; l < numLayers; ++l) {
                const auto& lay = layers_[l];
                const float* wBase = qat.enabled ? qatWeights[l].data() : (netParams + lay.weightOffset);
                const float* bBase = cfg_.useBias ? (netParams + lay.biasOffset) : nullptr;

                const float* layerIn = curIn;
                if (qat.enabled && qat.quantizeHiddenActivations) {
                    fakeQuantizeActivationsRaw(curIn, qActBuf, lay.inDim);
                    layerIn = qActBuf;
                }

                float* pre = cache.preActs[l].data() + static_cast<size_t>(s) * lay.outDim;
                float* post = cache.postActs[l].data() + static_cast<size_t>(s) * lay.outDim;

                matVec(wBase, bBase, layerIn, pre, lay.outDim, lay.inDim);
                activateRow(cfg_, lay.activation, pre, post, lay.outDim);
                curIn = post;
            }

            std::memcpy(outputs.data() + static_cast<size_t>(s) * cfg_.outputDim,
                        cache.postActs.back().data() + static_cast<size_t>(s) * cfg_.outputDim,
                        cfg_.outputDim * sizeof(float));
        }
    });
}

void CpuMlp::backward(std::span<const float> inputs,
                      std::span<const float> allParams,
                      const MlpForwardCache& cache,
                      std::span<const float> dOutputs,
                      std::span<float> dAllParams,
                      std::span<float> dInputs,
                      uint32_t networkId,
                      const QatConfig& qat) const {
    std::span<float> dNet{};
    if (!dAllParams.empty()) {
        dNet = dAllParams.subspan(static_cast<size_t>(networkId) * paramsPerNetwork_, paramsPerNetwork_);
    }
    backwardNetwork(inputs, allParams, cache, dOutputs, dNet, dInputs, networkId, qat);
}

void CpuMlp::backwardNetwork(std::span<const float> inputs,
                             std::span<const float> allParams,
                             const MlpForwardCache& cache,
                             std::span<const float> dOutputs,
                             std::span<float> dNetParams,
                             std::span<float> dInputs,
                             uint32_t networkId,
                             const QatConfig& qat) const {
    const uint32_t sampleCount = cache.sampleCount;
    if (sampleCount == 0u) {
        return;
    }

    const size_t numLayers = layers_.size();
    const float* netParams = allParams.data() + static_cast<size_t>(networkId) * paramsPerNetwork_;
    const bool needParams = !dNetParams.empty();
    assert(!needParams || dNetParams.size() >= paramsPerNetwork_);
    const bool needInputs = !dInputs.empty();

    // Fake-quantized weights: reuse forwardTrain's when they belong to this network
    std::vector<std::vector<float>> localQat;
    const std::vector<std::vector<float>>* qatWeightsPtr = &cache.qatWeights;
    if (qat.enabled && (cache.qatNetworkId != networkId || cache.qatWeights.size() != numLayers)) {
        localQat.resize(numLayers);
        for (size_t l = 0; l < numLayers; ++l) {
            const auto& lay = layers_[l];
            localQat[l].resize(static_cast<size_t>(lay.outDim) * lay.inDim);
            fakeQuantizeWeights(netParams + lay.weightOffset, localQat[l].data(), lay.outDim, lay.inDim);
        }
        qatWeightsPtr = &localQat;
    }
    const auto& qatWeights = *qatWeightsPtr;

    // Per-worker gradient buffers are allocated for the chunks actually used by this call.
    const uint32_t workers = parallelWorkerCount(sampleCount);
    std::vector<std::vector<float>> localDParams;
    if (needParams && workers > 1u) {
        localDParams.resize(workers);
        for (auto& buf : localDParams) {
            buf.assign(paramsPerNetwork_, 0.0f);
        }
    }

    float* globalDNet = needParams ? dNetParams.data() : nullptr;

    const uint32_t usedWorkers = parallelForWorkers(sampleCount, workers, [&](uint32_t begin, uint32_t end, uint32_t workerId) {
        float gradA[kMaxLayerDim];
        float gradB[kMaxLayerDim];
        float dPre[kMaxLayerDim];
        float qActBuf[kMaxLayerDim];

        float* dNet = nullptr;
        if (needParams) {
            dNet = (workers > 1u) ? localDParams[workerId].data() : globalDNet;
        }

        for (uint32_t s = begin; s < end; ++s) {
            const float* curDOut = dOutputs.data() + static_cast<size_t>(s) * cfg_.outputDim;
            float* curGradBuf = gradA;
            float* nextGradBuf = gradB;

            for (size_t rev = 0; rev < numLayers; ++rev) {
                const size_t l = numLayers - 1u - rev;
                const auto& lay = layers_[l];

                const float* pre = cache.preActs[l].data() + static_cast<size_t>(s) * lay.outDim;
                for (uint32_t o = 0; o < lay.outDim; ++o) {
                    dPre[o] = activateBackward(lay.activation, pre[o], curDOut[o],
                                               cfg_.leakyReluAlpha, cfg_.softplusBeta, cfg_.safeExpMaxLog);
                }

                const float* layerIn = (l == 0u)
                    ? (inputs.data() + static_cast<size_t>(s) * inputDim_)
                    : (cache.postActs[l - 1u].data() + static_cast<size_t>(s) * lay.inDim);

                if (qat.enabled && qat.quantizeHiddenActivations) {
                    fakeQuantizeActivationsRaw(layerIn, qActBuf, lay.inDim);
                    layerIn = qActBuf;
                }

                if (needParams) {
                    float* dW = dNet + lay.weightOffset;
                    for (uint32_t o = 0; o < lay.outDim; ++o) {
                        const float g = dPre[o];
                        float* dWRow = dW + static_cast<size_t>(o) * lay.inDim;
                        for (uint32_t i = 0; i < lay.inDim; ++i) {
                            dWRow[i] += g * layerIn[i];
                        }
                    }
                    if (cfg_.useBias) {
                        float* dB = dNet + lay.biasOffset;
                        for (uint32_t o = 0; o < lay.outDim; ++o) {
                            dB[o] += dPre[o];
                        }
                    }
                }

                const bool computeDIn = (l > 0u) || needInputs;
                if (computeDIn) {
                    float* dstDIn = (l == 0u)
                        ? (dInputs.data() + static_cast<size_t>(s) * inputDim_)
                        : nextGradBuf;

                    const float* wBase = qat.enabled ? qatWeights[l].data() : (netParams + lay.weightOffset);
                    std::memset(dstDIn, 0, lay.inDim * sizeof(float));
                    for (uint32_t o = 0; o < lay.outDim; ++o) {
                        const float g = dPre[o];
                        const float* wRow = wBase + static_cast<size_t>(o) * lay.inDim;
                        for (uint32_t i = 0; i < lay.inDim; ++i) {
                            dstDIn[i] += g * wRow[i];
                        }
                    }
                    curDOut = dstDIn;
                    std::swap(curGradBuf, nextGradBuf);
                }
            }
        }
    });

    if (needParams && workers > 1u) {
        // Ordered (deterministic) reduction over the chunks that ran
        for (uint32_t w = 0; w < usedWorkers; ++w) {
            const auto& buf = localDParams[w];
            for (uint32_t i = 0; i < paramsPerNetwork_; ++i) {
                globalDNet[i] += buf[i];
            }
        }
    }
}

} // namespace cynnl
