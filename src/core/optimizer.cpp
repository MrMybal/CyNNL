// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/optimizer.hpp"

#include "lane4.hpp"
#include "parallel_ranges.hpp"
#include "portable_math.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>

namespace cynnl {

namespace {

using detail::Lane4;

// Moments below the smallest normal float become zero. Without this, the moments of a parameter
// that receives no more gradient (grid cells no sample touches) end on a subnormal number that
// 0.9 * m rounds back to itself: they would stay there for good, and processors handle such
// numbers many times slower than the others. The parameters do not see the difference.
float flushTiny(float x) noexcept {
    return std::fabs(x) < std::numeric_limits<float>::min() ? 0.0f : x;
}

// Weight decay of an update: none, on every parameter (mask == nullptr) or where mask != 0.
struct Decay {
    bool enabled = false;
    const uint8_t* mask = nullptr;
    [[nodiscard]] bool at(size_t i) const noexcept { return enabled && (mask == nullptr || mask[i] != 0u); }
};

void sgdRange(float* __restrict p, const float* __restrict g, float* __restrict m, size_t begin, size_t end,
              float invLossScale, float wd, float mu, float learningRate, Decay decay) noexcept {
    for (size_t i = begin; i < end; ++i) {
        float grad = std::clamp(g[i] * invLossScale, -kMaxGradient, kMaxGradient);
        if (decay.at(i)) {
            grad += wd * p[i];
        }
        const float velocity = flushTiny(mu * m[i] + grad);
        m[i] = velocity;
        p[i] -= learningRate * velocity;
    }
}

struct AdamConstants {
    float invLossScale, beta1, beta2, epsilon, invBc1, invBc2, learningRate, decayFactor;
};

// Four parameters of an Adam step; factor: decayFactor, or 1 where the weights do not decay.
struct AdamStep4 {
    explicit AdamStep4(const AdamConstants& c) noexcept
        : invLossScale(Lane4::all(c.invLossScale)), beta1(Lane4::all(c.beta1)), beta2(Lane4::all(c.beta2)),
          oneMinusBeta1(Lane4::all(1.0f - c.beta1)), oneMinusBeta2(Lane4::all(1.0f - c.beta2)),
          epsilon(Lane4::all(c.epsilon)), invBc1(Lane4::all(c.invBc1)), invBc2(Lane4::all(c.invBc2)),
          learningRate(Lane4::all(c.learningRate)) {}

    void operator()(float* p, const float* g, float* m, float* v, Lane4 factor) const noexcept {
        const Lane4 grad = clampAbs(Lane4::load(g) * invLossScale, maxGradient);
        Lane4 mNew = beta1 * Lane4::load(m) + oneMinusBeta1 * grad;
        Lane4 vNew = beta2 * Lane4::load(v) + oneMinusBeta2 * (grad * grad);
        // Tiny moments become zero, except a tiny v next to a live m: the update divides by it.
        const Lane4 live = normalBits(mNew);
        mNew = mNew & live;
        vNew = vNew & (live | normalBits(vNew));
        mNew.store(m);
        vNew.store(v);
        const Lane4 update = learningRate * ((mNew * invBc1) / (sqrt(vNew * invBc2) + epsilon));
        (Lane4::load(p) * factor - update).store(p);
    }

    Lane4 invLossScale, beta1, beta2, oneMinusBeta1, oneMinusBeta2, epsilon, invBc1, invBc2, learningRate;
    Lane4 maxGradient = Lane4::all(kMaxGradient);
};

void adamRange(float* __restrict p, const float* __restrict g, float* __restrict m, float* __restrict v,
               size_t begin, size_t end, const AdamConstants& c, Decay decay) noexcept {
    const AdamStep4 step(c);
    const auto factorAt = [&](size_t i, size_t count) {
        float f[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        for (size_t k = 0; k < count; ++k) {
            f[k] = decay.at(i + k) ? c.decayFactor : 1.0f;
        }
        return Lane4::load(f);
    };
    const Lane4 sameFactor = Lane4::all(decay.enabled ? c.decayFactor : 1.0f);
    const bool perParameter = decay.enabled && decay.mask != nullptr;

    size_t i = begin;
    for (; i + 4u <= end; i += 4u) {
        step(p + i, g + i, m + i, v + i, perParameter ? factorAt(i, 4u) : sameFactor);
    }
    if (const size_t rest = end - i; rest != 0u) {
        float p4[4] = {}, g4[4] = {}, m4[4] = {}, v4[4] = {};
        std::copy_n(p + i, rest, p4);
        std::copy_n(g + i, rest, g4);
        std::copy_n(m + i, rest, m4);
        std::copy_n(v + i, rest, v4);
        step(p4, g4, m4, v4, factorAt(i, rest));
        std::copy_n(p4, rest, p + i);
        std::copy_n(m4, rest, m + i);
        std::copy_n(v4, rest, v + i);
    }
}

void emaRange(float* __restrict ema, const float* __restrict master, size_t begin, size_t end,
              float beta, float oneMinusBeta) noexcept {
    for (size_t i = begin; i < end; ++i) {
        ema[i] = beta * ema[i] + oneMinusBeta * master[i];
    }
}

// True when every |value| <= limit (finite, >= 0); a NaN is above every limit. Without a branch per
// value: the bits of positive floats are in the order of the numbers.
bool blockWithin(const float* values, size_t count, uint32_t limitBits) noexcept {
    uint32_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t magnitude = std::bit_cast<uint32_t>(values[i]) & 0x7FFFFFFFu;
        bad |= limitBits - magnitude; // the top bit is set when magnitude > limitBits
    }
    return (bad >> 31u) == 0u;
}

bool allWithin(std::span<const float> values, float limit) noexcept {
    const uint32_t limitBits = std::bit_cast<uint32_t>(limit);
    std::atomic<bool> within{true};
    detail::forEachRange(values.size(), [&](size_t begin, size_t end) {
        constexpr size_t kBlock = 1024u;
        for (size_t b = begin; b < end && within.load(std::memory_order_relaxed); b += kBlock) {
            if (!blockWithin(values.data() + b, std::min(kBlock, end - b), limitBits)) {
                within.store(false, std::memory_order_relaxed);
            }
        }
    });
    return within.load(std::memory_order_relaxed);
}

} // namespace

void OptimizerState::init(size_t paramCount, const OptimizerConfig& cfg) {
    step = 0;
    currentLossScale = cfg.lossScale;
    goodStepsSinceOverflow = 0;
    m.assign(paramCount, 0.0f);
    if (cfg.type == OptimizerType::Adam) {
        v.assign(paramCount, 0.0f);
    } else {
        v.clear();
    }
}

bool allFinite(std::span<const float> values) noexcept {
    return allWithin(values, std::numeric_limits<float>::max());
}

bool gradientsUsable(std::span<const float> grads, float lossScale) noexcept {
    const float limit = kMaxGradient * std::max(lossScale, 1e-12f);
    return allWithin(grads, std::min(limit, std::numeric_limits<float>::max()));
}

void lossScaleOnOverflow(OptimizerState& state, const OptimizerConfig& cfg) noexcept {
    if (cfg.dynamicLossScale) {
        state.currentLossScale = std::max(1.0f, state.currentLossScale * 0.5f);
        state.goodStepsSinceOverflow = 0;
    }
}

void lossScaleOnGoodStep(OptimizerState& state, const OptimizerConfig& cfg) noexcept {
    if (cfg.dynamicLossScale) {
        ++state.goodStepsSinceOverflow;
        if (state.goodStepsSinceOverflow >= 200u) {
            state.currentLossScale = std::min(65536.0f, state.currentLossScale * 2.0f);
            state.goodStepsSinceOverflow = 0;
        }
    }
}

void applyOptimizerStep(std::span<float> params,
                        std::span<const float> grads,
                        OptimizerState& state,
                        const OptimizerConfig& cfg,
                        float learningRate,
                        float lossScale,
                        std::span<const uint8_t> weightDecayMask) noexcept {
    const size_t n = params.size();
    if (n == 0u) {
        return;
    }

    const float invLossScale = 1.0f / std::max(lossScale, 1e-12f);

    ++state.step;
    const float wd = cfg.weightDecay;
    const Decay decay{wd > 0.0f, weightDecayMask.size() == n ? weightDecayMask.data() : nullptr};
    float* const p = params.data();
    const float* const g = grads.data();
    float* const m = state.m.data();

    if (cfg.type == OptimizerType::SGD) {
        detail::forEachRange(n, [&](size_t begin, size_t end) {
            sgdRange(p, g, m, begin, end, invLossScale, wd, cfg.momentum, learningRate, decay);
        });
    } else {
        // Adam (with decoupled weight decay on weights matching weightDecayMask)
        const float biasCorr1 = static_cast<float>(1.0 - detail::portablePow(static_cast<double>(cfg.beta1), state.step));
        const float biasCorr2 = static_cast<float>(1.0 - detail::portablePow(static_cast<double>(cfg.beta2), state.step));
        AdamConstants c;
        c.invLossScale = invLossScale;
        c.beta1 = cfg.beta1;
        c.beta2 = cfg.beta2;
        c.epsilon = cfg.epsilon;
        c.invBc1 = 1.0f / std::max(biasCorr1, 1e-12f);
        c.invBc2 = 1.0f / std::max(biasCorr2, 1e-12f);
        c.learningRate = learningRate;
        c.decayFactor = 1.0f - learningRate * wd;
        float* const v = state.v.data();
        detail::forEachRange(n, [&](size_t begin, size_t end) { adamRange(p, g, m, v, begin, end, c, decay); });
    }
}

bool stepOptimizer(std::span<float> params,
                   std::span<const float> grads,
                   OptimizerState& state,
                   const OptimizerConfig& cfg,
                   float learningRate,
                   std::span<const uint8_t> weightDecayMask) {
    if (params.empty()) {
        return true;
    }
    if (!gradientsUsable(grads.first(params.size()), state.currentLossScale)) {
        lossScaleOnOverflow(state, cfg);
        return false;
    }
    applyOptimizerStep(params, grads, state, cfg, learningRate, state.currentLossScale, weightDecayMask);
    lossScaleOnGoodStep(state, cfg);
    return true;
}

void updateEma(std::span<float> emaParams,
               std::span<const float> masterParams,
               const EmaConfig& cfg,
               uint64_t step) noexcept {
    if (!cfg.enabled || emaParams.empty()) {
        return;
    }

    float beta = cfg.decay;
    if (cfg.biasCorrectedWarmup) {
        const float warmup = static_cast<float>(1.0 + static_cast<double>(step)) /
                             static_cast<float>(10.0 + static_cast<double>(step));
        beta = std::min(beta, warmup);
    }
    const float oneMinusBeta = 1.0f - beta;

    const size_t n = std::min(emaParams.size(), masterParams.size());
    float* const ema = emaParams.data();
    const float* const master = masterParams.data();
    detail::forEachRange(n, [&](size_t begin, size_t end) {
        emaRange(ema, master, begin, end, beta, oneMinusBeta);
    });
}

} // namespace cynnl
