// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Public per-parameter optimizer (v0.3, roadmap N1): the arithmetic of CyNNL's GPU optimizer kernel
// (shaders/kernels/optim_adam_ema.slang) and of the CPU reference cynnl::stepOptimizer /
// cynnl::applyOptimizerStep / cynnl::updateEma (src/core/optimizer.cpp), for host kernels that
// train their own parameters (or CyNNL's, with their own gradients) with the same update rule.
//
//   import cynnl_optim;     // or: import cynnl; import cynnl_optim;
//
// Per step (the caller's kernel, one thread per parameter):
//   1. step = optimizer step count AFTER this step (t >= 1). A step with a gradient that
//      cynnlOptimGradientUsable() refuses (NaN, Inf, huge) must be skipped as a whole (no
//      parameter, moment or step change), as stepOptimizer does on the CPU and the VkNetwork train
//      state (CYNNL_TRAIN_STATE_ACTIVE) does on the GPU.
//   2. CynnlOptimStepScalars k = cynnlOptimStepScalars(params, step, cynnlInvLossScale(lossScale));
//   3. cynnlOptimUpdateParam(...) per parameter, or the building blocks cynnlAdamStep /
//      cynnlSgdStep / cynnlEmaUpdate.
//
// Rules (identical to the CPU):
//   - gradients are divided by the loss scale, then clamped: g = grad * (1 / max(lossScale, 1e-12)),
//     in [-CYNNL_OPTIM_MAX_GRADIENT, CYNNL_OPTIM_MAX_GRADIENT];
//   - Adam: m = b1 m + (1 - b1) g, v = b2 v + (1 - b2) g^2, mHat = m / bc1, vHat = v / bc2 with
//     bc = max(1 - beta^t, 1e-12); p *= 1 - lr wd (DECOUPLED weight decay, only where the mask is set,
//     only when wd > 0); p -= lr mHat / (sqrt(vHat) + eps) (epsilon OUTSIDE the square root);
//   - SGD + momentum: g += wd p (COUPLED L2 weight decay, mask as above); vel = mu vel + g;
//     p -= lr vel;
//   - EMA: e = beta e + (1 - beta) p, beta = decay, or min(decay, (1 + t) / (10 + t)) with the
//     bias-corrected warmup.
// Differences with the CPU, both within a few ulp (documented tolerance of the parity test):
//   - the bias corrections use float pow() (double precision on the CPU);
//   - cynnlOptimUpdateParam's "untouched" fast path (zero gradient, zero first moment, no weight
//     decay, EMA already equal to the parameter): the parameter cannot move and Adam's second moment
//     decays exactly like on the CPU (v = b2 v), but the EMA update of an unchanged weight is skipped
//     (the CPU recomputes beta e + (1 - beta) e, which can differ from e by one ulp).

module cynnl_optim;

import cynnl_common;

public static const uint CYNNL_OPTIM_SGD  = 0u; // cynnl::OptimizerType::SGD
public static const uint CYNNL_OPTIM_ADAM = 1u; // cynnl::OptimizerType::Adam

// Largest gradient of a step, once divided by the loss scale (cynnl::kMaxGradient): Adam squares it.
public static const float CYNNL_OPTIM_MAX_GRADIENT = 1e18;

// Hyper-parameters (cynnl::OptimizerConfig + cynnl::EmaConfig). 32 bytes, scalars only.
public struct CynnlOptimParams {
    public float learningRate;
    public float beta1;
    public float beta2;
    public float epsilon;
    public float momentum;
    public float weightDecay;
    public float emaDecay;
    public uint emaBiasWarmup; // EmaConfig::biasCorrectedWarmup
};

// Per-step scalars shared by every parameter of one step.
public struct CynnlOptimStepScalars {
    public float invLossScale;
    public float invBc1;
    public float invBc2;
    public float emaBeta;
};

// The gradient can be applied (cynnl::gradientsUsable): finite, and within CYNNL_OPTIM_MAX_GRADIENT once
// divided by the loss scale. gradBits: asuint(grad); integers, so no compiler can drop the NaN case.
public bool cynnlOptimGradientUsable(uint gradBits, float lossScale) {
    float limit = min(CYNNL_OPTIM_MAX_GRADIENT * max(lossScale, 1e-12), 3.402823466e38);
    return (gradBits & 0x7FFFFFFFu) <= asuint(limit);
}

public float cynnlInvLossScale(float lossScale) {
    return 1.0 / max(lossScale, 1e-12);
}

// step: optimizer steps applied INCLUDING this one (t >= 1), like OptimizerState::step after
// applyOptimizerStep() and the VkNetwork train-state step counters.
public CynnlOptimStepScalars cynnlOptimStepScalars(CynnlOptimParams p, uint step, float invLossScale) {
    CynnlOptimStepScalars k;
    float t = float(step);
    float bc1 = max(1.0 - pow(p.beta1, t), 1e-12);
    float bc2 = max(1.0 - pow(p.beta2, t), 1e-12);
    k.invLossScale = invLossScale;
    k.invBc1 = 1.0 / bc1;
    k.invBc2 = 1.0 / bc2;
    float emaBeta = p.emaDecay;
    if (p.emaBiasWarmup != 0u) {
        emaBeta = min(emaBeta, (1.0 + t) / (10.0 + t));
    }
    k.emaBeta = emaBeta;
    return k;
}

// Weight decay applies to this parameter: wd > 0 and the parameter's mask bit is set
// (decayMask = true for every parameter when the caller has no mask).
public bool cynnlOptimAppliesWeightDecay(CynnlOptimParams p, bool decayMask) {
    return (p.weightDecay > 0.0) && decayMask;
}

// Adam with decoupled weight decay. grad is the raw (loss-scaled) gradient.
public void cynnlAdamStep(
    inout float param,
    inout float m,
    inout float v,
    float grad,
    bool decayMask,
    CynnlOptimParams p,
    CynnlOptimStepScalars k)
{
    float g = clamp(grad * k.invLossScale, -CYNNL_OPTIM_MAX_GRADIENT, CYNNL_OPTIM_MAX_GRADIENT);
    float mNew = p.beta1 * m + (1.0 - p.beta1) * g;
    float vNew = p.beta2 * v + (1.0 - p.beta2) * (g * g);
    m = mNew;
    v = vNew;

    float mHat = mNew * k.invBc1;
    float vHat = vNew * k.invBc2;
    float w = param;
    if (cynnlOptimAppliesWeightDecay(p, decayMask)) {
        w *= (1.0 - p.learningRate * p.weightDecay);
    }
    w -= p.learningRate * (mHat / (sqrt(vHat) + p.epsilon));
    param = w;
}

// SGD + momentum with coupled (L2) weight decay. grad is the raw (loss-scaled) gradient.
public void cynnlSgdStep(
    inout float param,
    inout float velocity,
    float grad,
    bool decayMask,
    CynnlOptimParams p,
    CynnlOptimStepScalars k)
{
    float g = clamp(grad * k.invLossScale, -CYNNL_OPTIM_MAX_GRADIENT, CYNNL_OPTIM_MAX_GRADIENT);
    float w = param;
    if (cynnlOptimAppliesWeightDecay(p, decayMask)) {
        g += p.weightDecay * w;
    }
    float vel = p.momentum * velocity + g;
    velocity = vel;
    param = w - p.learningRate * vel;
}

public float cynnlEmaUpdate(float ema, float param, float emaBeta) {
    return emaBeta * ema + (1.0 - emaBeta) * param;
}

// One parameter of one optimizer step, exactly like CyNNL's GPU optimizer kernel:
// optimizerType = CYNNL_OPTIM_SGD / CYNNL_OPTIM_ADAM; m = first moment (Adam) or velocity (SGD);
// v = second moment (Adam only); ema is only read/written when emaEnabled.
// Returns false when the parameter (and its EMA) did not change: FP16 copies need no update.
public bool cynnlOptimUpdateParam(
    uint optimizerType,
    inout float param,
    inout float m,
    inout float v,
    inout float ema,
    bool emaEnabled,
    float grad,
    bool decayMask,
    CynnlOptimParams p,
    CynnlOptimStepScalars k)
{
    // Untouched fast path (sparse hash-grid entries): see the header.
    if (asuint(grad) == 0u && m == 0.0 && !cynnlOptimAppliesWeightDecay(p, decayMask) &&
        (!emaEnabled || ema == param)) {
        if (optimizerType != CYNNL_OPTIM_SGD && v != 0.0) {
            v = p.beta2 * v;
        }
        return false;
    }

    if (optimizerType == CYNNL_OPTIM_SGD) {
        cynnlSgdStep(param, m, grad, decayMask, p, k);
    } else {
        cynnlAdamStep(param, m, v, grad, decayMask, p, k);
    }
    if (emaEnabled) {
        ema = cynnlEmaUpdate(ema, param, k.emaBeta);
    }
    return true;
}
