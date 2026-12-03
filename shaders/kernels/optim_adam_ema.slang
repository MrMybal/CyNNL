// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// GPU optimizer step (3/3, after optim_scan_nonfinite and optim_begin_step): Adam/SGD + EMA + FP16 sync, the same
// arithmetic as cynnl::stepOptimizer/updateEma on the CPU. A no-op (except gradient clearing) when
// mainBeginStep marked the step inactive. Gradients are zeroed here for the next step.

module optim_adam_ema;

import cynnl;

struct OptimStepPC {
    uint paramCount;
    uint netParamOffset;  // Guaranteed even (16-aligned) per network slice
    uint optimizerType;   // 0 = SGD, 1 = Adam
    uint useWeightMask;
    uint emaEnabled;
    uint syncFp16;
    uint stepSlot;        // ST_MLP_STEP or ST_ENC_STEP
    uint emaBiasWarmup;
    float learningRate;
    float beta1;
    float beta2;
    float epsilon;
    float momentum;
    float weightDecay;
    float pad0;
    float emaDecay;
};

[[vk::push_constant]]
ConstantBuffer<OptimStepPC> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gMasterParams;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gEmaParams;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint>  gGradsU32;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gMomentM;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gMomentV;
[[vk::binding(5, 0)]] StructuredBuffer<uint>    gWeightMask;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>  gFp16ParamsU32;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint>  gEmaFp16ParamsU32;
[[vk::binding(8, 0)]] StructuredBuffer<uint>    gTrainState;

bool updateSingleParam(uint localIdx, uint globalIdx, float invLossScale, float invBc1, float invBc2, float emaBeta) {
    uint rawGrad = gGradsU32[globalIdx];
    gGradsU32[globalIdx] = 0u; // cleared for the next step (replaces a full-buffer fill)

    bool applyWd = (pc.weightDecay > 0.0) &&
                   ((pc.useWeightMask == 0u) || (gWeightMask[localIdx] != 0u));

    // Fast path for untouched sparse HashGrid entries: the weight cannot move (m stays 0), but
    // Adam's second moment still decays exactly like on the CPU. EMA of an unchanged weight that
    // already equals its EMA is skipped (ULP-level difference documented in the parity notes).
    if (rawGrad == 0u && gMomentM[globalIdx] == 0.0 && !applyWd &&
        (pc.emaEnabled == 0u || gEmaParams[globalIdx] == gMasterParams[globalIdx])) {
        if (pc.optimizerType != 0u) {
            float v = gMomentV[globalIdx];
            if (v != 0.0) gMomentV[globalIdx] = pc.beta2 * v;
        }
        return false;
    }
    float g = asfloat(rawGrad) * invLossScale;

    float p = gMasterParams[globalIdx];
    if (pc.optimizerType == 0u) {
        // SGD: coupled weight decay (same as the CPU reference)
        if (applyWd) {
            g += pc.weightDecay * p;
        }
        float vel = pc.momentum * gMomentM[globalIdx] + g;
        gMomentM[globalIdx] = vel;
        p -= pc.learningRate * vel;
    } else {
        // Adam: decoupled weight decay
        float mNew = pc.beta1 * gMomentM[globalIdx] + (1.0 - pc.beta1) * g;
        float vNew = pc.beta2 * gMomentV[globalIdx] + (1.0 - pc.beta2) * (g * g);
        gMomentM[globalIdx] = mNew;
        gMomentV[globalIdx] = vNew;

        float mHat = mNew * invBc1;
        float vHat = vNew * invBc2;
        if (applyWd) {
            p *= (1.0 - pc.learningRate * pc.weightDecay);
        }
        p -= pc.learningRate * (mHat / (sqrt(vHat) + pc.epsilon));
    }

    gMasterParams[globalIdx] = p;

    if (pc.emaEnabled != 0u) {
        float e = gEmaParams[globalIdx];
        gEmaParams[globalIdx] = emaBeta * e + (1.0 - emaBeta) * p;
    }
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainAdamEmaStep(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint pairIdx = cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u);
    uint idx0 = pairIdx * 2u;
    if (idx0 >= pc.paramCount) {
        return;
    }
    uint g0 = pc.netParamOffset + idx0;
    uint idx1 = idx0 + 1u;
    uint g1 = g0 + 1u;
    bool hasSecond = (idx1 < pc.paramCount);

    if (gTrainState[CYNNL_TRAIN_STATE_ACTIVE] == 0u) {
        // Skipped step (no samples or non-finite gradients): weights untouched, gradients cleared.
        gGradsU32[g0] = 0u;
        if (hasSecond) gGradsU32[g1] = 0u;
        return;
    }

    const float invLossScale = asfloat(gTrainState[CYNNL_TRAIN_STATE_INV_SCALE]);
    // Bias correction in double precision on the CPU: float pow() is within 1 ulp here.
    float t = float(gTrainState[pc.stepSlot]);
    float bc1 = max(1.0 - pow(pc.beta1, t), 1e-12);
    float bc2 = max(1.0 - pow(pc.beta2, t), 1e-12);
    float invBc1 = 1.0 / bc1;
    float invBc2 = 1.0 / bc2;

    float emaBeta = pc.emaDecay;
    if (pc.emaBiasWarmup != 0u) {
        emaBeta = min(emaBeta, (1.0 + t) / (10.0 + t));
    }

    bool changed0 = updateSingleParam(idx0, g0, invLossScale, invBc1, invBc2, emaBeta);
    bool changed1 = hasSecond ? updateSingleParam(idx1, g1, invLossScale, invBc1, invBc2, emaBeta) : false;

    if (pc.syncFp16 != 0u && (changed0 || changed1)) {
        uint wordIdx = g0 >> 1u;
        float v0 = gMasterParams[g0];
        float v1 = hasSecond ? gMasterParams[g1] : 0.0;
        gFp16ParamsU32[wordIdx] = f32tof16(v0) | (f32tof16(v1) << 16u);

        if (pc.emaEnabled != 0u) {
            float e0 = gEmaParams[g0];
            float e1 = hasSecond ? gEmaParams[g1] : 0.0;
            gEmaFp16ParamsU32[wordIdx] = f32tof16(e0) | (f32tof16(e1) << 16u);
        }
    }
}
