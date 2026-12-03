// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// GPU optimizer step decision, mirroring cynnl::stepOptimizer on the CPU:
//   1. mainScanNonFinite : counts non-finite gradients (MLP + encoding) into the train state.
//   2. mainBeginStep     : 1 thread. The step is ACTIVE iff sampleCount > 0 and every gradient is
//                          finite. Active -> ++step; dynamic loss scale x2 after 200 good steps.
//                          Overflow -> step skipped; dynamic loss scale halves (min 1).
//                          The step counter lives on the GPU, so replaying a recorded command buffer
//                          or an indirect count of 0 can no longer desynchronise it.
//   3. mainAdamEmaStep (optim_adam_ema.slang) applies the update when the step is active.
//
// Entry points are compiled separately; their bindings overlap on purpose.

module optim_step;

import cynnl;

// Train state word indices (CYNNL_TRAIN_STATE_*) come from cynnl_common.slang.

// ---------------------------------------------------------------------------------------------
// 1. Non-finite scan
// ---------------------------------------------------------------------------------------------
struct ScanPC {
    uint paramCount;
    uint netParamOffset;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<ScanPC> scanPc;

[[vk::binding(0, 0)]] StructuredBuffer<uint>   gScanGradsU32;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gScanState;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainScanNonFinite(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u);
    bool bad = false;
    if (i < scanPc.paramCount) {
        uint bits = gScanGradsU32[scanPc.netParamOffset + i];
        bad = ((bits & 0x7F800000u) == 0x7F800000u); // Inf or NaN
    }
    uint waveBad = WaveActiveCountBits(bad);
    if (WaveIsFirstLane() && waveBad != 0u) {
        InterlockedAdd(gScanState[CYNNL_TRAIN_STATE_NON_FINITE], waveBad);
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Step decision (single thread)
// ---------------------------------------------------------------------------------------------
struct BeginPC {
    uint useIndirectCount;
    uint directCount;
    uint maxSamples;
    uint countOffsetU32;
    uint dynamicLossScale;
    uint hasEncodingParams;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<BeginPC> beginPc;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gBeginState;
[[vk::binding(1, 0)]] StructuredBuffer<uint>   gBeginCount;

[shader("compute")]
[numthreads(1, 1, 1)]
public void mainBeginStep() {
    uint count = (beginPc.useIndirectCount != 0u)
        ? min(gBeginCount[beginPc.countOffsetU32], beginPc.maxSamples)
        : beginPc.directCount;
    float scale = asfloat(gBeginState[CYNNL_TRAIN_STATE_LOSS_SCALE]);
    bool nonFinite = gBeginState[CYNNL_TRAIN_STATE_NON_FINITE] != 0u;

    gBeginState[CYNNL_TRAIN_STATE_SAMPLES] = count;
    gBeginState[CYNNL_TRAIN_STATE_INV_SCALE] = asuint(1.0 / max(scale, 1e-12));
    gBeginState[CYNNL_TRAIN_STATE_NON_FINITE] = 0u; // ready for the next step's scan

    if (count == 0u) {
        gBeginState[CYNNL_TRAIN_STATE_ACTIVE] = 0u;
        return;
    }
    if (nonFinite) {
        gBeginState[CYNNL_TRAIN_STATE_ACTIVE] = 0u;
        gBeginState[CYNNL_TRAIN_STATE_SKIPPED] = gBeginState[CYNNL_TRAIN_STATE_SKIPPED] + 1u;
        if (beginPc.dynamicLossScale != 0u) {
            gBeginState[CYNNL_TRAIN_STATE_LOSS_SCALE] = asuint(max(1.0, scale * 0.5));
            gBeginState[CYNNL_TRAIN_STATE_GOOD_STEPS] = 0u;
        }
        return;
    }

    gBeginState[CYNNL_TRAIN_STATE_ACTIVE] = 1u;
    gBeginState[CYNNL_TRAIN_STATE_MLP_STEP] = gBeginState[CYNNL_TRAIN_STATE_MLP_STEP] + 1u;
    if (beginPc.hasEncodingParams != 0u) {
        gBeginState[CYNNL_TRAIN_STATE_ENC_STEP] = gBeginState[CYNNL_TRAIN_STATE_ENC_STEP] + 1u;
    }
    if (beginPc.dynamicLossScale != 0u) {
        uint good = gBeginState[CYNNL_TRAIN_STATE_GOOD_STEPS] + 1u;
        if (good >= 200u) {
            gBeginState[CYNNL_TRAIN_STATE_LOSS_SCALE] = asuint(min(65536.0, scale * 2.0));
            good = 0u;
        }
        gBeginState[CYNNL_TRAIN_STATE_GOOD_STEPS] = good;
    }
}

