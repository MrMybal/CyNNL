// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// GPU optimizer step decision, mirroring cynnl::stepOptimizer on the CPU:
//   1. mainScanNonFinite : counts the unusable gradients (non-finite or huge, MLP + encoding) into the
//                          train state.
//   2. mainBeginStep     : 1 thread. The step is ACTIVE iff sampleCount > 0 and every gradient is
//                          finite. Active -> ++step; dynamic loss scale x2 after 200 good steps.
//                          Overflow -> step skipped; dynamic loss scale halves (min 1).
//                          The step counter lives on the GPU, so replaying a recorded command buffer
//                          or an indirect count of 0 can no longer desynchronise it.
//   3. mainAdamEmaStep (optim_adam_ema.slang) applies the update when the step is active.
//

module optim_scan_nonfinite;

import cynnl;
import cynnl_optim;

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
    if (i >= scanPc.paramCount) {
        return;
    }
    uint bits = gScanGradsU32[scanPc.netParamOffset + i];
    // The loss scale only changes in mainBeginStep, after this scan.
    if (!cynnlOptimGradientUsable(bits, asfloat(gScanState[CYNNL_TRAIN_STATE_LOSS_SCALE]))) {
        // Inf, NaN or huge: rare, so a plain atomic is enough
        InterlockedAdd(gScanState[CYNNL_TRAIN_STATE_NON_FINITE], 1u);
    }
}
