// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Public optimizer module test (roadmap N1): one optimizer step over N parameters with
// cynnlOptimUpdateParam, compared parameter by parameter with cynnl::stepOptimizer + updateEma.

import cynnl_optim;

struct OptimTestPC {
    uint paramCount;
    uint optimizerType;
    uint emaEnabled;
    uint step;
    float lossScale;
    uint pad0;
    uint pad1;
    uint pad2;
    CynnlOptimParams params;
};

[[vk::push_constant]] ConstantBuffer<OptimTestPC> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gParams;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gM;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gV;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gEma;
[[vk::binding(4, 0)]] StructuredBuffer<float>   gGrads;
[[vk::binding(5, 0)]] StructuredBuffer<uint>    gDecayMask;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>  gChanged;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainOptimTest(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.paramCount) {
        return;
    }
    CynnlOptimStepScalars k = cynnlOptimStepScalars(pc.params, pc.step, cynnlInvLossScale(pc.lossScale));

    float p = gParams[i];
    float m = gM[i];
    float v = gV[i];
    float e = gEma[i];
    bool changed = cynnlOptimUpdateParam(pc.optimizerType, p, m, v, e, pc.emaEnabled != 0u, gGrads[i],
                                         gDecayMask[i] != 0u, pc.params, k);
    gParams[i] = p;
    gM[i] = m;
    gV[i] = v;
    gEma[i] = e;
    gChanged[i] = changed ? 1u : 0u;
}
