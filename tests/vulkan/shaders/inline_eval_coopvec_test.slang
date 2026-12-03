// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Inline inference contract test, CoopVec path (cynnlEvalInlineCoopVec). Bindings: 0 = descriptor,
// 1..6 = InlineInferBindings::forPath(InlinePath::CoopVec), 7 = inputs, 8 = outputs.

import cynnl;
import cynnl_coopvec;
import cynnl_inline_eval_coopvec;

struct InlineTestPC {
    uint sampleCount;
    uint networkId;
};

[[vk::push_constant]] ConstantBuffer<InlineTestPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gCoopWeights;
[[vk::binding(6, 0)]] ByteAddressBuffer                        gCoopBiases;
[[vk::binding(7, 0)]] StructuredBuffer<float>                  gIn;
[[vk::binding(8, 0)]] RWStructuredBuffer<float>                gOut;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInlineEvalCoopVec(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) {
        return;
    }
    CynnlInlineEvalDesc desc = gDesc[0];

    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < desc.inputDim; ++i) {
        inVec[i] = gIn[s * desc.inputDim + i];
    }
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineCoopVec(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, gCoopLayers,
                           gCoopWeights, gCoopBiases, inVec, outVec);
    for (uint o = 0u; o < desc.outputDim; ++o) {
        gOut[s * desc.outputDim + o] = outVec[o];
    }
}
