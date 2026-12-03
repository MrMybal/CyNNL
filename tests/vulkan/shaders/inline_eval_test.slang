// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Inline inference contract test (roadmap I6): a "client" kernel that evaluates a VkNetwork through
// cynnlEvalInlineFp16, driven only by CynnlInlineEvalDesc and the buffers of
// cynnl::vk::inlineInferBindings(). Bindings: 0 = descriptor, 1.. = InlineInferBindings::forPath(),
// then inputs and outputs.

import cynnl;

struct InlineTestPC {
    uint sampleCount;
    uint networkId;
};

[[vk::push_constant]] ConstantBuffer<InlineTestPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
// 5 = MLP FP16 weights, 6 = inputs, 7 = outputs
[[vk::binding(5, 0)]] ByteAddressBuffer                        gMlpFp16;
[[vk::binding(6, 0)]] StructuredBuffer<float>                  gInFp16;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>                gOutFp16;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInlineEvalFp16(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) {
        return;
    }
    CynnlInlineEvalDesc desc = gDesc[0];

    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < desc.inputDim; ++i) {
        inVec[i] = gInFp16[s * desc.inputDim + i];
    }
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, gLayers, gMlpFp16,
                        inVec, outVec);
    for (uint o = 0u; o < desc.outputDim; ++o) {
        gOutFp16[s * desc.outputDim + o] = outVec[o];
    }
}
