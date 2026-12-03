// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Inline inference contract test (roadmap I6): a "client" kernel that evaluates a VkNetwork through
// cynnlEvalInlineDp4a, driven only by CynnlInlineEvalDesc and the buffers of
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
// 5 = INT8 weights, 6 = INT8 scales, 7 = FP32 params, 8 = inputs, 9 = outputs
[[vk::binding(5, 0)]] ByteAddressBuffer                        gInt8Weights;
[[vk::binding(6, 0)]] StructuredBuffer<float>                  gInt8Scales;
[[vk::binding(7, 0)]] StructuredBuffer<float>                  gMlpFloat;
[[vk::binding(8, 0)]] StructuredBuffer<float>                  gInDp4a;
[[vk::binding(9, 0)]] RWStructuredBuffer<float>                gOutDp4a;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInlineEvalDp4a(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) {
        return;
    }
    CynnlInlineEvalDesc desc = gDesc[0];

    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < desc.inputDim; ++i) {
        inVec[i] = gInDp4a[s * desc.inputDim + i];
    }
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineDp4a(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, gLayers, gInt8Weights,
                        gInt8Scales, gMlpFloat, inVec, outVec);
    for (uint o = 0u; o < desc.outputDim; ++o) {
        gOutDp4a[s * desc.outputDim + o] = outVec[o];
    }
}
