// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Fixed hidden width evaluators (roadmap P1): a client kernel that encodes one sample with
// cynnlInlineEncodeFp16, then evaluates the MLP twice, with the dynamic evaluator (cynnlMlpEvalDp4a)
// and with the width dispatcher (cynnlMlpEvalDp4aAuto), so the host can compare both bit for bit.
// It also writes the encoded vector (input of VkNetwork::recordInferMlpOnly) and whether the
// dispatcher took a fixed-width variant. Bindings: 0 = descriptor, 1.. =
// InlineInferBindings::forPath(), then inputs, encoded vectors, dynamic outputs, dispatcher
// outputs, flags.

import cynnl;

struct FixedWidthTestPC {
    uint sampleCount;
    uint networkId;
};

[[vk::push_constant]] ConstantBuffer<FixedWidthTestPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;

// DP4a path: 5 = INT8 weights, 6 = INT8 scales, 7 = FP32 params, 8 = inputs, 9 = encoded,
// 10 = dynamic, 11 = dispatcher, 12 = flags
[[vk::binding(5, 0)]]  ByteAddressBuffer          gInt8Weights;
[[vk::binding(6, 0)]]  StructuredBuffer<float>    gInt8Scales;
[[vk::binding(7, 0)]]  StructuredBuffer<float>    gMlpFloat;
[[vk::binding(8, 0)]]  StructuredBuffer<float>    gInDp4a;
[[vk::binding(9, 0)]]  RWStructuredBuffer<float>  gEncDp4a;
[[vk::binding(10, 0)]] RWStructuredBuffer<float>  gOutDynDp4a;
[[vk::binding(11, 0)]] RWStructuredBuffer<float>  gOutFixedDp4a;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint>   gFlagsDp4a;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainFixedWidthDp4a(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) {
        return;
    }
    CynnlInlineEvalDesc desc = gDesc[0];

    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < desc.inputDim; ++i) {
        inVec[i] = gInDp4a[s * desc.inputDim + i];
    }
    float encVec[CYNNL_MAX_HIDDEN];
    cynnlInlineEncodeFp16(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, inVec, encVec);
    for (uint i = 0u; i < desc.encodedDim; ++i) {
        gEncDp4a[s * desc.encodedDim + i] = encVec[i];
    }

    uint wOff = pc.networkId * desc.int8WeightByteStride;
    uint sOff = pc.networkId * desc.int8ScaleStride;
    uint bOff = cynnlInlineMlpParamOffset(desc, pc.networkId);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);
    float dynVec[CYNNL_MAX_HIDDEN] = encVec;
    float fixedVec[CYNNL_MAX_HIDDEN] = encVec;
    cynnlMlpEvalDp4a(desc.numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, dynVec);
    cynnlMlpEvalDp4aAuto(desc.hiddenWidth, desc.numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales,
                         gMlpFloat, ap, fixedVec);

    for (uint o = 0u; o < desc.outputDim; ++o) {
        gOutDynDp4a[s * desc.outputDim + o] = dynVec[o];
        gOutFixedDp4a[s * desc.outputDim + o] = fixedVec[o];
    }
    // bit 0: fixed-width variant usable (expected); bit 1: rejected width (expected clear)
    uint flags = cynnlMlpDp4aFixedWidthOk(desc.hiddenWidth, desc.numLayers, gLayers) ? 1u : 0u;
    flags |= cynnlMlpDp4aFixedWidthOk(desc.hiddenWidth + 16u, desc.numLayers, gLayers) ? 2u : 0u;
    gFlagsDp4a[s] = flags;
}
