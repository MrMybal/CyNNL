// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Fixed hidden width evaluators (roadmap P1): a client kernel that encodes one sample with
// cynnlInlineEncodeFp16, then evaluates the MLP twice, with the dynamic evaluator (cynnlMlpEvalFp16)
// and with the width dispatcher (cynnlMlpEvalFp16Auto), so the host can compare both bit for bit.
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

// FP16 path: 5 = MLP FP16 weights, 6 = inputs, 7 = encoded, 8 = dynamic, 9 = dispatcher, 10 = flags
[[vk::binding(5, 0)]]  ByteAddressBuffer          gMlpFp16;
[[vk::binding(6, 0)]]  StructuredBuffer<float>    gInFp16;
[[vk::binding(7, 0)]]  RWStructuredBuffer<float>  gEncFp16;
[[vk::binding(8, 0)]]  RWStructuredBuffer<float>  gOutDynFp16;
[[vk::binding(9, 0)]]  RWStructuredBuffer<float>  gOutFixedFp16;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint>   gFlagsFp16;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainFixedWidthFp16(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) {
        return;
    }
    CynnlInlineEvalDesc desc = gDesc[0];

    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < desc.inputDim; ++i) {
        inVec[i] = gInFp16[s * desc.inputDim + i];
    }
    float encVec[CYNNL_MAX_HIDDEN];
    cynnlInlineEncodeFp16(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, inVec, encVec);
    for (uint i = 0u; i < desc.encodedDim; ++i) {
        gEncFp16[s * desc.encodedDim + i] = encVec[i];
    }

    uint mlpOff = cynnlInlineMlpParamOffset(desc, pc.networkId);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);
    float dynVec[CYNNL_MAX_HIDDEN] = encVec;
    float fixedVec[CYNNL_MAX_HIDDEN] = encVec;
    cynnlMlpEvalFp16(desc.numLayers, mlpOff, gLayers, gMlpFp16, ap, dynVec);
    cynnlMlpEvalFp16Auto(desc.hiddenWidth, desc.numLayers, mlpOff, gLayers, gMlpFp16, ap, fixedVec);

    for (uint o = 0u; o < desc.outputDim; ++o) {
        gOutDynFp16[s * desc.outputDim + o] = dynVec[o];
        gOutFixedFp16[s * desc.outputDim + o] = fixedVec[o];
    }
    // bit 0: fixed-width variant usable (expected); bits 1-2: rejected shapes (expected clear)
    uint flags = cynnlMlpFp16FixedWidthOk(desc.hiddenWidth, desc.numLayers, mlpOff, gLayers) ? 1u : 0u;
    flags |= cynnlMlpFp16FixedWidthOk(desc.hiddenWidth + 16u, desc.numLayers, mlpOff, gLayers) ? 2u : 0u;
    flags |= cynnlMlpFp16FixedWidthOk(desc.hiddenWidth, desc.numLayers, mlpOff + 1u, gLayers) ? 4u : 0u;
    gFlagsFp16[s] = flags;
}
