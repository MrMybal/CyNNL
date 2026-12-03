// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Fixed hidden width evaluators (roadmap P1): a client kernel that encodes one sample with
// cynnlInlineEncodeFp16, then evaluates the MLP three times: dynamic evaluator (cynnlMlpEvalDp4a),
// fixed-width variant called directly (cynnlMlpEvalDp4aW<desc.hiddenWidth>) and width dispatcher
// (cynnlMlpEvalDp4aAuto), so the host can compare them bit for bit. It also writes the encoded
// vector (input of VkNetwork::recordInferMlpOnly) and the precondition checks. Bindings:
// 0 = descriptor, 1.. = InlineInferBindings::forPath(), then inputs, encoded vectors, dynamic,
// fixed-width and dispatcher outputs, flags.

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
// 10 = dynamic, 11 = fixed width, 12 = dispatcher, 13 = flags
[[vk::binding(5, 0)]]  ByteAddressBuffer          gInt8Weights;
[[vk::binding(6, 0)]]  StructuredBuffer<float>    gInt8Scales;
[[vk::binding(7, 0)]]  StructuredBuffer<float>    gMlpFloat;
[[vk::binding(8, 0)]]  StructuredBuffer<float>    gInDp4a;
[[vk::binding(9, 0)]]  RWStructuredBuffer<float>  gEncDp4a;
[[vk::binding(10, 0)]] RWStructuredBuffer<float>  gOutDynDp4a;
[[vk::binding(11, 0)]] RWStructuredBuffer<float>  gOutFixedDp4a;
[[vk::binding(12, 0)]] RWStructuredBuffer<float>  gOutAutoDp4a;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint>   gFlagsDp4a;

// Every instantiable width, whatever the dispatcher covers.
void evalFixedDp4a(uint w, uint numLayers, uint wOff, uint sOff, uint bOff, CynnlActivationParams ap,
                   inout float v[CYNNL_MAX_HIDDEN]) {
    switch (w) {
    case 16u:  cynnlMlpEvalDp4aW<16>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    case 32u:  cynnlMlpEvalDp4aW<32>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    case 48u:  cynnlMlpEvalDp4aW<48>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    case 64u:  cynnlMlpEvalDp4aW<64>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    case 80u:  cynnlMlpEvalDp4aW<80>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    case 96u:  cynnlMlpEvalDp4aW<96>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    case 112u: cynnlMlpEvalDp4aW<112>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    case 128u: cynnlMlpEvalDp4aW<128>(numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, v); break;
    default: break;
    }
}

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
    float autoVec[CYNNL_MAX_HIDDEN] = encVec;
    cynnlMlpEvalDp4a(desc.numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales, gMlpFloat, ap, dynVec);
    evalFixedDp4a(desc.hiddenWidth, desc.numLayers, wOff, sOff, bOff, ap, fixedVec);
    cynnlMlpEvalDp4aAuto(desc.hiddenWidth, desc.numLayers, wOff, sOff, bOff, gLayers, gInt8Weights, gInt8Scales,
                         gMlpFloat, ap, autoVec);

    for (uint o = 0u; o < desc.outputDim; ++o) {
        gOutDynDp4a[s * desc.outputDim + o] = dynVec[o];
        gOutFixedDp4a[s * desc.outputDim + o] = fixedVec[o];
        gOutAutoDp4a[s * desc.outputDim + o] = autoVec[o];
    }
    // bit 0: fixed-width variant usable (expected); bit 1: rejected width (expected clear);
    // bit 3: width covered by the dispatcher
    uint flags = cynnlMlpDp4aFixedWidthOk(desc.hiddenWidth, desc.numLayers, gLayers) ? 1u : 0u;
    flags |= cynnlMlpDp4aFixedWidthOk(desc.hiddenWidth + 16u, desc.numLayers, gLayers) ? 2u : 0u;
    flags |= (desc.hiddenWidth <= CYNNL_MLP_DP4A_AUTO_MAX_WIDTH) ? 8u : 0u;
    gFlagsDp4a[s] = flags;
}
