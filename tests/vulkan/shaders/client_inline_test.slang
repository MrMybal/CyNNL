// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Client inline shader integration test:
// Imports CyNNL public Slang modules and binds VkNetwork's live read-only
// BufferSlice accessors directly (zero copy!) for single-pass FP16 HashGrid + MLP.

import cynnl;

struct ClientInlinePushConstants {
    uint sampleCount;
    uint inputDim;
    uint sliceCount;
    uint paddedEncodedDim;
    uint numLayers;
    uint outputDim;
    float leakySlope;
    float safeExpMaxLog;
};

[[vk::push_constant]] ConstantBuffer<ClientInlinePushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(2, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(4, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(5, 0)]] StructuredBuffer<float> gIn;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gOut;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainClientInline(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) {
        return;
    }

    float inVec[CYNNL_MAX_HIDDEN];
    uint inBase = s * pc.inputDim;
    for (uint i = 0u; i < pc.inputDim; ++i) {
        inVec[i] = gIn[inBase + i];
    }

    float act[CYNNL_MAX_HIDDEN];
    cynnlEncodeCompositeFp16(
        pc.sliceCount,
        pc.paddedEncodedDim,
        gSlices,
        gGridLevels,
        gEncParamsFp16,
        0u,
        inVec,
        act);

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakySlope;
    ap.softplusBeta = 1.0;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    cynnlMlpEvalFp16(
        pc.numLayers,
        0u,
        gLayers,
        gMlpFp16,
        ap,
        act);

    uint outBase = s * pc.outputDim;
    for (uint o = 0u; o < pc.outputDim; ++o) {
        gOut[outBase + o] = act[o];
    }
}
