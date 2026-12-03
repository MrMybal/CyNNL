// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

module mlp_infer_kernels;

import cynnl;

struct MlpInferPC {
    uint sampleCount;
    uint useIndirectCount;
    uint maxSamples;
    uint inputDim;
    uint outputDim;
    uint numLayers;
    uint netMlpParamOffset;
    uint netQuantWeightByteOffset;
    uint netQuantScaleOffset;
    uint indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<MlpInferPC> pc;

// FP16 Inference Bindings
[[vk::binding(0, 0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(1, 0)]] ByteAddressBuffer                gFp16Params;
[[vk::binding(2, 0)]] StructuredBuffer<float>          gEncodedIn;
[[vk::binding(3, 0)]] RWStructuredBuffer<float>        gOutputs;
[[vk::binding(4, 0)]] StructuredBuffer<uint>           gIndirectCount;

// Hidden width fixed at pipeline creation (VkNetwork passes cfg.mlp.hiddenWidth as specialization
// constant 0), so the driver folds the width dispatch to one variant and sizes registers for it.
// 0 = read it from the layers (a pipeline built without specialization).
[vk::constant_id(0)] const uint kCynnlSpecHiddenWidth = 0u;

// Hidden width of the bound network: layer 0 maps the encoded input to the hidden width whenever
// there is a hidden layer (numLayers >= 2); otherwise the dispatchers fall back to the dynamic
// evaluators whatever this returns.
uint hiddenWidthFromLayers() {
    return (kCynnlSpecHiddenWidth != 0u) ? kCynnlSpecHiddenWidth : gLayers[0].outDim;
}

// Widest DP4a variant the dispatch may pick: all of them once the width is specialized.
uint dp4aAutoMaxWidth() {
    return (kCynnlSpecHiddenWidth != 0u) ? 128u : CYNNL_MLP_DP4A_AUTO_MAX_WIDTH;
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInferFp16(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    float buf[CYNNL_MAX_HIDDEN];
    uint inBase = s * pc.inputDim;
    for (uint i = 0u; i < pc.inputDim; ++i) {
        buf[i] = gEncodedIn[inBase + i];
    }

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    cynnlMlpEvalFp16Auto(hiddenWidthFromLayers(), pc.numLayers, pc.netMlpParamOffset, gLayers, gFp16Params, ap, buf);

    uint outBase = s * pc.outputDim;
    for (uint o = 0u; o < pc.outputDim; ++o) {
        gOutputs[outBase + o] = buf[o];
    }
}

// DP4a INT8 Inference Bindings (same set 0 layout extended)
[[vk::binding(5, 0)]] ByteAddressBuffer       gInt8Weights;
[[vk::binding(6, 0)]] StructuredBuffer<float> gInt8Scales;
[[vk::binding(7, 0)]] StructuredBuffer<float> gMlpFloatParams;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInferDp4a(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    float buf[CYNNL_MAX_HIDDEN];
    uint inBase = s * pc.inputDim;
    for (uint i = 0u; i < pc.inputDim; ++i) {
        buf[i] = gEncodedIn[inBase + i];
    }

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    cynnlMlpEvalDp4aAutoUpTo(hiddenWidthFromLayers(), dp4aAutoMaxWidth(), pc.numLayers, pc.netQuantWeightByteOffset,
                         pc.netQuantScaleOffset, pc.netMlpParamOffset, gLayers, gInt8Weights,
                         gInt8Scales, gMlpFloatParams, ap, buf);

    uint outBase = s * pc.outputDim;
    for (uint o = 0u; o < pc.outputDim; ++o) {
        gOutputs[outBase + o] = buf[o];
    }
}
