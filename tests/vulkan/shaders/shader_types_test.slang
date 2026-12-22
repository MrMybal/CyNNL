// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Layout check for cynnl/vk/shader_types.hpp (roadmap I17): reads one element of each public
// descriptor struct through its Slang declaration and writes every field, in declaration order,
// to gOut. Bindings: 0 slices, 1 grid levels, 2 layers, 3 CoopVec layers, 4 output (40 uints).

import cynnl;
import cynnl_coopvec;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gLevels;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoop;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>                 gOut;

[shader("compute")]
[numthreads(1, 1, 1)]
public void mainShaderTypes(uint3 tid : SV_DispatchThreadID) {
    CynnlEncodingSliceDesc s = gSlices[1];
    gOut[0] = s.type; gOut[1] = s.inputOffset; gOut[2] = s.inputDim; gOut[3] = s.outOffset;
    gOut[4] = s.outDim; gOut[5] = s.paramOffset; gOut[6] = s.levelOffset; gOut[7] = s.numLevelsOrFreqs;
    gOut[8] = s.auxFlagOrFeatures; gOut[9] = s.gridFlags; gOut[10] = s.pad1; gOut[11] = s.pad2;

    CynnlGridLevelDesc g = gLevels[1];
    gOut[12] = g.resolution; gOut[13] = g.entryCount; gOut[14] = g.paramOffset; gOut[15] = g.isDense;

    CynnlLayerDesc l = gLayers[1];
    gOut[16] = l.inDim; gOut[17] = l.outDim; gOut[18] = l.weightOffset; gOut[19] = l.biasOffset;
    gOut[20] = l.activation; gOut[21] = l.useBias; gOut[22] = l.quantWeightByteOff; gOut[23] = l.quantScaleOffset;
    gOut[24] = l.quantRowStride; gOut[25] = l.pad0; gOut[26] = l.pad1; gOut[27] = l.pad2;

    CynnlCoopLayerMeta c = gCoop[1];
    gOut[28] = c.inDim; gOut[29] = c.outDim; gOut[30] = c.paddedIn; gOut[31] = c.paddedOut;
    gOut[32] = c.srcWeightOffset; gOut[33] = c.srcBiasOffset; gOut[34] = c.dstWeightHalfOff; gOut[35] = c.dstBiasHalfOff;
    gOut[36] = c.optWeightByteOff; gOut[37] = c.useBias; gOut[38] = c.activation; gOut[39] = c.pad0;
}
