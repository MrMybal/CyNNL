// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

module quantize_int8;

import cynnl;

struct QuantizeInt8PC {
    uint numLayers;
    uint netMlpParamOffset;
    uint netQuantWeightByteOffset;
    uint netQuantScaleOffset;
};

[[vk::push_constant]]
ConstantBuffer<QuantizeInt8PC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(1, 0)]] StructuredBuffer<float>          gFloatParams;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint>         gInt8WeightsU32;
[[vk::binding(3, 0)]] RWStructuredBuffer<float>        gInt8Scales;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainQuantizeInt8(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint globalNeuron = tid.x;
    uint accum = 0u;
    for (uint l = 0u; l < pc.numLayers; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        if (globalNeuron < accum + lay.outDim) {
            uint o = globalNeuron - accum;
            uint rowBase = pc.netMlpParamOffset + lay.weightOffset + o * lay.inDim;

            float maxAbs = 0.0;
            for (uint i = 0u; i < lay.inDim; ++i) {
                maxAbs = max(maxAbs, abs(gFloatParams[rowBase + i]));
            }
            float scale = (maxAbs > 1e-8) ? (maxAbs / 127.0) : 1.0;
            float invScale = 1.0 / scale;
            gInt8Scales[pc.netQuantScaleOffset + lay.quantScaleOffset + o] = scale;

            uint outWordBase = (pc.netQuantWeightByteOffset + lay.quantWeightByteOff + o * lay.quantRowStride) >> 2u;
            uint numVec4 = lay.quantRowStride >> 2u;
            for (uint kv = 0u; kv < numVec4; ++kv) {
                uint k = kv << 2u;
                int q0 = (k + 0u < lay.inDim) ? cynnlQuantizeInt8(gFloatParams[rowBase + k + 0u], invScale) : 0;
                int q1 = (k + 1u < lay.inDim) ? cynnlQuantizeInt8(gFloatParams[rowBase + k + 1u], invScale) : 0;
                int q2 = (k + 2u < lay.inDim) ? cynnlQuantizeInt8(gFloatParams[rowBase + k + 2u], invScale) : 0;
                int q3 = (k + 3u < lay.inDim) ? cynnlQuantizeInt8(gFloatParams[rowBase + k + 3u], invScale) : 0;
                gInt8WeightsU32[outWordBase + kv] = cynnlPackInt8x4(q0, q1, q2, q3);
            }
            return;
        }
        accum += lay.outDim;
    }
}
