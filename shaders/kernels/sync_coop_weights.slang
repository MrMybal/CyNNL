// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Packs FP32 master/EMA weights into 16-aligned FP16 matrices [paddedOut, paddedIn]
// and biases [paddedOut] consumed by VK_KHR_cooperative_matrix & VK_NV_cooperative_vector.

module sync_coop_weights;

import cynnl;

struct CoopLayerMeta {
    uint inDim;
    uint outDim;
    uint paddedIn;
    uint paddedOut;
    uint srcWeightOffset;  // float element offset in gFloatParams
    uint srcBiasOffset;    // float element offset in gFloatParams
    uint dstWeightHalfOff; // half element offset in gCoopWeights
    uint dstBiasHalfOff;   // half element offset in gCoopBiases
    uint optWeightByteOff; // byte offset in InferencingOptimal CoopVec buffer
    uint useBias;
    uint activation;
    uint pad0;
};

struct SyncCoopPC {
    uint numLayers;
    uint netSrcParamOffset;
    uint netDstWeightHalfOffset;
    uint netDstBiasHalfOffset;
    uint totalPaddedWeightElems;
    uint totalPaddedBiasElems;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<SyncCoopPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CoopLayerMeta> gCoopLayers;
[[vk::binding(1, 0)]] StructuredBuffer<float>         gFloatParams;
[[vk::binding(2, 0)]] RWStructuredBuffer<half>        gCoopWeights;
[[vk::binding(3, 0)]] RWStructuredBuffer<half>        gCoopBiases;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainSyncCoopWeights(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint idx = tid.x;

    // 1. Copy padded weight matrices
    if (idx < pc.totalPaddedWeightElems) {
        uint accum = 0u;
        for (uint l = 0u; l < pc.numLayers; ++l) {
            CoopLayerMeta m = gCoopLayers[l];
            uint count = m.paddedOut * m.paddedIn;
            if (idx < accum + count) {
                uint local = idx - accum;
                uint r = local / m.paddedIn;
                uint c = local - r * m.paddedIn;
                float val = 0.0;
                if (r < m.outDim && c < m.inDim) {
                    val = gFloatParams[pc.netSrcParamOffset + m.srcWeightOffset + r * m.inDim + c];
                }
                gCoopWeights[pc.netDstWeightHalfOffset + m.dstWeightHalfOff + local] = half(val);
                break;
            }
            accum += count;
        }
    }

    // 2. Copy padded bias vectors
    if (idx < pc.totalPaddedBiasElems) {
        uint accum = 0u;
        for (uint l = 0u; l < pc.numLayers; ++l) {
            CoopLayerMeta m = gCoopLayers[l];
            uint count = m.paddedOut;
            if (idx < accum + count) {
                uint local = idx - accum;
                float val = 0.0;
                if (m.useBias != 0u && local < m.outDim) {
                    val = gFloatParams[pc.netSrcParamOffset + m.srcBiasOffset + local];
                }
                gCoopBiases[pc.netDstBiasHalfOffset + m.dstBiasHalfOff + local] = half(val);
                break;
            }
            accum += count;
        }
    }
}
