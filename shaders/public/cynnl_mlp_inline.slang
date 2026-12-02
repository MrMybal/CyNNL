// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

module cynnl_mlp_inline;

import cynnl_common;

public struct CynnlLayerDesc {
    public uint inDim;
    public uint outDim;
    public uint weightOffset;      // Element offset in FP32/FP16 per-network buffer
    public uint biasOffset;        // Element offset in FP32/FP16 per-network buffer
    public uint activation;
    public uint useBias;
    public uint quantWeightByteOff;// Byte offset in INT8 weights (4-byte aligned rows)
    public uint quantScaleOffset;  // Float element offset in INT8 per-channel scales
    public uint quantRowStride;    // Padded row stride in bytes (multiple of 4)
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

// ===========================================================================
// Universal FP16 Inline MLP Evaluator (per-thread in registers, any Vulkan 1.3 GPU)
// ===========================================================================
public void cynnlMlpEvalFp16(
    uint numLayers,
    uint netMlpParamOffset,
    StructuredBuffer<CynnlLayerDesc> gLayers,
    ByteAddressBuffer gFp16Params,
    CynnlActivationParams actParams,
    inout float bufA[CYNNL_MAX_HIDDEN])
{
    float bufB[CYNNL_MAX_HIDDEN];

    for (uint l = 0u; l < numLayers; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        uint wBase = netMlpParamOffset + lay.weightOffset;
        uint bBase = netMlpParamOffset + lay.biasOffset;

        for (uint o = 0u; o < lay.outDim; ++o) {
            float acc = (lay.useBias != 0u) ? cynnlLoadHalfAsFloat(gFp16Params, bBase + o) : 0.0;
            uint rowHalfBase = wBase + o * lay.inDim;

            uint i = 0u;
            // Fast 2-half-per-word path when row start is even
            if ((rowHalfBase & 1u) == 0u) {
                for (; i + 1u < lay.inDim; i += 2u) {
                    float2 w2 = cynnlLoadHalf2AsFloat2(gFp16Params, rowHalfBase + i);
                    acc += w2.x * bufA[i] + w2.y * bufA[i + 1u];
                }
            }
            for (; i < lay.inDim; ++i) {
                float w = cynnlLoadHalfAsFloat(gFp16Params, rowHalfBase + i);
                acc += w * bufA[i];
            }

            bufB[o] = cynnlActivateForward(lay.activation, acc, actParams);
        }

        for (uint o = 0u; o < lay.outDim; ++o) {
            bufA[o] = bufB[o];
        }
    }
}

// ===========================================================================
// INT8 DP4a Inline MLP Evaluator (VK_KHR_shader_integer_dot_product)
// Exact match with CPU Int8Dp4aEmulated (per-channel weight scale + per-sample act scale)
// ===========================================================================
public void cynnlMlpEvalDp4a(
    uint numLayers,
    uint netQuantWeightByteOffset,
    uint netQuantScaleOffset,
    uint netBiasFloatOffset,
    StructuredBuffer<CynnlLayerDesc> gLayers,
    ByteAddressBuffer gInt8Weights,
    StructuredBuffer<float> gInt8Scales,
    StructuredBuffer<float> gMlpFloatParams,
    CynnlActivationParams actParams,
    inout float bufA[CYNNL_MAX_HIDDEN])
{
    float bufB[CYNNL_MAX_HIDDEN];
    uint xPacked[CYNNL_MAX_HIDDEN / 4u];

    for (uint l = 0u; l < numLayers; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        uint wByteBase = netQuantWeightByteOffset + lay.quantWeightByteOff;
        uint sBase = netQuantScaleOffset + lay.quantScaleOffset;
        uint bBase = netBiasFloatOffset + lay.biasOffset;

        // Symmetric per-sample activation quantization to INT8
        float maxAct = 0.0;
        for (uint i = 0u; i < lay.inDim; ++i) {
            maxAct = max(maxAct, abs(bufA[i]));
        }
        float actScale = (maxAct > 1e-8) ? (maxAct / 127.0) : 1.0;
        float invActScale = 1.0 / actScale;

        uint numVec4 = lay.quantRowStride >> 2u;
        for (uint kv = 0u; kv < numVec4; ++kv) {
            uint k = kv << 2u;
            int q0 = (k + 0u < lay.inDim) ? cynnlQuantizeInt8(bufA[k + 0u], invActScale) : 0;
            int q1 = (k + 1u < lay.inDim) ? cynnlQuantizeInt8(bufA[k + 1u], invActScale) : 0;
            int q2 = (k + 2u < lay.inDim) ? cynnlQuantizeInt8(bufA[k + 2u], invActScale) : 0;
            int q3 = (k + 3u < lay.inDim) ? cynnlQuantizeInt8(bufA[k + 3u], invActScale) : 0;
            xPacked[kv] = cynnlPackInt8x4(q0, q1, q2, q3);
        }

        for (uint o = 0u; o < lay.outDim; ++o) {
            int acc = 0;
            uint rowByteOff = wByteBase + o * lay.quantRowStride;
            for (uint kv = 0u; kv < numVec4; ++kv) {
                uint w4 = gInt8Weights.Load(rowByteOff + (kv << 2u));
                acc = dot4add_i8packed(w4, xPacked[kv], acc);
            }
            float y = float(acc) * (gInt8Scales[sBase + o] * actScale);
            if (lay.useBias != 0u) {
                y += gMlpFloatParams[bBase + o];
            }
            bufB[o] = cynnlActivateForward(lay.activation, y, actParams);
        }

        for (uint o = 0u; o < lay.outDim; ++o) {
            bufA[o] = bufB[o];
        }
    }
}
