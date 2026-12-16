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
public void cynnlMlpEvalFp16<TLayers : ICynnlArray<CynnlLayerDesc>, TFp16Params : ICynnlBytes>(
    uint numLayers,
    uint netMlpParamOffset,
    TLayers gLayers,
    TFp16Params gFp16Params,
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
public void cynnlMlpEvalDp4a<TLayers : ICynnlArray<CynnlLayerDesc>, TInt8Weights : ICynnlBytes, TInt8Scales : ICynnlArray<float>, TMlpFloatParams : ICynnlArray<float>>(
    uint numLayers,
    uint netQuantWeightByteOffset,
    uint netQuantScaleOffset,
    uint netBiasFloatOffset,
    TLayers gLayers,
    TInt8Weights gInt8Weights,
    TInt8Scales gInt8Scales,
    TMlpFloatParams gMlpFloatParams,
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

// ===========================================================================
// Fixed hidden width evaluators (roadmap P1)
// ===========================================================================
// cynnlMlpEvalFp16W<W> / cynnlMlpEvalDp4aW<W> evaluate the same networks as cynnlMlpEvalFp16 /
// cynnlMlpEvalDp4a with the hidden width W fixed at compile time: the hidden activations live in
// float[W] arrays that are only indexed by constants (register resident) and every loop over a
// hidden vector is unrolled. The first layer (runtime input width) and the output layer (runtime
// output width) keep a runtime loop on that side. The arithmetic is the one of the dynamic
// evaluators (same accumulation order, same half -> float conversions, same INT8 rounding), so
// the outputs are bit-identical.
//
// Preconditions, checked by cynnlMlpFp16FixedWidthOk / cynnlMlpDp4aFixedWidthOk (which the
// cynnlMlpEval*Auto dispatchers call before choosing a variant; every VkNetwork satisfies them):
//   numLayers >= 2, layers [0, numLayers - 1) have outDim == W, layers [1, numLayers) have
//   inDim == W, and for those layers
//     FP16: netMlpParamOffset + weightOffset is even (rows are read two halves per 32-bit load),
//     DP4a: quantRowStride == W.
// On return bufA[0, outDim of the last layer) holds the network output; the entries beyond it are
// unspecified (the dynamic evaluators leave stale hidden values there).
//
// W may be 16, 32, 48, 64, 80, 96, 112 or 128 (every hidden width VkNetwork accepts).

// True when hiddenWidth is a valid W for cynnlMlpEvalFp16W / cynnlMlpEvalDp4aW.
public bool cynnlMlpIsFixedWidth(uint hiddenWidth) {
    return (hiddenWidth >= 16u) && (hiddenWidth <= CYNNL_MAX_HIDDEN) && ((hiddenWidth & 15u) == 0u);
}

// Shape checks shared by both paths (see the preconditions above).
bool cynnlMlpFixedWidthShapeOk<TLayers : ICynnlArray<CynnlLayerDesc>>(uint hiddenWidth, uint numLayers, TLayers gLayers) {
    if (!cynnlMlpIsFixedWidth(hiddenWidth) || numLayers < 2u) {
        return false;
    }
    for (uint l = 0u; l < numLayers; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        if ((l + 1u < numLayers) && (lay.outDim != hiddenWidth)) {
            return false;
        }
        if ((l > 0u) && (lay.inDim != hiddenWidth)) {
            return false;
        }
    }
    return true;
}

// True when cynnlMlpEvalFp16W<hiddenWidth> may evaluate this network.
public bool cynnlMlpFp16FixedWidthOk<TLayers : ICynnlArray<CynnlLayerDesc>>(
    uint hiddenWidth,
    uint numLayers,
    uint netMlpParamOffset,
    TLayers gLayers)
{
    if (!cynnlMlpFixedWidthShapeOk(hiddenWidth, numLayers, gLayers)) {
        return false;
    }
    for (uint l = 1u; l < numLayers; ++l) {
        if (((netMlpParamOffset + gLayers[l].weightOffset) & 1u) != 0u) {
            return false;
        }
    }
    return true;
}

// True when cynnlMlpEvalDp4aW<hiddenWidth> may evaluate this network.
public bool cynnlMlpDp4aFixedWidthOk<TLayers : ICynnlArray<CynnlLayerDesc>>(
    uint hiddenWidth,
    uint numLayers,
    TLayers gLayers)
{
    if (!cynnlMlpFixedWidthShapeOk(hiddenWidth, numLayers, gLayers)) {
        return false;
    }
    for (uint l = 1u; l < numLayers; ++l) {
        if (gLayers[l].quantRowStride != hiddenWidth) {
            return false;
        }
    }
    return true;
}

// acc + dot(row, x) for one FP16 weight row of W halves starting at an even half index, two halves
// per 32-bit load: the even-row path of cynnlMlpEvalFp16, operation for operation.
float cynnlFp16RowDotFixed<int W, TFp16Params : ICynnlBytes>(TFp16Params gFp16Params, uint rowHalfBase, float acc, float x[W]) {
    [ForceUnroll]
    for (int j = 0; j < W / 2; ++j) {
        uint word = gFp16Params.Load((rowHalfBase + uint(2 * j)) * 2u);
        float2 w2 = float2(f16tof32(word & 0xFFFFu), f16tof32(word >> 16u));
        acc += w2.x * x[2 * j] + w2.y * x[2 * j + 1];
    }
    return acc;
}

public void cynnlMlpEvalFp16W<int W, TLayers : ICynnlArray<CynnlLayerDesc>, TFp16Params : ICynnlBytes>(
    uint numLayers,
    uint netMlpParamOffset,
    TLayers gLayers,
    TFp16Params gFp16Params,
    CynnlActivationParams actParams,
    inout float bufA[CYNNL_MAX_HIDDEN])
{
    float h[W];     // current hidden activations (constant indices only)
    float hNext[W]; // outputs of the layer being evaluated (runtime output loop)

    // Layer 0: runtime input width -> W, the code of cynnlMlpEvalFp16.
    {
        CynnlLayerDesc lay = gLayers[0];
        uint wBase = netMlpParamOffset + lay.weightOffset;
        uint bBase = netMlpParamOffset + lay.biasOffset;

        for (uint o = 0u; o < uint(W); ++o) {
            float acc = (lay.useBias != 0u) ? cynnlLoadHalfAsFloat(gFp16Params, bBase + o) : 0.0;
            uint rowHalfBase = wBase + o * lay.inDim;

            uint i = 0u;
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

            hNext[o] = cynnlActivateForward(lay.activation, acc, actParams);
        }
        [ForceUnroll]
        for (int i = 0; i < W; ++i) {
            h[i] = hNext[i];
        }
    }

    // Hidden layers (W -> W) and the output layer (W -> runtime output width).
    for (uint l = 1u; l < numLayers; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        uint wBase = netMlpParamOffset + lay.weightOffset;
        uint bBase = netMlpParamOffset + lay.biasOffset;
        bool isOutput = (l + 1u == numLayers);
        uint outDim = isOutput ? lay.outDim : uint(W);

        for (uint o = 0u; o < outDim; ++o) {
            float acc = (lay.useBias != 0u) ? cynnlLoadHalfAsFloat(gFp16Params, bBase + o) : 0.0;
            acc = cynnlFp16RowDotFixed<W>(gFp16Params, wBase + o * uint(W), acc, h);
            float y = cynnlActivateForward(lay.activation, acc, actParams);
            if (isOutput) {
                bufA[o] = y;
            } else {
                hNext[o] = y;
            }
        }
        if (!isOutput) {
            [ForceUnroll]
            for (int i = 0; i < W; ++i) {
                h[i] = hNext[i];
            }
        }
    }
}

public void cynnlMlpEvalDp4aW<int W, TLayers : ICynnlArray<CynnlLayerDesc>, TInt8Weights : ICynnlBytes, TInt8Scales : ICynnlArray<float>, TMlpFloatParams : ICynnlArray<float>>(
    uint numLayers,
    uint netQuantWeightByteOffset,
    uint netQuantScaleOffset,
    uint netBiasFloatOffset,
    TLayers gLayers,
    TInt8Weights gInt8Weights,
    TInt8Scales gInt8Scales,
    TMlpFloatParams gMlpFloatParams,
    CynnlActivationParams actParams,
    inout float bufA[CYNNL_MAX_HIDDEN])
{
    float h[W];     // current hidden activations (constant indices only)
    float hNext[W]; // outputs of the layer being evaluated (runtime output loop)

    // Layer 0: runtime input width -> W, the code of cynnlMlpEvalDp4a.
    {
        uint xPacked0[CYNNL_MAX_HIDDEN / 4u];
        CynnlLayerDesc lay = gLayers[0];
        uint wByteBase = netQuantWeightByteOffset + lay.quantWeightByteOff;
        uint sBase = netQuantScaleOffset + lay.quantScaleOffset;
        uint bBase = netBiasFloatOffset + lay.biasOffset;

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
            xPacked0[kv] = cynnlPackInt8x4(q0, q1, q2, q3);
        }

        for (uint o = 0u; o < uint(W); ++o) {
            int acc = 0;
            uint rowByteOff = wByteBase + o * lay.quantRowStride;
            for (uint kv = 0u; kv < numVec4; ++kv) {
                uint w4 = gInt8Weights.Load(rowByteOff + (kv << 2u));
                acc = dot4add_i8packed(w4, xPacked0[kv], acc);
            }
            float y = float(acc) * (gInt8Scales[sBase + o] * actScale);
            if (lay.useBias != 0u) {
                y += gMlpFloatParams[bBase + o];
            }
            hNext[o] = cynnlActivateForward(lay.activation, y, actParams);
        }
        [ForceUnroll]
        for (int i = 0; i < W; ++i) {
            h[i] = hNext[i];
        }
    }

    // Hidden layers (W -> W) and the output layer (W -> runtime output width).
    uint xPacked[W / 4];
    for (uint l = 1u; l < numLayers; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        uint wByteBase = netQuantWeightByteOffset + lay.quantWeightByteOff;
        uint sBase = netQuantScaleOffset + lay.quantScaleOffset;
        uint bBase = netBiasFloatOffset + lay.biasOffset;
        bool isOutput = (l + 1u == numLayers);
        uint outDim = isOutput ? lay.outDim : uint(W);

        // Symmetric per-sample activation quantization to INT8
        float maxAct = 0.0;
        [ForceUnroll]
        for (int i = 0; i < W; ++i) {
            maxAct = max(maxAct, abs(h[i]));
        }
        float actScale = (maxAct > 1e-8) ? (maxAct / 127.0) : 1.0;
        float invActScale = 1.0 / actScale;

        [ForceUnroll]
        for (int kv = 0; kv < W / 4; ++kv) {
            xPacked[kv] = cynnlPackInt8x4(cynnlQuantizeInt8(h[4 * kv + 0], invActScale),
                                          cynnlQuantizeInt8(h[4 * kv + 1], invActScale),
                                          cynnlQuantizeInt8(h[4 * kv + 2], invActScale),
                                          cynnlQuantizeInt8(h[4 * kv + 3], invActScale));
        }

        for (uint o = 0u; o < outDim; ++o) {
            int acc = 0;
            uint rowByteOff = wByteBase + o * uint(W);
            [ForceUnroll]
            for (int kv = 0; kv < W / 4; ++kv) {
                uint w4 = gInt8Weights.Load(rowByteOff + uint(4 * kv));
                acc = dot4add_i8packed(w4, xPacked[kv], acc);
            }
            float y = float(acc) * (gInt8Scales[sBase + o] * actScale);
            if (lay.useBias != 0u) {
                y += gMlpFloatParams[bBase + o];
            }
            y = cynnlActivateForward(lay.activation, y, actParams);
            if (isOutput) {
                bufA[o] = y;
            } else {
                hNext[o] = y;
            }
        }
        if (!isOutput) {
            [ForceUnroll]
            for (int i = 0; i < W; ++i) {
                h[i] = hNext[i];
            }
        }
    }
}

// ===========================================================================
// Dispatchers: fixed-width variant for hiddenWidth when the network satisfies its preconditions,
// otherwise the dynamic evaluator. Same signature as the dynamic evaluators plus hiddenWidth
// (CynnlInlineEvalDesc.hiddenWidth, or gLayers[0].outDim for a network with numLayers >= 2).
//
// A shader that calls a dispatcher contains every variant it switches over, and the driver
// allocates registers for the most demanding one, which lowers the occupancy of every width.
// Measured on an RTX 3090 (cynnl-bench, fused and unfused batch kernels):
//   FP16: the eight widths are faster than the dynamic evaluator, up to 7x at 128;
//   DP4a: with the 80..128 variants in the switch, widths 16 and 32 ran 10-30 % slower than the
//         dynamic evaluator, so the DP4a dispatcher stops at CYNNL_MLP_DP4A_AUTO_MAX_WIDTH and
//         wider networks use cynnlMlpEvalDp4a.
// Call cynnlMlpEvalFp16W<W> / cynnlMlpEvalDp4aW<W> directly when W is fixed in your shader.
//
// CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT (compile-time define, default 128) lowers the widest fixed-width
// FP16 variant the dispatcher holds: -DCYNNL_MLP_FP16_AUTO_WIDTH_LIMIT=64 keeps 16..64. Every call
// site of cynnlMlpEvalFp16Auto is a copy of its variants and of the dynamic evaluator, and the
// variants above 64 are the largest: a path tracer with three networks of width 64 at most went
// from 1 350 840 to 873 308 bytes of SPIR-V with the limit at 64 (Cyngine, 2026-12-12). A wider
// network is still evaluated, by the dynamic evaluator, with the same result.
// ===========================================================================
#ifndef CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT
#define CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT 128
#endif
public static const uint CYNNL_MLP_FP16_AUTO_MAX_WIDTH = CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT;
public static const uint CYNNL_MLP_DP4A_AUTO_MAX_WIDTH = 64u;

public void cynnlMlpEvalFp16Auto<TLayers : ICynnlArray<CynnlLayerDesc>, TFp16Params : ICynnlBytes>(
    uint hiddenWidth,
    uint numLayers,
    uint netMlpParamOffset,
    TLayers gLayers,
    TFp16Params gFp16Params,
    CynnlActivationParams actParams,
    inout float bufA[CYNNL_MAX_HIDDEN])
{
    if ((hiddenWidth <= CYNNL_MLP_FP16_AUTO_MAX_WIDTH) &&
        cynnlMlpFp16FixedWidthOk(hiddenWidth, numLayers, netMlpParamOffset, gLayers)) {
        switch (hiddenWidth) {
        case 16u:  cynnlMlpEvalFp16W<16>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#if CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT >= 32
        case 32u:  cynnlMlpEvalFp16W<32>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#endif
#if CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT >= 48
        case 48u:  cynnlMlpEvalFp16W<48>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#endif
#if CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT >= 64
        case 64u:  cynnlMlpEvalFp16W<64>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#endif
#if CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT >= 80
        case 80u:  cynnlMlpEvalFp16W<80>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#endif
#if CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT >= 96
        case 96u:  cynnlMlpEvalFp16W<96>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#endif
#if CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT >= 112
        case 112u: cynnlMlpEvalFp16W<112>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#endif
#if CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT >= 128
        case 128u: cynnlMlpEvalFp16W<128>(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA); return;
#endif
        default: break;
        }
    }
    cynnlMlpEvalFp16(numLayers, netMlpParamOffset, gLayers, gFp16Params, actParams, bufA);
}

// cynnlMlpEvalDp4aAuto with an explicit bound on the widths it switches over (up to 128). Use a
// bound above CYNNL_MLP_DP4A_AUTO_MAX_WIDTH only when hiddenWidth is a compile-time or
// specialization constant, so that the driver keeps a single variant (VkNetwork's DP4a kernels
// do this).
public void cynnlMlpEvalDp4aAutoUpTo<TLayers : ICynnlArray<CynnlLayerDesc>, TInt8Weights : ICynnlBytes, TInt8Scales : ICynnlArray<float>, TMlpFloatParams : ICynnlArray<float>>(
    uint hiddenWidth,
    uint maxAutoWidth,
    uint numLayers,
    uint netQuantWeightByteOffset,
    uint netQuantScaleOffset,
    uint netBiasFloatOffset,
    TLayers gLayers,
    TInt8Weights gInt8Weights,
    TInt8Scales gInt8Scales,
    TMlpFloatParams gMlpFloatParams,
    CynnlActivationParams actParams,
    inout float bufA[CYNNL_MAX_HIDDEN])
{
    if ((hiddenWidth <= maxAutoWidth) && cynnlMlpDp4aFixedWidthOk(hiddenWidth, numLayers, gLayers)) {
        switch (hiddenWidth) {
        case 16u:  cynnlMlpEvalDp4aW<16>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        case 32u:  cynnlMlpEvalDp4aW<32>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        case 48u:  cynnlMlpEvalDp4aW<48>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        case 64u:  cynnlMlpEvalDp4aW<64>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        case 80u:  cynnlMlpEvalDp4aW<80>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        case 96u:  cynnlMlpEvalDp4aW<96>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        case 112u: cynnlMlpEvalDp4aW<112>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        case 128u: cynnlMlpEvalDp4aW<128>(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA); return;
        default: break;
        }
    }
    cynnlMlpEvalDp4a(numLayers, netQuantWeightByteOffset, netQuantScaleOffset, netBiasFloatOffset,
                     gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams, actParams, bufA);
}

public void cynnlMlpEvalDp4aAuto<TLayers : ICynnlArray<CynnlLayerDesc>, TInt8Weights : ICynnlBytes, TInt8Scales : ICynnlArray<float>, TMlpFloatParams : ICynnlArray<float>>(
    uint hiddenWidth,
    uint numLayers,
    uint netQuantWeightByteOffset,
    uint netQuantScaleOffset,
    uint netBiasFloatOffset,
    TLayers gLayers,
    TInt8Weights gInt8Weights,
    TInt8Scales gInt8Scales,
    TMlpFloatParams gMlpFloatParams,
    CynnlActivationParams actParams,
    inout float bufA[CYNNL_MAX_HIDDEN])
{
    cynnlMlpEvalDp4aAutoUpTo(hiddenWidth, CYNNL_MLP_DP4A_AUTO_MAX_WIDTH, numLayers, netQuantWeightByteOffset,
                             netQuantScaleOffset, netBiasFloatOffset, gLayers, gInt8Weights, gInt8Scales,
                             gMlpFloatParams, actParams, bufA);
}
