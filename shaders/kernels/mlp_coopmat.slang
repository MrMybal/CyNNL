// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// High-occupancy VK_KHR_cooperative_matrix (16x16x16 FP16 Tensor Cores / WMMA / XMX)
// - For CYNNL_COOP_MAX_W == 64: single 4.5 KB groupshared buffer (rows padded by 8 halves) + compile-time unrolled
//   4-tile register accumulators (zero dynamic CoopMat array indexing, 12+ warps/SM!).
// - For CYNNL_COOP_MAX_W == 128: ping-pong 16 KB groupshared (zero register pressure).
// Pure cross-vendor KHR (zero NV-only cooperative matrix conversions).

module mlp_coopmat;

import cynnl;

using namespace linalg;

#ifndef CYNNL_COOP_MAX_W
#define CYNNL_COOP_MAX_W 128
#endif

static const uint kMaxCoopW = uint(CYNNL_COOP_MAX_W);

typealias MatA    = CoopMat<half,  MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB    = CoopMat<half,  MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatCH16 = CoopMat<half,  MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
typealias MatCF32 = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

struct CoopLayerMeta {
    uint inDim;
    uint outDim;
    uint paddedIn;
    uint paddedOut;
    uint srcWeightOffset;
    uint srcBiasOffset;
    uint dstWeightHalfOff;
    uint dstBiasHalfOff;
    uint optWeightByteOff;
    uint useBias;
    uint activation;
    uint pad0;
};

struct CoopMatPC {
    uint sampleCount;
    uint useIndirectCount;
    uint maxSamples;
    uint inputDim;
    uint paddedInputDim;
    uint hiddenWidth;
    uint outputDim;
    uint numLayers;
    uint netWeightHalfOffset;
    uint netBiasHalfOffset;
    uint netMlpParamOffset;
    uint lossType;
    uint needDEncoded;
    uint splitK;
    uint indirectCountOffsetU32;
    uint layerStrideSamples; // rows per layer plane in the activation caches (>= maxSamples, 32-aligned)
    float lossEpsilon;
    float huberDelta;
    uint deterministic;      // 1: write partials to gPartials (optim_ordered_reduce), no float atomics
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint actStride;          // halves per sample row: max(hidden, align16(outputDim), 16)
    float gradScale;         // CYNNL_LOSS_EXTERNAL only: scale applied to the host-supplied dL/dOut
    uint partialStride;      // deterministic mode: floats per split-K slice
    uint lossSlots;          // deterministic mode: loss partial slots before the first slice
};

[[vk::push_constant]]
ConstantBuffer<CoopMatPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CoopLayerMeta> gCoopLayers;
[[vk::binding(1, 0)]] RWStructuredBuffer<half>        gCoopWeights;
[[vk::binding(2, 0)]] StructuredBuffer<half>          gCoopBiases;
[[vk::binding(3, 0)]] StructuredBuffer<float>         gEncodedIn;
[[vk::binding(4, 0)]] RWStructuredBuffer<float>       gOutputsOrDEnc;
[[vk::binding(5, 0)]] StructuredBuffer<float>         gTargets;
[[vk::binding(6, 0)]] RWStructuredBuffer<half>        gEncodedHalf;
[[vk::binding(7, 0)]] RWStructuredBuffer<half>        gPreActsHalf;
[[vk::binding(8, 0)]] RWStructuredBuffer<half>        gPostActsHalf;
[[vk::binding(9, 0)]] RWStructuredBuffer<half>        gDPreActsHalf;
#ifdef CYNNL_USE_HW_FLOAT_ATOMIC
[[vk::binding(10, 0)]] RWStructuredBuffer<float>      gMlpGrads;
#else
[[vk::binding(10, 0)]] RWStructuredBuffer<uint>       gMlpGrads;
#endif
[[vk::binding(11, 0)]] RWStructuredBuffer<uint>       gLossAccumU32;
[[vk::binding(12, 0)]] StructuredBuffer<uint>         gIndirectCount;
[[vk::binding(13, 0)]] RWStructuredBuffer<float>      gPartials; // deterministic mode only

#if CYNNL_COOP_MAX_W <= 64
// Single 4.5 KB buffer (32 rows x (64 + 8) halves) -> 12+ warps/SM on RTX 3090!
groupshared half sBuf[32 * 72];
#else
// Ping-pong 16 KB for width 128 (zero register spill)
groupshared half sPing[32 * 128];
groupshared half sPong[32 * 128];
#endif

// Groupshared row stride: +8 halves (16 B) per row so consecutive rows start 4 banks apart; the
// 16x16 CoopMat loads/stores and the per-lane row accesses no longer pile onto the same banks.
// 64-wide variant: 32 x 72 halves (4.5 KB). 128-wide variant: the 2 x 8 KB ping-pong already fills
// the 16 KB Vulkan minimum, so rows are padded only while they still fit in 128 halves.
static const uint kSharedRowPad = 8u;
#if CYNNL_COOP_MAX_W <= 64
static const uint kSharedRowCap = 72u;
#else
static const uint kSharedRowCap = 128u;
#endif

uint sharedRowStride(uint rowHalves) {
    return (rowHalves + kSharedRowPad <= kSharedRowCap) ? (rowHalves + kSharedRowPad) : rowHalves;
}

uint actHalfStride() {
    return pc.actStride;
}

void addMlpGrad(uint idx, float delta, uint split) {
    if (pc.deterministic != 0u) {
        gPartials[pc.lossSlots + split * pc.partialStride + (idx - pc.netMlpParamOffset)] = delta;
        return;
    }
    if (delta == 0.0) return;
#ifdef CYNNL_USE_HW_FLOAT_ATOMIC
    InterlockedAdd(gMlpGrads[idx], delta);
#else
    cynnlAtomicAddFloat(gMlpGrads, idx, delta);
#endif
}

#if CYNNL_COOP_MAX_W <= 64
// In-place 4-tile register-accumulated GEMM (outer-K, zero dynamic CoopMat indexing!)
void gemmInPlaceW64(uint paddedIn, uint paddedOut, uint stride, uint wBase, bool transposeW) {
    MatCH16 a0_0 = MatCH16(half(0.0)), a1_0 = MatCH16(half(0.0));
    MatCH16 a0_1 = MatCH16(half(0.0)), a1_1 = MatCH16(half(0.0));
    MatCH16 a0_2 = MatCH16(half(0.0)), a1_2 = MatCH16(half(0.0));
    MatCH16 a0_3 = MatCH16(half(0.0)), a1_3 = MatCH16(half(0.0));

    for (uint kOff = 0u; kOff < paddedIn; kOff += 16u) {
        MatA mA0 = MatA.Load<CoopMatMatrixLayout.RowMajor>(sBuf, kOff, stride);
        MatA mA1 = MatA.Load<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + kOff, stride);

        // Tile 0 (cols 0..15)
        {
            MatB mB = transposeW
                ? MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 0u * paddedIn + kOff, paddedIn)
                : MatB.Load<CoopMatMatrixLayout.RowMajor>(gCoopWeights, wBase + kOff * paddedOut + 0u, paddedOut);
            a0_0 = coopMatMulAdd<half, false>(mA0, mB, a0_0);
            a1_0 = coopMatMulAdd<half, false>(mA1, mB, a1_0);
        }
        if (paddedOut >= 32u) {
            MatB mB = transposeW
                ? MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 16u * paddedIn + kOff, paddedIn)
                : MatB.Load<CoopMatMatrixLayout.RowMajor>(gCoopWeights, wBase + kOff * paddedOut + 16u, paddedOut);
            a0_1 = coopMatMulAdd<half, false>(mA0, mB, a0_1);
            a1_1 = coopMatMulAdd<half, false>(mA1, mB, a1_1);
        }
        if (paddedOut >= 48u) {
            MatB mB = transposeW
                ? MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 32u * paddedIn + kOff, paddedIn)
                : MatB.Load<CoopMatMatrixLayout.RowMajor>(gCoopWeights, wBase + kOff * paddedOut + 32u, paddedOut);
            a0_2 = coopMatMulAdd<half, false>(mA0, mB, a0_2);
            a1_2 = coopMatMulAdd<half, false>(mA1, mB, a1_2);
        }
        if (paddedOut >= 64u) {
            MatB mB = transposeW
                ? MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 48u * paddedIn + kOff, paddedIn)
                : MatB.Load<CoopMatMatrixLayout.RowMajor>(gCoopWeights, wBase + kOff * paddedOut + 48u, paddedOut);
            a0_3 = coopMatMulAdd<half, false>(mA0, mB, a0_3);
            a1_3 = coopMatMulAdd<half, false>(mA1, mB, a1_3);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    a0_0.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 0u, stride);
    a1_0.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 0u, stride);
    if (paddedOut >= 32u) {
        a0_1.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u, stride);
        a1_1.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 16u, stride);
    }
    if (paddedOut >= 48u) {
        a0_2.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 32u, stride);
        a1_2.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 32u, stride);
    }
    if (paddedOut >= 64u) {
        a0_3.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 48u, stride);
        a1_3.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 48u, stride);
    }
    GroupMemoryBarrierWithGroupSync();
}
#endif

// ===========================================================================
// 1. Fused CoopMat Inference
// ===========================================================================
[shader("compute")]
[numthreads(32, 1, 1)]
public void mainInferCoopMat(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint baseSample = cynnlLinearGroupIndex(gid) * 32u;
    if (baseSample >= count) {
        return;
    }

    uint lane = ltid.x;
    uint stride = sharedRowStride(max(pc.paddedInputDim, actHalfStride()));

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

#if CYNNL_COOP_MAX_W <= 64
    uint totalIn = 32u * pc.paddedInputDim;
    for (uint idx = lane; idx < totalIn; idx += 32u) {
        uint row = idx / pc.paddedInputDim;
        uint col = idx - row * pc.paddedInputDim;
        uint s = baseSample + row;
        float v = (s < count && col < pc.inputDim) ? gEncodedIn[s * pc.inputDim + col] : 0.0;
        sBuf[row * stride + col] = half(v);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint l = 0u; l < pc.numLayers; ++l) {
        CoopLayerMeta m = gCoopLayers[l];
        uint wBase = pc.netWeightHalfOffset + m.dstWeightHalfOff;
        uint bBase = pc.netBiasHalfOffset + m.dstBiasHalfOff;

        gemmInPlaceW64(m.paddedIn, m.paddedOut, stride, wBase, true);

        uint totalElems = 32u * m.paddedOut;
        for (uint idx = lane; idx < totalElems; idx += 32u) {
            uint row = idx / m.paddedOut;
            uint col = idx - row * m.paddedOut;
            uint sIdx = row * stride + col;
            float val = float(sBuf[sIdx]) + float(gCoopBiases[bBase + col]);
            val = (col < m.outDim) ? cynnlActivateForward(m.activation, val, ap) : 0.0;
            sBuf[sIdx] = half(val);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint totalOut = 32u * pc.outputDim;
    for (uint idx = lane; idx < totalOut; idx += 32u) {
        uint row = idx / pc.outputDim;
        uint col = idx - row * pc.outputDim;
        uint s = baseSample + row;
        if (s < count) {
            gOutputsOrDEnc[s * pc.outputDim + col] = float(sBuf[row * stride + col]);
        }
    }
#else
    uint totalIn = 32u * pc.paddedInputDim;
    for (uint idx = lane; idx < totalIn; idx += 32u) {
        uint row = idx / pc.paddedInputDim;
        uint col = idx - row * pc.paddedInputDim;
        uint s = baseSample + row;
        float v = (s < count && col < pc.inputDim) ? gEncodedIn[s * pc.inputDim + col] : 0.0;
        sPing[row * stride + col] = half(v);
    }
    GroupMemoryBarrierWithGroupSync();

    bool pingIsSrc = true;
    for (uint l = 0u; l < pc.numLayers; ++l) {
        CoopLayerMeta m = gCoopLayers[l];
        uint wBase = pc.netWeightHalfOffset + m.dstWeightHalfOff;
        uint bBase = pc.netBiasHalfOffset + m.dstBiasHalfOff;

        for (uint nOff = 0u; nOff < m.paddedOut; nOff += 16u) {
            MatCH16 acc0 = MatCH16(half(0.0));
            MatCH16 acc1 = MatCH16(half(0.0));
            for (uint kOff = 0u; kOff < m.paddedIn; kOff += 16u) {
                MatA a0 = pingIsSrc ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, kOff, stride)
                                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, kOff, stride);
                MatA a1 = pingIsSrc ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, 16u * stride + kOff, stride)
                                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, 16u * stride + kOff, stride);
                MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(
                    gCoopWeights, wBase + nOff * m.paddedIn + kOff, m.paddedIn);
                acc0 = coopMatMulAdd<half, false>(a0, b, acc0);
                acc1 = coopMatMulAdd<half, false>(a1, b, acc1);
            }
            if (pingIsSrc) {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPong, nOff, stride);
                acc1.Store<CoopMatMatrixLayout.RowMajor>(sPong, 16u * stride + nOff, stride);
            } else {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPing, nOff, stride);
                acc1.Store<CoopMatMatrixLayout.RowMajor>(sPing, 16u * stride + nOff, stride);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint totalElems = 32u * m.paddedOut;
        for (uint idx = lane; idx < totalElems; idx += 32u) {
            uint row = idx / m.paddedOut;
            uint col = idx - row * m.paddedOut;
            uint sIdx = row * stride + col;
            float val = float(pingIsSrc ? sPong[sIdx] : sPing[sIdx]) + float(gCoopBiases[bBase + col]);
            val = (col < m.outDim) ? cynnlActivateForward(m.activation, val, ap) : 0.0;
            if (pingIsSrc) sPong[sIdx] = half(val);
            else           sPing[sIdx] = half(val);
        }
        GroupMemoryBarrierWithGroupSync();
        pingIsSrc = !pingIsSrc;
    }

    uint totalOut = 32u * pc.outputDim;
    for (uint idx = lane; idx < totalOut; idx += 32u) {
        uint row = idx / pc.outputDim;
        uint col = idx - row * pc.outputDim;
        uint s = baseSample + row;
        if (s < count) {
            gOutputsOrDEnc[s * pc.outputDim + col] = float(pingIsSrc ? sPing[row * stride + col] : sPong[row * stride + col]);
        }
    }
#endif
}

// ===========================================================================
// 2. Fused CoopMat Training Forward
// ===========================================================================
[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTrainForwardCoopMat(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint baseSample = cynnlLinearGroupIndex(gid) * 32u;
    if (baseSample >= count) {
        return;
    }

    uint lane = ltid.x;
    uint aStride = actHalfStride();
    uint stride = sharedRowStride(max(pc.paddedInputDim, aStride));
    uint layerPlane = pc.layerStrideSamples * aStride;

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

#if CYNNL_COOP_MAX_W <= 64
    uint totalIn = 32u * pc.paddedInputDim;
    for (uint idx = lane; idx < totalIn; idx += 32u) {
        uint row = idx / pc.paddedInputDim;
        uint col = idx - row * pc.paddedInputDim;
        uint s = baseSample + row;
        float v = (s < count && col < pc.inputDim) ? gEncodedIn[s * pc.inputDim + col] : 0.0;
        half hv = half(v);
        sBuf[row * stride + col] = hv;
        if (s < pc.layerStrideSamples) gEncodedHalf[s * pc.paddedInputDim + col] = hv;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint l = 0u; l < pc.numLayers; ++l) {
        CoopLayerMeta m = gCoopLayers[l];
        uint wBase = pc.netWeightHalfOffset + m.dstWeightHalfOff;
        uint bBase = pc.netBiasHalfOffset + m.dstBiasHalfOff;

        gemmInPlaceW64(m.paddedIn, m.paddedOut, stride, wBase, true);

        uint totalElems = 32u * m.paddedOut;
        for (uint idx = lane; idx < totalElems; idx += 32u) {
            uint row = idx / m.paddedOut;
            uint col = idx - row * m.paddedOut;
            uint s = baseSample + row;
            uint sIdx = row * stride + col;
            float pre = float(sBuf[sIdx]) + float(gCoopBiases[bBase + col]);
            float post = (s < count && col < m.outDim) ? cynnlActivateForward(m.activation, pre, ap) : 0.0;
            half hPre = half(pre);
            half hPost = half(post);
            sBuf[sIdx] = hPost;
            if (s < pc.layerStrideSamples) {
                uint cacheIdx = l * layerPlane + s * aStride + col;
                gPreActsHalf[cacheIdx] = hPre;
                gPostActsHalf[cacheIdx] = hPost;
            }
            if (pc.lossType == CYNNL_LOSS_EXTERNAL && l + 1u == pc.numLayers && s < count && col < m.outDim) {
                gOutputsOrDEnc[s * pc.outputDim + col] = float(hPost); // split train API: forward outputs
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
#else
    uint totalIn = 32u * pc.paddedInputDim;
    for (uint idx = lane; idx < totalIn; idx += 32u) {
        uint row = idx / pc.paddedInputDim;
        uint col = idx - row * pc.paddedInputDim;
        uint s = baseSample + row;
        float v = (s < count && col < pc.inputDim) ? gEncodedIn[s * pc.inputDim + col] : 0.0;
        half hv = half(v);
        sPing[row * stride + col] = hv;
        if (s < pc.layerStrideSamples) gEncodedHalf[s * pc.paddedInputDim + col] = hv;
    }
    GroupMemoryBarrierWithGroupSync();

    bool pingIsSrc = true;
    for (uint l = 0u; l < pc.numLayers; ++l) {
        CoopLayerMeta m = gCoopLayers[l];
        uint wBase = pc.netWeightHalfOffset + m.dstWeightHalfOff;
        uint bBase = pc.netBiasHalfOffset + m.dstBiasHalfOff;

        for (uint nOff = 0u; nOff < m.paddedOut; nOff += 16u) {
            MatCH16 acc0 = MatCH16(half(0.0));
            MatCH16 acc1 = MatCH16(half(0.0));
            for (uint kOff = 0u; kOff < m.paddedIn; kOff += 16u) {
                MatA a0 = pingIsSrc ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, kOff, stride)
                                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, kOff, stride);
                MatA a1 = pingIsSrc ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, 16u * stride + kOff, stride)
                                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, 16u * stride + kOff, stride);
                MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(
                    gCoopWeights, wBase + nOff * m.paddedIn + kOff, m.paddedIn);
                acc0 = coopMatMulAdd<half, false>(a0, b, acc0);
                acc1 = coopMatMulAdd<half, false>(a1, b, acc1);
            }
            if (pingIsSrc) {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPong, nOff, stride);
                acc1.Store<CoopMatMatrixLayout.RowMajor>(sPong, 16u * stride + nOff, stride);
            } else {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPing, nOff, stride);
                acc1.Store<CoopMatMatrixLayout.RowMajor>(sPing, 16u * stride + nOff, stride);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint totalElems = 32u * m.paddedOut;
        for (uint idx = lane; idx < totalElems; idx += 32u) {
            uint row = idx / m.paddedOut;
            uint col = idx - row * m.paddedOut;
            uint s = baseSample + row;
            uint sIdx = row * stride + col;
            float pre = float(pingIsSrc ? sPong[sIdx] : sPing[sIdx]) + float(gCoopBiases[bBase + col]);
            float post = (s < count && col < m.outDim) ? cynnlActivateForward(m.activation, pre, ap) : 0.0;
            half hPre = half(pre);
            half hPost = half(post);
            if (pingIsSrc) sPong[sIdx] = hPost;
            else           sPing[sIdx] = hPost;
            if (s < pc.layerStrideSamples) {
                uint cacheIdx = l * layerPlane + s * aStride + col;
                gPreActsHalf[cacheIdx] = hPre;
                gPostActsHalf[cacheIdx] = hPost;
            }
            if (pc.lossType == CYNNL_LOSS_EXTERNAL && l + 1u == pc.numLayers && s < count && col < m.outDim) {
                gOutputsOrDEnc[s * pc.outputDim + col] = float(hPost); // split train API: forward outputs
            }
        }
        GroupMemoryBarrierWithGroupSync();
        pingIsSrc = !pingIsSrc;
    }
#endif
}

// ===========================================================================
// 3. Fused Loss + CoopMat Backward dX
// ===========================================================================
[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTrainBackwardDxCoopMat(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint baseSample = cynnlLinearGroupIndex(gid) * 32u;
    if (baseSample >= count) {
        return;
    }

    uint lane = ltid.x;
    uint aStride = actHalfStride();
    uint stride = sharedRowStride(max(pc.paddedInputDim, aStride));
    uint layerPlane = pc.layerStrideSamples * aStride;

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    uint s = baseSample + lane;
    bool active = (s < count);
    uint lastLayer = pc.numLayers - 1u;
    CoopLayerMeta lastMeta = gCoopLayers[lastLayer];

    float sampleLoss = 0.0;
    float invN = (count > 0u) ? (1.0 / float(count * pc.outputDim)) : 0.0;
    float stateScale = asfloat(gLossAccumU32[CYNNL_TRAIN_STATE_LOSS_SCALE]);
    float gradNorm = invN * stateScale;

    for (uint o = 0u; o < lastMeta.paddedOut; ++o) {
        float dPre = 0.0;
        if (active && o < pc.outputDim) {
            uint cacheIdx = lastLayer * layerPlane + s * aStride + o;
            float p = float(gPostActsHalf[cacheIdx]);
            float pre = float(gPreActsHalf[cacheIdx]);
            float t = gTargets[s * pc.outputDim + o];
            float diff = p - t;
            float lVal = 0.0;
            float dOut = 0.0;

            switch (pc.lossType) {
            case CYNNL_LOSS_L2:
                lVal = diff * diff;
                dOut = 2.0 * diff * gradNorm;
                break;
            case CYNNL_LOSS_RELATIVE_L2: {
                float denom = p * p + pc.lossEpsilon;
                lVal = (diff * diff) / denom;
                dOut = (2.0 * diff / denom) * gradNorm;
                break;
            }
            case CYNNL_LOSS_L1: {
                lVal = abs(diff);
                float sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
                dOut = sgn * gradNorm;
                break;
            }
            case CYNNL_LOSS_RELATIVE_L1: {
                float denom = abs(p) + pc.lossEpsilon;
                lVal = abs(diff) / denom;
                float sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
                dOut = (sgn / denom) * gradNorm;
                break;
            }
            case CYNNL_LOSS_EXTERNAL:
                dOut = t * pc.gradScale * stateScale; // t = host dL/dOut
                break;
            case CYNNL_LOSS_HUBER: {
                float absD = abs(diff);
                if (absD <= pc.huberDelta) {
                    lVal = 0.5 * diff * diff;
                    dOut = diff * gradNorm;
                } else {
                    lVal = pc.huberDelta * (absD - 0.5 * pc.huberDelta);
                    float sgn = (diff > 0.0) ? 1.0 : -1.0;
                    dOut = pc.huberDelta * sgn * gradNorm;
                }
                break;
            }
            default:
                break;
            }

            sampleLoss += lVal * invN;
            dPre = cynnlActivateBackward(lastMeta.activation, pre, dOut, ap);
        }
        half hDPre = half(dPre);
#if CYNNL_COOP_MAX_W <= 64
        sBuf[lane * stride + o] = hDPre;
#else
        sPing[lane * stride + o] = hDPre;
#endif
        if (s < pc.layerStrideSamples) {
            gDPreActsHalf[lastLayer * layerPlane + s * aStride + o] = hDPre;
        }
    }

    float warpLoss = WaveActiveSum(sampleLoss);
    if (pc.deterministic != 0u) {
        if (lane == 0u) gPartials[cynnlLinearGroupIndex(gid)] = warpLoss;
    } else if (lane == 0u && warpLoss != 0.0) {
        cynnlAtomicAddFloat(gLossAccumU32, CYNNL_TRAIN_STATE_LOSS, warpLoss);
    }
    GroupMemoryBarrierWithGroupSync();

#if CYNNL_COOP_MAX_W <= 64
    for (int lInt = int(pc.numLayers) - 1; lInt >= 0; --lInt) {
        uint l = uint(lInt);
        if (l == 0u && pc.needDEncoded == 0u) break;

        CoopLayerMeta m = gCoopLayers[l];
        uint wBase = pc.netWeightHalfOffset + m.dstWeightHalfOff;
        gemmInPlaceW64(m.paddedOut, m.paddedIn, stride, wBase, false);

        if (l > 0u) {
            uint prevL = l - 1u;
            CoopLayerMeta prevM = gCoopLayers[prevL];
            uint totalElems = 32u * prevM.paddedOut;
            for (uint idx = lane; idx < totalElems; idx += 32u) {
                uint row = idx / prevM.paddedOut;
                uint col = idx - row * prevM.paddedOut;
                uint smpl = baseSample + row;
                uint sIdx = row * stride + col;
                float dOut = float(sBuf[sIdx]);
                float dPrePrev = 0.0;
                if (smpl < count && col < prevM.outDim) {
                    float pre = float(gPreActsHalf[prevL * layerPlane + smpl * aStride + col]);
                    dPrePrev = cynnlActivateBackward(prevM.activation, pre, dOut, ap);
                }
                half hDPre = half(dPrePrev);
                sBuf[sIdx] = hDPre;
                if (smpl < pc.layerStrideSamples) {
                    gDPreActsHalf[prevL * layerPlane + smpl * aStride + col] = hDPre;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        } else if (pc.needDEncoded != 0u) {
            uint totalIn = 32u * pc.inputDim;
            for (uint idx = lane; idx < totalIn; idx += 32u) {
                uint row = idx / pc.inputDim;
                uint col = idx - row * pc.inputDim;
                uint smpl = baseSample + row;
                if (smpl < count) {
                    gOutputsOrDEnc[smpl * pc.inputDim + col] = float(sBuf[row * stride + col]);
                }
            }
        }
    }
#else
    bool pingIsSrc = true;
    for (int lInt = int(pc.numLayers) - 1; lInt >= 0; --lInt) {
        uint l = uint(lInt);
        if (l == 0u && pc.needDEncoded == 0u) break;

        CoopLayerMeta m = gCoopLayers[l];
        uint wBase = pc.netWeightHalfOffset + m.dstWeightHalfOff;

        for (uint nOff = 0u; nOff < m.paddedIn; nOff += 16u) {
            MatCH16 acc0 = MatCH16(half(0.0));
            MatCH16 acc1 = MatCH16(half(0.0));
            for (uint kOff = 0u; kOff < m.paddedOut; kOff += 16u) {
                MatA a0 = pingIsSrc ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, kOff, stride)
                                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, kOff, stride);
                MatA a1 = pingIsSrc ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, 16u * stride + kOff, stride)
                                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, 16u * stride + kOff, stride);
                MatB b = MatB.Load<CoopMatMatrixLayout.RowMajor>(
                    gCoopWeights, wBase + kOff * m.paddedIn + nOff, m.paddedIn);
                acc0 = coopMatMulAdd<half, false>(a0, b, acc0);
                acc1 = coopMatMulAdd<half, false>(a1, b, acc1);
            }
            if (pingIsSrc) {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPong, nOff, stride);
                acc1.Store<CoopMatMatrixLayout.RowMajor>(sPong, 16u * stride + nOff, stride);
            } else {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPing, nOff, stride);
                acc1.Store<CoopMatMatrixLayout.RowMajor>(sPing, 16u * stride + nOff, stride);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (l > 0u) {
            uint prevL = l - 1u;
            CoopLayerMeta prevM = gCoopLayers[prevL];
            uint totalElems = 32u * prevM.paddedOut;
            for (uint idx = lane; idx < totalElems; idx += 32u) {
                uint row = idx / prevM.paddedOut;
                uint col = idx - row * prevM.paddedOut;
                uint smpl = baseSample + row;
                uint sIdx = row * stride + col;
                float dOut = float(pingIsSrc ? sPong[sIdx] : sPing[sIdx]);
                float dPrePrev = 0.0;
                if (smpl < count && col < prevM.outDim) {
                    float pre = float(gPreActsHalf[prevL * layerPlane + smpl * aStride + col]);
                    dPrePrev = cynnlActivateBackward(prevM.activation, pre, dOut, ap);
                }
                half hDPre = half(dPrePrev);
                if (pingIsSrc) sPong[sIdx] = hDPre;
                else           sPing[sIdx] = hDPre;
                if (smpl < pc.layerStrideSamples) {
                    gDPreActsHalf[prevL * layerPlane + smpl * aStride + col] = hDPre;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            pingIsSrc = !pingIsSrc;
        } else if (pc.needDEncoded != 0u) {
            uint totalIn = 32u * pc.inputDim;
            for (uint idx = lane; idx < totalIn; idx += 32u) {
                uint row = idx / pc.inputDim;
                uint col = idx - row * pc.inputDim;
                uint smpl = baseSample + row;
                if (smpl < count) {
                    gOutputsOrDEnc[smpl * pc.inputDim + col] =
                        float(pingIsSrc ? sPong[row * stride + col] : sPing[row * stride + col]);
                }
            }
        }
    }
#endif
}

// ===========================================================================
// 4. Split-K Register-Tiled CoopMat Backward dW & dB GEMM (FP16 -> FP32 Tensor Cores!)
//    Each subgroup computes a 32x32 block (2x2 = 4 MatCF32 tiles) per layer slice.
//    Avoids uninitialized CoopMat vars & CoopMat function params for strict AMD/Intel compat.
//    Grid: (ceil(maxOut/32), ceil(maxIn/32), numLayers * splitK)
// ===========================================================================
groupshared float sDwTileF32[256];

void flushDwSharedTile(uint nOff, uint kOff, CoopLayerMeta m, uint wGradBase, uint lane, uint split) {
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = lane; idx < 256u; idx += 32u) {
        uint r = idx >> 4u;
        uint c = idx & 15u;
        uint globalR = nOff + r;
        uint globalC = kOff + c;
        if (globalR < m.outDim && globalC < m.inDim) {
            addMlpGrad(wGradBase + globalR * m.inDim + globalC, sDwTileF32[idx], split);
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTrainBackwardDwCoopMat(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    if (count == 0u) {
        return;
    }

    uint layerIdx = gid.z / pc.splitK;
    uint splitIdx = gid.z - layerIdx * pc.splitK;
    if (layerIdx >= pc.numLayers) {
        return;
    }

    CoopLayerMeta m = gCoopLayers[layerIdx];
    uint nBase = gid.x * 32u;
    uint kBase = gid.y * 32u;
    if (nBase >= m.paddedOut || kBase >= m.paddedIn) {
        return;
    }

    uint totalMBlocks = (count + 15u) / 16u;
    uint blocksPerSplit = (totalMBlocks + pc.splitK - 1u) / pc.splitK;
    uint mBlockBegin = splitIdx * blocksPerSplit;
    uint mBlockEnd = min(totalMBlocks, mBlockBegin + blocksPerSplit);
    if (mBlockBegin >= mBlockEnd) {
        return;
    }

    uint aStride = actHalfStride();
    uint layerPlane = pc.layerStrideSamples * aStride;
    uint dPreLayerBase = layerIdx * layerPlane;
    uint inLayerBase = (layerIdx > 0u) ? ((layerIdx - 1u) * layerPlane) : 0u;
    uint inStride = (layerIdx > 0u) ? aStride : pc.paddedInputDim;

    bool hasN1 = (nBase + 16u < m.paddedOut);
    bool hasK1 = (kBase + 16u < m.paddedIn);

    MatCF32 c00 = MatCF32(0.0), c01 = MatCF32(0.0);
    MatCF32 c10 = MatCF32(0.0), c11 = MatCF32(0.0);

    for (uint mb = mBlockBegin; mb < mBlockEnd; ++mb) {
        uint sBase = mb * 16u;
        MatA a0 = MatA.Load<CoopMatMatrixLayout.ColumnMajor>(
            gDPreActsHalf, dPreLayerBase + sBase * aStride + nBase, aStride);
        MatA a1 = hasN1
            ? MatA.Load<CoopMatMatrixLayout.ColumnMajor>(
                gDPreActsHalf, dPreLayerBase + sBase * aStride + (nBase + 16u), aStride)
            : MatA(half(0.0));

        MatB b0 = (layerIdx == 0u)
            ? MatB.Load<CoopMatMatrixLayout.RowMajor>(gEncodedHalf, sBase * inStride + kBase, inStride)
            : MatB.Load<CoopMatMatrixLayout.RowMajor>(gPostActsHalf, inLayerBase + sBase * inStride + kBase, inStride);
        c00 = coopMatMulAdd<float, false>(a0, b0, c00);
        if (hasN1) c10 = coopMatMulAdd<float, false>(a1, b0, c10);

        if (hasK1) {
            MatB b1 = (layerIdx == 0u)
                ? MatB.Load<CoopMatMatrixLayout.RowMajor>(gEncodedHalf, sBase * inStride + (kBase + 16u), inStride)
                : MatB.Load<CoopMatMatrixLayout.RowMajor>(gPostActsHalf, inLayerBase + sBase * inStride + (kBase + 16u), inStride);
            c01 = coopMatMulAdd<float, false>(a0, b1, c01);
            if (hasN1) c11 = coopMatMulAdd<float, false>(a1, b1, c11);
        }
    }

    uint lane = ltid.x;
    uint wGradBase = pc.netMlpParamOffset + m.srcWeightOffset;
    c00.Store<CoopMatMatrixLayout.RowMajor>(sDwTileF32, 0u, 16u);
    flushDwSharedTile(nBase, kBase, m, wGradBase, lane, splitIdx);
    if (hasK1) {
        c01.Store<CoopMatMatrixLayout.RowMajor>(sDwTileF32, 0u, 16u);
        flushDwSharedTile(nBase, kBase + 16u, m, wGradBase, lane, splitIdx);
    }
    if (hasN1) {
        c10.Store<CoopMatMatrixLayout.RowMajor>(sDwTileF32, 0u, 16u);
        flushDwSharedTile(nBase + 16u, kBase, m, wGradBase, lane, splitIdx);
        if (hasK1) {
            c11.Store<CoopMatMatrixLayout.RowMajor>(sDwTileF32, 0u, 16u);
            flushDwSharedTile(nBase + 16u, kBase + 16u, m, wGradBase, lane, splitIdx);
        }
    }

    // Bias gradient (computed once per 32-row block by kBase == 0 subgroup)
    if (kBase == 0u && m.useBias != 0u) {
        uint globalR = nBase + lane;
        if (globalR < m.outDim) {
            float sumB = 0.0;
            uint sStart = mBlockBegin * 16u;
            uint sEnd = min(count, mBlockEnd * 16u);
            for (uint s = sStart; s < sEnd; ++s) {
                sumB += float(gDPreActsHalf[dPreLayerBase + s * aStride + globalR]);
            }
            addMlpGrad(pc.netMlpParamOffset + m.srcBiasOffset + globalR, sumB, splitIdx);
        }
    }
}
