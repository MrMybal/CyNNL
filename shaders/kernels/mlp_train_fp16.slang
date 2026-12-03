// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Universal Vulkan 1.3 MLP Training Forward & Backward kernels.
// Uses 16-thread workgroups with 16 KB groupshared memory (guaranteed minimum on all
// Vulkan 1.3 devices, including Lavapipe and ARM64) for 16x fewer global atomics.

module mlp_train_fp16;

import cynnl;

struct TrainMlpPC {
    uint sampleCount;
    uint useIndirectCount;
    uint maxSamples;
    uint inputDim;
    uint hiddenWidth;
    uint outputDim;
    uint numLayers;
    uint netMlpParamOffset;
    uint lossType;
    uint needDEncoded;
    uint indirectCountOffsetU32;
    uint pad0;
    float lossEpsilon;
    float huberDelta;
    float gradScale;      // CYNNL_LOSS_EXTERNAL only (the loss scale comes from the train state)
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

[[vk::push_constant]]
ConstantBuffer<TrainMlpPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(1, 0)]] StructuredBuffer<float>          gMlpMaster;
[[vk::binding(2, 0)]] StructuredBuffer<float>          gEncodedIn;
[[vk::binding(3, 0)]] StructuredBuffer<float>          gTargets;
[[vk::binding(4, 0)]] RWStructuredBuffer<float>        gPreActs;   // [numLayers * maxSamples * actStride]
[[vk::binding(5, 0)]] RWStructuredBuffer<float>        gPostActs;  // [numLayers * maxSamples * actStride]
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>         gMlpGradsU32;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>        gDEncodedOut;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint>         gLossAccumU32;
[[vk::binding(9, 0)]] StructuredBuffer<uint>           gIndirectCount;

// Act storage stride per sample per layer = max(hiddenWidth, outputDim)
uint actLayerStride() {
    return max(pc.hiddenWidth, pc.outputDim);
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainTrainForward(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    float curIn[CYNNL_MAX_HIDDEN];
    uint inBase = s * pc.inputDim;
    for (uint i = 0u; i < pc.inputDim; ++i) {
        curIn[i] = gEncodedIn[inBase + i];
    }

    uint stride = actLayerStride();
    uint layerPlane = pc.maxSamples * stride;

    for (uint l = 0u; l < pc.numLayers; ++l) {
        CynnlLayerDesc lay = gLayers[l];
        uint wBase = pc.netMlpParamOffset + lay.weightOffset;
        uint bBase = pc.netMlpParamOffset + lay.biasOffset;
        uint cacheBase = l * layerPlane + s * stride;

        float nextIn[CYNNL_MAX_HIDDEN];
        for (uint o = 0u; o < lay.outDim; ++o) {
            float acc = (lay.useBias != 0u) ? gMlpMaster[bBase + o] : 0.0;
            uint rowBase = wBase + o * lay.inDim;
            for (uint i = 0u; i < lay.inDim; ++i) {
                acc += gMlpMaster[rowBase + i] * curIn[i];
            }
            float post = cynnlActivateForward(lay.activation, acc, ap);
            gPreActs[cacheBase + o] = acc;
            gPostActs[cacheBase + o] = post;
            nextIn[o] = post;
            if (pc.lossType == CYNNL_LOSS_EXTERNAL && l + 1u == pc.numLayers) {
                gDEncodedOut[s * pc.outputDim + o] = post; // split train API: forward outputs
            }
        }
        for (uint o = 0u; o < lay.outDim; ++o) {
            curIn[o] = nextIn[o];
        }
    }
}

// 16 KB exact groupshared (8 KB + 8 KB) -> safe on every Vulkan 1.3 GPU & Lavapipe
groupshared float sIn[16][CYNNL_MAX_HIDDEN];
groupshared float sGrad[16][CYNNL_MAX_HIDDEN];

[shader("compute")]
[numthreads(16, 1, 1)]
public void mainTrainBackward(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint lane = ltid.x;
    uint s = cynnlLinearGroupIndex(gid) * 16u + lane;
    bool active = (s < count);

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    uint stride = actLayerStride();
    uint layerPlane = pc.maxSamples * stride;

    // 1. Compute Loss & dPred for active samples
    float sampleLoss = 0.0;
    float curDOut[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < pc.outputDim; ++i) {
        curDOut[i] = 0.0;
    }

    if (active && count > 0u) {
        float invN = 1.0 / float(count * pc.outputDim);
        float stateScale = asfloat(gLossAccumU32[CYNNL_TRAIN_STATE_LOSS_SCALE]);
        float gradNorm = invN * stateScale;
        uint lastCacheBase = (pc.numLayers - 1u) * layerPlane + s * stride;
        uint tgtBase = s * pc.outputDim;

        for (uint o = 0u; o < pc.outputDim; ++o) {
            float p = gPostActs[lastCacheBase + o];
            float t = gTargets[tgtBase + o];
            float diff = p - t;
            float lVal = 0.0;
            float gVal = 0.0;

            switch (pc.lossType) {
            case CYNNL_LOSS_L2:
                lVal = diff * diff;
                gVal = 2.0 * diff * gradNorm;
                break;
            case CYNNL_LOSS_RELATIVE_L2: {
                float denom = p * p + pc.lossEpsilon;
                lVal = (diff * diff) / denom;
                gVal = (2.0 * diff / denom) * gradNorm;
                break;
            }
            case CYNNL_LOSS_L1: {
                lVal = abs(diff);
                float sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
                gVal = sgn * gradNorm;
                break;
            }
            case CYNNL_LOSS_RELATIVE_L1: {
                float denom = abs(p) + pc.lossEpsilon;
                lVal = abs(diff) / denom;
                float sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
                gVal = (sgn / denom) * gradNorm;
                break;
            }
            case CYNNL_LOSS_EXTERNAL:
                gVal = t * pc.gradScale * stateScale; // t = host dL/dOut
                break;
            case CYNNL_LOSS_HUBER: {
                float absD = abs(diff);
                if (absD <= pc.huberDelta) {
                    lVal = 0.5 * diff * diff;
                    gVal = diff * gradNorm;
                } else {
                    lVal = pc.huberDelta * (absD - 0.5 * pc.huberDelta);
                    float sgn = (diff > 0.0) ? 1.0 : -1.0;
                    gVal = pc.huberDelta * sgn * gradNorm;
                }
                break;
            }
            default:
                break;
            }

            sampleLoss += lVal * invN;
            curDOut[o] = gVal;
        }
    }

    // Reduce scalar loss across the 16-thread workgroup using sIn[lane][0]
    sIn[lane][0] = sampleLoss;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float sumL = 0.0;
        for (uint k = 0u; k < 16u; ++k) {
            sumL += sIn[k][0];
        }
        cynnlAtomicAddFloat(gLossAccumU32, CYNNL_TRAIN_STATE_LOSS, sumL);
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. Backpropagate layers in reverse order
    for (int lInt = int(pc.numLayers) - 1; lInt >= 0; --lInt) {
        uint l = uint(lInt);
        CynnlLayerDesc lay = gLayers[l];
        uint wBase = pc.netMlpParamOffset + lay.weightOffset;
        uint bBase = pc.netMlpParamOffset + lay.biasOffset;
        uint cacheBase = l * layerPlane + s * stride;

        // Load dPre into sGrad[lane] and layer input into sIn[lane]
        for (uint o = 0u; o < lay.outDim; ++o) {
            float dPre = 0.0;
            if (active) {
                float pre = gPreActs[cacheBase + o];
                dPre = cynnlActivateBackward(lay.activation, pre, curDOut[o], ap);
            }
            sGrad[lane][o] = dPre;
        }

        if (l == 0u) {
            uint inBase = s * pc.inputDim;
            for (uint i = 0u; i < lay.inDim; ++i) {
                sIn[lane][i] = active ? gEncodedIn[inBase + i] : 0.0;
            }
        } else {
            uint prevCacheBase = (l - 1u) * layerPlane + s * stride;
            for (uint i = 0u; i < lay.inDim; ++i) {
                sIn[lane][i] = active ? gPostActs[prevCacheBase + i] : 0.0;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // Cooperative 16-sample reduction for dW & dB (16x fewer global atomics!)
        uint totalW = lay.outDim * lay.inDim;
        for (uint idx = lane; idx < totalW; idx += 16u) {
            uint o = idx / lay.inDim;
            uint i = idx - o * lay.inDim;
            float sum = 0.0;
            [ForceUnroll]
            for (uint k = 0u; k < 16u; ++k) {
                sum += sGrad[k][o] * sIn[k][i];
            }
            cynnlAtomicAddFloat(gMlpGradsU32, wBase + idx, sum);
        }

        if (lay.useBias != 0u) {
            for (uint o = lane; o < lay.outDim; o += 16u) {
                float sumB = 0.0;
                [ForceUnroll]
                for (uint k = 0u; k < 16u; ++k) {
                    sumB += sGrad[k][o];
                }
                cynnlAtomicAddFloat(gMlpGradsU32, bBase + o, sumB);
            }
        }

        // Compute dInput for this sample (for previous layer or dEncoded output)
        bool needDIn = (l > 0u) || (pc.needDEncoded != 0u);
        if (needDIn && active) {
            for (uint i = 0u; i < lay.inDim; ++i) {
                float acc = 0.0;
                for (uint o = 0u; o < lay.outDim; ++o) {
                    acc += sGrad[lane][o] * gMlpMaster[wBase + o * lay.inDim + i];
                }
                curDOut[i] = acc;
            }
            if (l == 0u && pc.needDEncoded != 0u) {
                uint dEncBase = s * pc.inputDim;
                for (uint i = 0u; i < lay.inDim; ++i) {
                    gDEncodedOut[dEncBase + i] = curDOut[i];
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }
}
