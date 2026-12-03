// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Universal Vulkan 1.3 MLP Training Forward & Backward kernels.
// Backward = per-sample pass (32 lanes, 16 KB groupshared, the Vulkan 1.3 minimum) + split-K
// dW/dB pass (register-tiled, one atomic per weight per sample chunk).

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
    uint deterministic;   // 1: write partials to gPartials (optim_ordered_reduce), no float atomics
    float lossEpsilon;
    float huberDelta;
    float gradScale;      // CYNNL_LOSS_EXTERNAL only (the loss scale comes from the train state)
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint partialStride;   // deterministic mode: floats per split-K slice
    uint lossSlots;       // deterministic mode: loss partial slots before the first slice
    uint qatActivations;  // QAT: fake-quantize every layer input per sample (gMlpMaster is then the
                          // fake-quantized weight buffer, see qat_fake_quant.slang)
    uint pad1;
    uint pad2;
    uint pad3;
};

[[vk::push_constant]]
ConstantBuffer<TrainMlpPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(1, 0)]] StructuredBuffer<float>          gMlpMaster;
[[vk::binding(2, 0)]] RWStructuredBuffer<float>        gEncodedIn; // QAT activations: rewritten with fq(x)
[[vk::binding(3, 0)]] StructuredBuffer<float>          gTargets;
[[vk::binding(4, 0)]] RWStructuredBuffer<float>        gPreActs;   // [numLayers * maxSamples * actStride]
[[vk::binding(5, 0)]] RWStructuredBuffer<float>        gPostActs;  // [numLayers * maxSamples * actStride]
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>         gMlpGradsU32;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>        gDEncodedOut;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint>         gLossAccumU32;
[[vk::binding(9, 0)]] StructuredBuffer<uint>           gIndirectCount;
[[vk::binding(10, 0)]] RWStructuredBuffer<float>       gPartials;  // deterministic mode only

// MLP gradient contribution of split-K slice `split` (atomic, or a plain partial store).
void addMlpGradPartial(uint globalIdx, uint split, float v) {
    if (pc.deterministic != 0u) {
        gPartials[pc.lossSlots + split * pc.partialStride + (globalIdx - pc.netMlpParamOffset)] = v;
    } else {
        cynnlAtomicAddFloat(gMlpGradsU32, globalIdx, v);
    }
}

// QAT: per-vector symmetric INT8 fake quantization (cynnl/core/qat.hpp fakeQuantizeVector).
void fakeQuantVector(inout float v[CYNNL_MAX_HIDDEN], uint n) {
    float m = 0.0;
    for (uint i = 0u; i < n; ++i) {
        m = cynnlMaxAbsAccumulate(m, v[i]);
    }
    float scale = cynnlInt8SymmetricScale(m);
    float invScale = 1.0 / scale;
    for (uint i = 0u; i < n; ++i) {
        v[i] = cynnlFakeQuant(v[i], scale, invScale);
    }
}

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
    if (pc.qatActivations != 0u) {
        // Layer-0 input fake-quantized per sample; written back for the dW pass (STE).
        fakeQuantVector(curIn, pc.inputDim);
        for (uint i = 0u; i < pc.inputDim; ++i) {
            gEncodedIn[inBase + i] = curIn[i];
        }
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
        if (pc.qatActivations != 0u && l + 1u < pc.numLayers) {
            // Input of the next layer: cached fake-quantized for the dW pass (the backward pass
            // only reads the pre-activations of this layer, never its post-activations).
            fakeQuantVector(nextIn, lay.outDim);
            for (uint o = 0u; o < lay.outDim; ++o) {
                gPostActs[cacheBase + o] = nextIn[o];
            }
        }
        for (uint o = 0u; o < lay.outDim; ++o) {
            curIn[o] = nextIn[o];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Backward, pass 1 (per sample): loss, dL/dPre of every layer and dL/dEncoded. One sample per lane,
// 32 lanes per group. dPre is written back in place over the pre-activation cache (consumed once,
// see the split train API contract) for the dW/dB pass, and staged in groupshared as [neuron][lane]
// (consecutive lanes hit consecutive banks) for the dInput product.
// 128 x 32 x 4 B = 16 KB, the guaranteed minimum on every Vulkan 1.3 device (Lavapipe included).
// ---------------------------------------------------------------------------------------------
static const uint BWD_GROUP = 32u;
groupshared float sDPre[CYNNL_MAX_HIDDEN][BWD_GROUP];

[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTrainBackward(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint lane = ltid.x;
    uint s = cynnlLinearGroupIndex(gid) * BWD_GROUP + lane;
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

    // Reduce the scalar loss across the group through sDPre[0][lane]: one atomic per group.
    sDPre[0][lane] = sampleLoss;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float sumL = 0.0;
        for (uint k = 0u; k < BWD_GROUP; ++k) {
            sumL += sDPre[0][k];
        }
        if (pc.deterministic != 0u) {
            gPartials[cynnlLinearGroupIndex(gid)] = sumL;
        } else {
            cynnlAtomicAddFloat(gLossAccumU32, CYNNL_TRAIN_STATE_LOSS, sumL);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!active) {
        return; // from here on every lane only touches its own sDPre column: no more barriers
    }

    // 2. Backpropagate layers in reverse order
    for (int lInt = int(pc.numLayers) - 1; lInt >= 0; --lInt) {
        uint l = uint(lInt);
        CynnlLayerDesc lay = gLayers[l];
        uint wBase = pc.netMlpParamOffset + lay.weightOffset;
        uint cacheBase = l * layerPlane + s * stride;

        for (uint o = 0u; o < lay.outDim; ++o) {
            float pre = gPreActs[cacheBase + o];
            float dPre = cynnlActivateBackward(lay.activation, pre, curDOut[o], ap);
            gPreActs[cacheBase + o] = dPre; // consumed by mainTrainBackwardDw
            sDPre[o][lane] = dPre;
        }

        // dInput for the previous layer (or dEncoded)
        bool needDIn = (l > 0u) || (pc.needDEncoded != 0u);
        if (needDIn) {
            for (uint i = 0u; i < lay.inDim; ++i) {
                float acc = 0.0;
                for (uint o = 0u; o < lay.outDim; ++o) {
                    acc += sDPre[o][lane] * gMlpMaster[wBase + o * lay.inDim + i];
                }
                curDOut[i] = acc;
            }
            if (l == 0u) {
                uint dEncBase = s * pc.inputDim;
                for (uint i = 0u; i < lay.inDim; ++i) {
                    gDEncodedOut[dEncBase + i] = curDOut[i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Backward, pass 2: split-K dW / dB.
//   Grid: (ceil(maxOut / 32), ceil(maxIn / 32), numLayers * splitK), 64 threads per group.
//   Each group reduces one 32x32 weight tile of one layer over one contiguous chunk of samples
//   (at least DW_MIN_CHUNK), 4x4 weights per thread in registers, then issues one atomic per
//   weight: ceil(count / chunk) <= splitK atomics per weight (was count / 16).
//   dPre comes from the pre-activation cache (pass 1), the layer input from the post-activation
//   cache of the previous layer (or the encoded input).
// ---------------------------------------------------------------------------------------------
static const uint DW_TILE = 32u;       // weight tile edge
static const uint DW_SUB = 32u;        // samples staged in groupshared per iteration
static const uint DW_MIN_CHUNK = 256u; // samples per group at least (=> >= 16x fewer atomics)
groupshared float sDwD[DW_SUB][DW_TILE]; // dPre  [sample][out]
groupshared float sDwX[DW_SUB][DW_TILE]; // input [sample][in]

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainTrainBackwardDw(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    if (count == 0u || pc.numLayers == 0u) {
        return;
    }

    uint splitK = max(WorkgroupCount().z / pc.numLayers, 1u);
    uint l = gid.z / splitK;
    uint split = gid.z - l * splitK;
    if (l >= pc.numLayers) {
        return;
    }
    CynnlLayerDesc lay = gLayers[l];
    uint oBase = gid.x * DW_TILE;
    uint iBase = gid.y * DW_TILE;
    if (oBase >= lay.outDim || iBase >= lay.inDim) {
        return;
    }

    uint chunk = (count + splitK - 1u) / splitK;
    chunk = max(((chunk + DW_SUB - 1u) / DW_SUB) * DW_SUB, DW_MIN_CHUNK);
    uint sBegin = split * chunk;
    if (sBegin >= count) {
        return;
    }
    uint sEnd = min(count, sBegin + chunk);

    uint stride = actLayerStride();
    uint layerPlane = pc.maxSamples * stride;
    uint dBase = l * layerPlane;
    bool firstLayer = (l == 0u);
    uint xBase = firstLayer ? 0u : (l - 1u) * layerPlane;
    uint xStride = firstLayer ? pc.inputDim : stride;

    uint t = ltid.x;
    uint to = (t >> 3u) * 4u; // 8 x 8 threads, 4 x 4 weights each
    uint ti = (t & 7u) * 4u;

    float acc[4][4];
    float accB[4];
    [ForceUnroll]
    for (uint a = 0u; a < 4u; ++a) {
        accB[a] = 0.0;
        [ForceUnroll]
        for (uint b = 0u; b < 4u; ++b) {
            acc[a][b] = 0.0;
        }
    }

    for (uint s0 = sBegin; s0 < sEnd; s0 += DW_SUB) {
        // Stage DW_SUB samples (zero padded): each row is a coalesced 128 B read.
        for (uint e = t; e < DW_SUB * DW_TILE; e += 64u) {
            uint r = e / DW_TILE;
            uint c = e - r * DW_TILE;
            uint s = s0 + r;
            uint o = oBase + c;
            uint i = iBase + c;
            bool rowOk = (s < sEnd);
            sDwD[r][c] = (rowOk && o < lay.outDim) ? gPreActs[dBase + s * stride + o] : 0.0;
            float x = 0.0;
            if (rowOk && i < lay.inDim) {
                x = firstLayer ? gEncodedIn[s * xStride + i] : gPostActs[xBase + s * xStride + i];
            }
            sDwX[r][c] = x;
        }
        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll]
        for (uint r = 0u; r < DW_SUB; ++r) {
            float d[4];
            float x[4];
            [ForceUnroll]
            for (uint k = 0u; k < 4u; ++k) {
                d[k] = sDwD[r][to + k];
                x[k] = sDwX[r][ti + k];
            }
            [ForceUnroll]
            for (uint a = 0u; a < 4u; ++a) {
                accB[a] += d[a];
                [ForceUnroll]
                for (uint b = 0u; b < 4u; ++b) {
                    acc[a][b] += d[a] * x[b];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint wBase = pc.netMlpParamOffset + lay.weightOffset;
    [ForceUnroll]
    for (uint a = 0u; a < 4u; ++a) {
        uint o = oBase + to + a;
        if (o < lay.outDim) {
            [ForceUnroll]
            for (uint b = 0u; b < 4u; ++b) {
                uint i = iBase + ti + b;
                if (i < lay.inDim) {
                    addMlpGradPartial(wBase + o * lay.inDim + i, split, acc[a][b]);
                }
            }
        }
    }

    // Bias: once per output row, by the first input tile and the ti == 0 column of threads.
    if (lay.useBias != 0u && gid.y == 0u && ti == 0u) {
        uint bBase = pc.netMlpParamOffset + lay.biasOffset;
        [ForceUnroll]
        for (uint a = 0u; a < 4u; ++a) {
            uint o = oBase + to + a;
            if (o < lay.outDim) {
                addMlpGradPartial(bBase + o, split, accB[a]);
            }
        }
    }
}
