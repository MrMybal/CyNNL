// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Single-pass FUSED Encoding (FP16 half2 HashGrid3D/Grid2D) + VK_NV_cooperative_vector MLP.
// Zero encodedScratchBuf VRAM round-trip, zero intermediate barrier, register-resident evaluation.

module mlp_infer_fused_coopvec;

import cynnl;
import cynnl_coopvec;

#ifndef CYNNL_FUSED_MAX_W
#define CYNNL_FUSED_MAX_W 128
#endif

static const uint kMaxFusedW = uint(CYNNL_FUSED_MAX_W);

// Per-thread encoding buffer in groupshared memory (zero local-memory spills, zero barriers needed
// since each thread exclusively reads/writes its own lane column sEnc[...][lane]). Feature-major:
// the 64 lanes of one feature are contiguous, so lanes touching the same feature hit consecutive
// banks without any padding, and the buffer is exactly 128 x 64 halves = 16 KB, the Vulkan
// minimum (8 KB for the 64-wide variant).
groupshared half sEnc[kMaxFusedW][64];

struct FusedCoopVecPC {
    uint sampleCount;
    uint useIndirectCount;
    uint maxSamples;
    uint rawInputDim;
    uint encodedDim;
    uint paddedInputDim;
    uint sliceCount;
    uint netEncBaseOffset;
    uint hiddenWidth;
    uint outputDim;
    uint numLayers;
    uint netRowMajorWeightHalfOff;
    uint netOptWeightByteOff;
    uint netBiasHalfOff;
    uint useOptimalLayout;
    uint indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<FusedCoopVecPC> pc;

// Optional specialization (as in mlp_infer_coopvec): a pipeline may fix the widths and weight
// layout at creation. 0 = read the value from the push constants; VkNetwork currently builds this
// fused kernel without specialization (specialized timings were unstable, to be revisited).
[vk::constant_id(0)] const uint kCynnlSpecHiddenWidth = 0u;
[vk::constant_id(1)] const uint kCynnlSpecPaddedInputDim = 0u;
[vk::constant_id(2)] const uint kCynnlSpecPaddedOutputDim = 0u;
[vk::constant_id(3)] const uint kCynnlSpecWeightLayout = 0u; // 1 = row-major, 2 = optimal

uint coopHiddenWidth() {
    return (kCynnlSpecHiddenWidth != 0u) ? kCynnlSpecHiddenWidth : pc.hiddenWidth;
}
uint coopPaddedInputDim() {
    return (kCynnlSpecPaddedInputDim != 0u) ? kCynnlSpecPaddedInputDim : pc.paddedInputDim;
}
uint coopPaddedOutputDim() {
    return (kCynnlSpecPaddedOutputDim != 0u) ? kCynnlSpecPaddedOutputDim : ((pc.outputDim + 15u) & ~15u);
}
bool coopOptimalLayout() {
    return (kCynnlSpecWeightLayout != 0u) ? (kCynnlSpecWeightLayout == 2u) : (pc.useOptimalLayout != 0u);
}

[[vk::binding(0, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(2, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(4, 0)]] ByteAddressBuffer                        gWeightBytes;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gBiasBytes;
[[vk::binding(6, 0)]] StructuredBuffer<float>                  gInputs;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>                gOutputs;
[[vk::binding(8, 0)]] StructuredBuffer<uint>                   gIndirectCount;

void encodeSampleToShared(uint lane, uint sampleInBase) {
    for (uint i = 0u; i < pc.paddedInputDim; ++i) {
        sEnc[i][lane] = half(0.0);
    }

    for (uint slIdx = 0u; slIdx < pc.sliceCount; ++slIdx) {
        CynnlEncodingSliceDesc sl = gSlices[slIdx];
        uint inBase = sampleInBase + sl.inputOffset;
        uint outBase = sl.outOffset;

        switch (sl.type) {
        case CYNNL_ENC_IDENTITY:
            for (uint d = 0u; d < sl.inputDim; ++d) {
                sEnc[outBase + d][lane] = half(cynnlSanitizeInput(gInputs[inBase + d]));
            }
            break;

        case CYNNL_ENC_FREQUENCY: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) sEnc[o++][lane] = half(cynnlSanitizeInput(gInputs[inBase + d]));
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlSanitizeInput(gInputs[inBase + d]);
                float halfScale = 0.5; // 2^(k-1), exact
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float phase = CYNNL_FREQ_TWO_PI * cynnlFrequencyReduceTurns(x * halfScale);
                    sEnc[o++][lane] = half(sin(phase));
                    sEnc[o++][lane] = half(cos(phase));
                    halfScale *= 2.0;
                }
            }
            break;
        }

        case CYNNL_ENC_TRIANGLE_WAVE: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) sEnc[o++][lane] = half(cynnlSanitizeInput(gInputs[inBase + d]));
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlTriangleWaveInput(gInputs[inBase + d]);
                float scale = 1.0;
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float p = x * scale;
                    float u = p - floor(p);
                    sEnc[o++][lane] = half((u < 0.5) ? (4.0 * u - 1.0) : (3.0 - 4.0 * u));
                    scale *= 2.0;
                }
            }
            break;
        }

        case CYNNL_ENC_ONE_BLOB: {
            uint B = sl.numLevelsOrFreqs;
            float invB = 1.0 / float(B);
            float invRadius = 0.5 * float(B);
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlSanitizeInput(gInputs[inBase + d]);
                float prevCdf = cynnlQuarticCdf((0.0 - x) * invRadius);
                for (uint b = 0u; b < B; ++b) {
                    float curCdf = cynnlQuarticCdf((float(b + 1u) * invB - x) * invRadius);
                    sEnc[outBase + d * B + b][lane] = half(curCdf - prevCdf);
                    prevCdf = curCdf;
                }
            }
            break;
        }

        case CYNNL_ENC_SPHERICAL_HARMONICS: {
            float x = cynnlSanitizeInput(gInputs[inBase + 0u]);
            float y = cynnlSanitizeInput(gInputs[inBase + 1u]);
            float z = cynnlSanitizeInput(gInputs[inBase + 2u]);
            if (sl.auxFlagOrFeatures != 0u) {
                float len = sqrt(x * x + y * y + z * z);
                float invLen = (len > 1e-8) ? (1.0 / len) : 0.0;
                x *= invLen; y *= invLen; z *= invLen;
            } else {
                float3 v = cynnlSphericalHarmonicsInput(float3(x, y, z));
                x = v.x; y = v.y; z = v.z;
            }
            uint L = sl.numLevelsOrFreqs;
            sEnc[outBase + 0u][lane] = half(0.28209479177387814);
            sEnc[outBase + 1u][lane] = half(-0.4886025119029199 * y);
            sEnc[outBase + 2u][lane] = half( 0.4886025119029199 * z);
            sEnc[outBase + 3u][lane] = half(-0.4886025119029199 * x);
            if (L >= 3u) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                sEnc[outBase + 4u][lane] = half( 1.0925484305920792 * xy);
                sEnc[outBase + 5u][lane] = half(-1.0925484305920792 * yz);
                sEnc[outBase + 6u][lane] = half( 0.31539156525252005 * (3.0 * zz - 1.0));
                sEnc[outBase + 7u][lane] = half(-1.0925484305920792 * xz);
                sEnc[outBase + 8u][lane] = half( 0.5462742152960396 * (xx - yy));
                if (L >= 4u) {
                    sEnc[outBase + 9u][lane]  = half(-0.5900435899266435 * y * (3.0 * xx - yy));
                    sEnc[outBase + 10u][lane] = half( 2.890611442640554  * xy * z);
                    sEnc[outBase + 11u][lane] = half(-0.4570457994644658 * y * (5.0 * zz - 1.0));
                    sEnc[outBase + 12u][lane] = half( 0.3731763325901154 * z * (5.0 * zz - 3.0));
                    sEnc[outBase + 13u][lane] = half(-0.4570457994644658 * x * (5.0 * zz - 1.0));
                    sEnc[outBase + 14u][lane] = half( 1.445305721320277  * z * (xx - yy));
                    sEnc[outBase + 15u][lane] = half(-0.5900435899266435 * x * (xx - 3.0 * yy));
                }
            }
            break;
        }

        case CYNNL_ENC_GRID_2D: {
            float u = cynnlGridCoord(gInputs[inBase + 0u], sl.gridFlags);
            float v = cynnlGridCoord(gInputs[inBase + 1u], sl.gridFlags);
            uint L = sl.numLevelsOrFreqs;
            uint F = sl.auxFlagOrFeatures;
            for (uint l = 0u; l < L; ++l) {
                CynnlGridLevelDesc lvl = gGridLevels[sl.levelOffset + l];
                uint N = lvl.resolution;
                uint stride = N + 1u;
                float px = u * float(N);
                float py = v * float(N);
                uint ix = min(uint(floor(px)), N - 1u);
                uint iy = min(uint(floor(py)), N - 1u);
                float fx = px - float(ix);
                float fy = py - float(iy);
                uint ix1 = cynnlGridNext(ix, N, sl.gridFlags);
                uint iy1 = cynnlGridNext(iy, N, sl.gridFlags);

                float w00 = (1.0 - fx) * (1.0 - fy);
                float w10 = fx * (1.0 - fy);
                float w01 = (1.0 - fx) * fy;
                float w11 = fx * fy;

                uint base = pc.netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
                uint i00 = base + (iy * stride + ix) * F;
                uint i10 = base + (iy * stride + ix1) * F;
                uint i01 = base + (iy1 * stride + ix) * F;
                uint i11 = base + (iy1 * stride + ix1) * F;

                // Pairs need an even index: a grid with F = 1 can end on an odd one.
                bool pairs = ((F | base) & 1u) == 0u;
                if (F == 2u && pairs) {
                    float2 val = w00 * cynnlLoadHalf2At(gEncParamsFp16, i00) +
                                 w10 * cynnlLoadHalf2At(gEncParamsFp16, i10) +
                                 w01 * cynnlLoadHalf2At(gEncParamsFp16, i01) +
                                 w11 * cynnlLoadHalf2At(gEncParamsFp16, i11);
                    sEnc[outBase + l * 2u + 0u][lane] = half(val.x);
                    sEnc[outBase + l * 2u + 1u][lane] = half(val.y);
                } else if (pairs) {
                    for (uint f = 0u; f < F; f += 2u) {
                        float2 val = w00 * cynnlLoadHalf2At(gEncParamsFp16, i00 + f) +
                                     w10 * cynnlLoadHalf2At(gEncParamsFp16, i10 + f) +
                                     w01 * cynnlLoadHalf2At(gEncParamsFp16, i01 + f) +
                                     w11 * cynnlLoadHalf2At(gEncParamsFp16, i11 + f);
                        sEnc[outBase + l * F + f + 0u][lane] = half(val.x);
                        sEnc[outBase + l * F + f + 1u][lane] = half(val.y);
                    }
                } else {
                    for (uint f = 0u; f < F; ++f) {
                        sEnc[outBase + l * F + f][lane] = half(
                            w00 * cynnlLoadHalfAsFloat(gEncParamsFp16, i00 + f) +
                            w10 * cynnlLoadHalfAsFloat(gEncParamsFp16, i10 + f) +
                            w01 * cynnlLoadHalfAsFloat(gEncParamsFp16, i01 + f) +
                            w11 * cynnlLoadHalfAsFloat(gEncParamsFp16, i11 + f));
                    }
                }
            }
            break;
        }

        case CYNNL_ENC_HASH_GRID_3D: {
            float x = clamp(cynnlSanitizeInput(gInputs[inBase + 0u]), 0.0, 1.0);
            float y = clamp(cynnlSanitizeInput(gInputs[inBase + 1u]), 0.0, 1.0);
            float z = clamp(cynnlSanitizeInput(gInputs[inBase + 2u]), 0.0, 1.0);
            uint L = sl.numLevelsOrFreqs;
            uint F = sl.auxFlagOrFeatures;
            for (uint l = 0u; l < L; ++l) {
                CynnlGridLevelDesc lvl = gGridLevels[sl.levelOffset + l];
                uint N = lvl.resolution;
                float px = x * float(N);
                float py = y * float(N);
                float pz = z * float(N);
                uint ix = min(uint(floor(px)), N - 1u);
                uint iy = min(uint(floor(py)), N - 1u);
                uint iz = min(uint(floor(pz)), N - 1u);
                float fx = px - float(ix);
                float fy = py - float(iy);
                float fz = pz - float(iz);

                float wx0 = 1.0 - fx, wx1 = fx;
                float wy0 = 1.0 - fy, wy1 = fy;
                float wz0 = 1.0 - fz, wz1 = fz;

                uint base = pc.netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
                uint c000, c100, c010, c110, c001, c101, c011, c111;
                if (lvl.isDense != 0u) {
                    uint st = N + 1u;
                    uint st2 = st * st;
                    uint p000 = ix + iy * st + iz * st2;
                    c000 = base + p000 * F;
                    c100 = base + (p000 + 1u) * F;
                    c010 = base + (p000 + st) * F;
                    c110 = base + (p000 + st + 1u) * F;
                    c001 = base + (p000 + st2) * F;
                    c101 = base + (p000 + st2 + 1u) * F;
                    c011 = base + (p000 + st2 + st) * F;
                    c111 = base + (p000 + st2 + st + 1u) * F;
                } else {
                    uint mask = lvl.entryCount - 1u;
                    c000 = base + cynnlHashGrid3DCoords(ix,      iy,      iz,      mask) * F;
                    c100 = base + cynnlHashGrid3DCoords(ix + 1u, iy,      iz,      mask) * F;
                    c010 = base + cynnlHashGrid3DCoords(ix,      iy + 1u, iz,      mask) * F;
                    c110 = base + cynnlHashGrid3DCoords(ix + 1u, iy + 1u, iz,      mask) * F;
                    c001 = base + cynnlHashGrid3DCoords(ix,      iy,      iz + 1u, mask) * F;
                    c101 = base + cynnlHashGrid3DCoords(ix + 1u, iy,      iz + 1u, mask) * F;
                    c011 = base + cynnlHashGrid3DCoords(ix,      iy + 1u, iz + 1u, mask) * F;
                    c111 = base + cynnlHashGrid3DCoords(ix + 1u, iy + 1u, iz + 1u, mask) * F;
                }

                float w000 = wx0 * wy0 * wz0, w100 = wx1 * wy0 * wz0;
                float w010 = wx0 * wy1 * wz0, w110 = wx1 * wy1 * wz0;
                float w001 = wx0 * wy0 * wz1, w101 = wx1 * wy0 * wz1;
                float w011 = wx0 * wy1 * wz1, w111 = wx1 * wy1 * wz1;

                // Pairs need an even index: a grid with F = 1 can end on an odd one.
                bool pairs = ((F | base) & 1u) == 0u;
                if (F == 2u && pairs) {
                    float2 val = w000 * cynnlLoadHalf2At(gEncParamsFp16, c000) +
                                 w100 * cynnlLoadHalf2At(gEncParamsFp16, c100) +
                                 w010 * cynnlLoadHalf2At(gEncParamsFp16, c010) +
                                 w110 * cynnlLoadHalf2At(gEncParamsFp16, c110) +
                                 w001 * cynnlLoadHalf2At(gEncParamsFp16, c001) +
                                 w101 * cynnlLoadHalf2At(gEncParamsFp16, c101) +
                                 w011 * cynnlLoadHalf2At(gEncParamsFp16, c011) +
                                 w111 * cynnlLoadHalf2At(gEncParamsFp16, c111);
                    sEnc[outBase + l * 2u + 0u][lane] = half(val.x);
                    sEnc[outBase + l * 2u + 1u][lane] = half(val.y);
                } else if (pairs) {
                    for (uint f = 0u; f < F; f += 2u) {
                        float2 val = w000 * cynnlLoadHalf2At(gEncParamsFp16, c000 + f) +
                                     w100 * cynnlLoadHalf2At(gEncParamsFp16, c100 + f) +
                                     w010 * cynnlLoadHalf2At(gEncParamsFp16, c010 + f) +
                                     w110 * cynnlLoadHalf2At(gEncParamsFp16, c110 + f) +
                                     w001 * cynnlLoadHalf2At(gEncParamsFp16, c001 + f) +
                                     w101 * cynnlLoadHalf2At(gEncParamsFp16, c101 + f) +
                                     w011 * cynnlLoadHalf2At(gEncParamsFp16, c011 + f) +
                                     w111 * cynnlLoadHalf2At(gEncParamsFp16, c111 + f);
                        sEnc[outBase + l * F + f + 0u][lane] = half(val.x);
                        sEnc[outBase + l * F + f + 1u][lane] = half(val.y);
                    }
                } else {
                    for (uint f = 0u; f < F; ++f) {
                        sEnc[outBase + l * F + f][lane] = half(
                            w000 * cynnlLoadHalfAsFloat(gEncParamsFp16, c000 + f) +
                            w100 * cynnlLoadHalfAsFloat(gEncParamsFp16, c100 + f) +
                            w010 * cynnlLoadHalfAsFloat(gEncParamsFp16, c010 + f) +
                            w110 * cynnlLoadHalfAsFloat(gEncParamsFp16, c110 + f) +
                            w001 * cynnlLoadHalfAsFloat(gEncParamsFp16, c001 + f) +
                            w101 * cynnlLoadHalfAsFloat(gEncParamsFp16, c101 + f) +
                            w011 * cynnlLoadHalfAsFloat(gEncParamsFp16, c011 + f) +
                            w111 * cynnlLoadHalfAsFloat(gEncParamsFp16, c111 + f));
                    }
                }
            }
            break;
        }

        default:
            break;
        }
    }
}

CoopVec<half, N> packSharedToCoopVec<int N>(uint lane) {
    CoopVec<half, N> x;
    [ForceUnroll]
    for (int i = 0; i < N; ++i) {
        x[i] = sEnc[uint(i)][lane];
    }
    return x;
}

CoopVec<half, HidN> evalFusedHidden<int HidN>(uint lane, CynnlActivationParams ap) {
    bool opt = coopOptimalLayout();
    uint padIn = coopPaddedInputDim();
    CynnlCoopLayerMeta l0 = gCoopLayers[0u];
    uint wOff0 = opt
        ? (pc.netOptWeightByteOff + l0.optWeightByteOff)
        : ((pc.netRowMajorWeightHalfOff + l0.dstWeightHalfOff) * 2u);
    uint bOff0 = (pc.netBiasHalfOff + l0.dstBiasHalfOff) * 2u;

    CoopVec<half, HidN> h;
    if (padIn == 16u) {
        h = cynnlCoopVecLinear<16, HidN>(packSharedToCoopVec<16>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (padIn == 32u) {
        h = cynnlCoopVecLinear<32, HidN>(packSharedToCoopVec<32>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (padIn == 48u) {
        h = cynnlCoopVecLinear<48, HidN>(packSharedToCoopVec<48>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (padIn == 64u) {
        h = cynnlCoopVecLinear<64, HidN>(packSharedToCoopVec<64>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
#if CYNNL_FUSED_MAX_W > 64
    } else if (padIn == 80u) {
        h = cynnlCoopVecLinear<80, HidN>(packSharedToCoopVec<80>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (padIn == 96u) {
        h = cynnlCoopVecLinear<96, HidN>(packSharedToCoopVec<96>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (padIn == 112u) {
        h = cynnlCoopVecLinear<112, HidN>(packSharedToCoopVec<112>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else {
        h = cynnlCoopVecLinear<128, HidN>(packSharedToCoopVec<128>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
#else
    } else {
        h = cynnlCoopVecLinear<64, HidN>(packSharedToCoopVec<64>(lane), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
#endif
    }
    h = cynnlCoopVecActivate<HidN>(h, l0.activation, ap);

    for (uint l = 1u; l + 1u < pc.numLayers; ++l) {
        CynnlCoopLayerMeta lm = gCoopLayers[l];
        uint wOff = opt
            ? (pc.netOptWeightByteOff + lm.optWeightByteOff)
            : ((pc.netRowMajorWeightHalfOff + lm.dstWeightHalfOff) * 2u);
        uint bOff = (pc.netBiasHalfOff + lm.dstBiasHalfOff) * 2u;
        h = cynnlCoopVecLinear<HidN, HidN>(h, gWeightBytes, wOff, gBiasBytes, bOff, opt);
        h = cynnlCoopVecActivate<HidN>(h, lm.activation, ap);
    }

    return h;
}

void storeOutputs<int HidN, int OutN>(CoopVec<half, HidN> h, uint s, CynnlActivationParams ap) {
    CoopVec<half, OutN> y = cynnlCoopVecLayer<HidN, OutN>(h, gCoopLayers[pc.numLayers - 1u], pc.netRowMajorWeightHalfOff,
                                                          pc.netOptWeightByteOff, pc.netBiasHalfOff,
                                                          coopOptimalLayout(), gWeightBytes, gBiasBytes, ap);
    uint outBase = s * pc.outputDim;
    for (uint o = 0u; o < pc.outputDim; ++o) {
        gOutputs[outBase + o] = float(y[int(o)]);
    }
}

// Output width dispatch: paddedOut in {16, 32, 48, 64} (host guarantees outputDim <= 64).
void evalAndStore<int HidN>(uint lane, uint s, CynnlActivationParams ap) {
    CoopVec<half, HidN> h = evalFusedHidden<HidN>(lane, ap);
    uint paddedOut = coopPaddedOutputDim();
    if (paddedOut <= 16u)      storeOutputs<HidN, 16>(h, s, ap);
    else if (paddedOut == 32u) storeOutputs<HidN, 32>(h, s, ap);
    else if (paddedOut == 48u) storeOutputs<HidN, 48>(h, s, ap);
    else                       storeOutputs<HidN, 64>(h, s, ap);
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInferFusedCoopVec(uint3 cynnlGid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, ltid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    uint lane = ltid.x;
    encodeSampleToShared(lane, s * pc.rawInputDim);

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    // Host guarantees hiddenWidth in {16, 32, 64, 128} (<= 64 for the 64-wide variant).
    uint hid = coopHiddenWidth();
    if (hid == 16u)      evalAndStore<16>(lane, s, ap);
    else if (hid == 32u) evalAndStore<32>(lane, s, ap);
#if CYNNL_FUSED_MAX_W > 64
    else if (hid == 64u) evalAndStore<64>(lane, s, ap);
    else                            evalAndStore<128>(lane, s, ap);
#else
    else                            evalAndStore<64>(lane, s, ap);
#endif
}
