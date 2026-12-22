// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Single-pass FUSED Encoding (FP16 half2 HashGrid3D/Grid2D) + VK_KHR_cooperative_matrix MLP.
// Cross-vendor (NVIDIA + AMD + Intel + ARM): each lane of the 32-thread subgroup encodes
// its own sample directly into groupshared half sBuf (ZERO per-thread stack array, ZERO VRAM
// scratchpad round-trip), then executes fused 16x16x16 Tensor Core / WMMA MLP layers!

module mlp_infer_fused_coopmat;

import cynnl;

using namespace linalg;

#ifndef CYNNL_COOP_MAX_W
#define CYNNL_COOP_MAX_W 128
#endif

typealias MatA    = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB    = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatCH16 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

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

struct FusedCoopMatPC {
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
    uint netWeightHalfOffset;
    uint netBiasHalfOffset;
    uint indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint actStride; // halves per sample row: max(hidden, align16(outputDim), 16)
};

[[vk::push_constant]]
ConstantBuffer<FusedCoopMatPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(2, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(3, 0)]] StructuredBuffer<CoopLayerMeta>          gCoopLayers;
[[vk::binding(4, 0)]] RWStructuredBuffer<half>                 gCoopWeights;
[[vk::binding(5, 0)]] StructuredBuffer<half>                   gCoopBiases;
[[vk::binding(6, 0)]] StructuredBuffer<float>                  gInputs;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>                gOutputs;
[[vk::binding(8, 0)]] StructuredBuffer<uint>                   gIndirectCount;

#if CYNNL_COOP_MAX_W <= 64
groupshared half sBuf[32 * 72]; // 32 rows x (64 + 8) halves
#else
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

void writeSharedEnc(uint rowBase, uint col, float val) {
#if CYNNL_COOP_MAX_W <= 64
    sBuf[rowBase + col] = half(val);
#else
    sPing[rowBase + col] = half(val);
#endif
}

void encodeLaneDirectToShared(uint s, uint count, uint rowBase, uint paddedIn) {
    for (uint i = 0u; i < paddedIn; ++i) {
        writeSharedEnc(rowBase, i, 0.0);
    }
    if (s >= count) {
        return;
    }

    uint sampleInBase = s * pc.rawInputDim;
    for (uint slIdx = 0u; slIdx < pc.sliceCount; ++slIdx) {
        CynnlEncodingSliceDesc sl = gSlices[slIdx];
        uint inBase = sampleInBase + sl.inputOffset;
        uint outBase = sl.outOffset;

        switch (sl.type) {
        case CYNNL_ENC_IDENTITY:
            for (uint d = 0u; d < sl.inputDim; ++d) {
                writeSharedEnc(rowBase, outBase + d, cynnlSanitizeInput(gInputs[inBase + d]));
            }
            break;

        case CYNNL_ENC_FREQUENCY: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) writeSharedEnc(rowBase, o++, cynnlSanitizeInput(gInputs[inBase + d]));
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlSanitizeInput(gInputs[inBase + d]);
                float halfScale = 0.5; // 2^(k-1), exact
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float phase = CYNNL_FREQ_TWO_PI * cynnlFrequencyReduceTurns(x * halfScale);
                    writeSharedEnc(rowBase, o++, sin(phase));
                    writeSharedEnc(rowBase, o++, cos(phase));
                    halfScale *= 2.0;
                }
            }
            break;
        }

        case CYNNL_ENC_TRIANGLE_WAVE: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) writeSharedEnc(rowBase, o++, cynnlSanitizeInput(gInputs[inBase + d]));
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlTriangleWaveInput(gInputs[inBase + d]);
                float scale = 1.0;
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float p = x * scale;
                    float u = p - floor(p);
                    writeSharedEnc(rowBase, o++, (u < 0.5) ? (4.0 * u - 1.0) : (3.0 - 4.0 * u));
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
                    writeSharedEnc(rowBase, outBase + d * B + b, curCdf - prevCdf);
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
            writeSharedEnc(rowBase, outBase + 0u, 0.28209479177387814);
            writeSharedEnc(rowBase, outBase + 1u, -0.4886025119029199 * y);
            writeSharedEnc(rowBase, outBase + 2u,  0.4886025119029199 * z);
            writeSharedEnc(rowBase, outBase + 3u, -0.4886025119029199 * x);
            if (L >= 3u) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                writeSharedEnc(rowBase, outBase + 4u,  1.0925484305920792 * xy);
                writeSharedEnc(rowBase, outBase + 5u, -1.0925484305920792 * yz);
                writeSharedEnc(rowBase, outBase + 6u,  0.31539156525252005 * (3.0 * zz - 1.0));
                writeSharedEnc(rowBase, outBase + 7u, -1.0925484305920792 * xz);
                writeSharedEnc(rowBase, outBase + 8u,  0.5462742152960396 * (xx - yy));
                if (L >= 4u) {
                    writeSharedEnc(rowBase, outBase + 9u,  -0.5900435899266435 * y * (3.0 * xx - yy));
                    writeSharedEnc(rowBase, outBase + 10u,  2.890611442640554  * xy * z);
                    writeSharedEnc(rowBase, outBase + 11u, -0.4570457994644658 * y * (5.0 * zz - 1.0));
                    writeSharedEnc(rowBase, outBase + 12u,  0.3731763325901154 * z * (5.0 * zz - 3.0));
                    writeSharedEnc(rowBase, outBase + 13u, -0.4570457994644658 * x * (5.0 * zz - 1.0));
                    writeSharedEnc(rowBase, outBase + 14u,  1.445305721320277  * z * (xx - yy));
                    writeSharedEnc(rowBase, outBase + 15u, -0.5900435899266435 * x * (xx - 3.0 * yy));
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
                uint gStride = N + 1u;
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
                uint i00 = base + (iy * gStride + ix) * F;
                uint i10 = base + (iy * gStride + ix1) * F;
                uint i01 = base + (iy1 * gStride + ix) * F;
                uint i11 = base + (iy1 * gStride + ix1) * F;

                // Pairs need an even index: a grid with F = 1 can end on an odd one.
                bool pairs = ((F | base) & 1u) == 0u;
                if (F == 2u && pairs) {
                    float2 val = w00 * cynnlLoadHalf2At(gEncParamsFp16, i00) +
                                 w10 * cynnlLoadHalf2At(gEncParamsFp16, i10) +
                                 w01 * cynnlLoadHalf2At(gEncParamsFp16, i01) +
                                 w11 * cynnlLoadHalf2At(gEncParamsFp16, i11);
                    writeSharedEnc(rowBase, outBase + l * 2u + 0u, val.x);
                    writeSharedEnc(rowBase, outBase + l * 2u + 1u, val.y);
                } else if (pairs) {
                    for (uint f = 0u; f < F; f += 2u) {
                        float2 val = w00 * cynnlLoadHalf2At(gEncParamsFp16, i00 + f) +
                                     w10 * cynnlLoadHalf2At(gEncParamsFp16, i10 + f) +
                                     w01 * cynnlLoadHalf2At(gEncParamsFp16, i01 + f) +
                                     w11 * cynnlLoadHalf2At(gEncParamsFp16, i11 + f);
                        writeSharedEnc(rowBase, outBase + l * F + f + 0u, val.x);
                        writeSharedEnc(rowBase, outBase + l * F + f + 1u, val.y);
                    }
                } else {
                    for (uint f = 0u; f < F; ++f) {
                        writeSharedEnc(rowBase, outBase + l * F + f,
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
                    writeSharedEnc(rowBase, outBase + l * 2u + 0u, val.x);
                    writeSharedEnc(rowBase, outBase + l * 2u + 1u, val.y);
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
                        writeSharedEnc(rowBase, outBase + l * F + f + 0u, val.x);
                        writeSharedEnc(rowBase, outBase + l * F + f + 1u, val.y);
                    }
                } else {
                    for (uint f = 0u; f < F; ++f) {
                        writeSharedEnc(rowBase, outBase + l * F + f,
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

#if CYNNL_COOP_MAX_W <= 64
void gemmInPlaceFusedW64(uint paddedIn, uint paddedOut, uint stride, uint wBase) {
    MatCH16 a0_0 = MatCH16(half(0.0)), a1_0 = MatCH16(half(0.0));
    MatCH16 a0_1 = MatCH16(half(0.0)), a1_1 = MatCH16(half(0.0));
    MatCH16 a0_2 = MatCH16(half(0.0)), a1_2 = MatCH16(half(0.0));
    MatCH16 a0_3 = MatCH16(half(0.0)), a1_3 = MatCH16(half(0.0));

    for (uint kOff = 0u; kOff < paddedIn; kOff += 16u) {
        MatA mA0 = MatA.Load<CoopMatMatrixLayout.RowMajor>(sBuf, kOff, stride);
        MatA mA1 = MatA.Load<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + kOff, stride);

        {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 0u * paddedIn + kOff, paddedIn);
            a0_0 = coopMatMulAdd<half, false>(mA0, mB, a0_0);
            a1_0 = coopMatMulAdd<half, false>(mA1, mB, a1_0);
        }
        if (paddedOut >= 32u) {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 16u * paddedIn + kOff, paddedIn);
            a0_1 = coopMatMulAdd<half, false>(mA0, mB, a0_1);
            a1_1 = coopMatMulAdd<half, false>(mA1, mB, a1_1);
        }
        if (paddedOut >= 48u) {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 32u * paddedIn + kOff, paddedIn);
            a0_2 = coopMatMulAdd<half, false>(mA0, mB, a0_2);
            a1_2 = coopMatMulAdd<half, false>(mA1, mB, a1_2);
        }
        if (paddedOut >= 64u) {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 48u * paddedIn + kOff, paddedIn);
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

[shader("compute")]
[numthreads(32, 1, 1)]
public void mainInferFusedCoopMat(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint baseSample = cynnlLinearGroupIndex(gid) * 32u;
    if (baseSample >= count) {
        return;
    }

    uint lane = ltid.x;
    uint stride = sharedRowStride(max(pc.paddedInputDim, pc.actStride));

    // Step 1: Each lane encodes its own sample directly into groupshared half (ZERO VRAM scratch!)
    encodeLaneDirectToShared(baseSample + lane, count, lane * stride, pc.paddedInputDim);
    GroupMemoryBarrierWithGroupSync();

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

#if CYNNL_COOP_MAX_W <= 64
    for (uint l = 0u; l < pc.numLayers; ++l) {
        CoopLayerMeta m = gCoopLayers[l];
        uint wBase = pc.netWeightHalfOffset + m.dstWeightHalfOff;
        uint bBase = pc.netBiasHalfOffset + m.dstBiasHalfOff;

        gemmInPlaceFusedW64(m.paddedIn, m.paddedOut, stride, wBase);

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
            gOutputs[s * pc.outputDim + col] = float(sBuf[row * stride + col]);
        }
    }
#else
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
            gOutputs[s * pc.outputDim + col] =
                float(pingIsSrc ? sPing[row * stride + col] : sPong[row * stride + col]);
        }
    }
#endif
}
