// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

module cynnl_encodings;

import cynnl_common;

public struct CynnlEncodingSliceDesc {
    public uint type;
    public uint inputOffset;
    public uint inputDim;
    public uint outOffset;
    public uint outDim;
    public uint paramOffset;       // Float offset into gEncParams (within a network slice)
    public uint levelOffset;       // First index into gGridLevels
    public uint numLevelsOrFreqs;  // numFrequencies | numBins | shDegree | numLevels
    public uint auxFlagOrFeatures; // includeIdentity | normalizeInput | featuresPerLevel
    public uint gridFlags;         // Grid2D: CYNNL_GRID_FLAG_PERIODIC (v0.4.2; padding before)
    public uint pad1;
    public uint pad2;
};

public struct CynnlGridLevelDesc {
    public uint resolution;
    public uint entryCount;
    public uint paramOffset;       // Float offset relative to slice.paramOffset
    public uint isDense;
};

// Quartic kernel exact CDF for C2-smooth OneBlob (matches CPU exactly)
public float cynnlQuarticCdf(float u) {
    if (u <= -1.0) return 0.0;
    if (u >= 1.0) return 1.0;
    float u2 = u * u;
    float u3 = u2 * u;
    float u5 = u3 * u2;
    return 0.5 + 0.9375 * (u - (2.0 / 3.0) * u3 + 0.2 * u5);
}

public uint cynnlGridIndex3D(CynnlGridLevelDesc lvl, uint x, uint y, uint z) {
    if (lvl.isDense != 0u) {
        uint stride = lvl.resolution + 1u;
        return x + stride * (y + stride * z);
    }
    return cynnlHashGrid3DCoords(x, y, z, lvl.entryCount - 1u);
}

// ===========================================================================
// Public Inline Encoding Evaluators (callable from any compute/fragment/RT shader)
// ===========================================================================
public void cynnlEncodeSlice<TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParams : ICynnlArray<float>>(
    CynnlEncodingSliceDesc sl,
    TGridLevels gGridLevels,
    TEncParams gEncParams,
    uint netEncBaseOffset,
    float inVec[CYNNL_MAX_HIDDEN],
    inout float outVec[CYNNL_MAX_HIDDEN])
{
    uint inBase = sl.inputOffset;
    uint outBase = sl.outOffset;

    switch (sl.type) {
    case CYNNL_ENC_IDENTITY:
        for (uint d = 0u; d < sl.inputDim; ++d) {
            outVec[outBase + d] = cynnlSanitizeInput(inVec[inBase + d]);
        }
        break;

    case CYNNL_ENC_FREQUENCY: {
        uint o = outBase;
        if (sl.auxFlagOrFeatures != 0u) {
            for (uint d = 0u; d < sl.inputDim; ++d) {
                outVec[o++] = cynnlSanitizeInput(inVec[inBase + d]);
            }
        }
        for (uint d = 0u; d < sl.inputDim; ++d) {
            float x = cynnlSanitizeInput(inVec[inBase + d]);
            float halfScale = 0.5; // 2^(k-1), exact
            for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                float phase = CYNNL_FREQ_TWO_PI * cynnlFrequencyReduceTurns(x * halfScale);
                outVec[o++] = sin(phase);
                outVec[o++] = cos(phase);
                halfScale *= 2.0;
            }
        }
        break;
    }

    case CYNNL_ENC_TRIANGLE_WAVE: {
        uint o = outBase;
        if (sl.auxFlagOrFeatures != 0u) {
            for (uint d = 0u; d < sl.inputDim; ++d) {
                outVec[o++] = cynnlSanitizeInput(inVec[inBase + d]);
            }
        }
        for (uint d = 0u; d < sl.inputDim; ++d) {
            float x = cynnlTriangleWaveInput(inVec[inBase + d]);
            float scale = 1.0;
            for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                float p = x * scale;
                float u = p - floor(p);
                outVec[o++] = (u < 0.5) ? (4.0 * u - 1.0) : (3.0 - 4.0 * u);
                scale *= 2.0;
            }
        }
        break;
    }

    case CYNNL_ENC_ONE_BLOB: {
        uint B = sl.numLevelsOrFreqs;
        float invB = 1.0 / float(B);
        float invRadius = 0.5 * float(B); // radius = 2 / B
        for (uint d = 0u; d < sl.inputDim; ++d) {
            float x = cynnlSanitizeInput(inVec[inBase + d]);
            float prevCdf = cynnlQuarticCdf((0.0 - x) * invRadius);
            for (uint b = 0u; b < B; ++b) {
                float edgeR = float(b + 1u) * invB;
                float curCdf = cynnlQuarticCdf((edgeR - x) * invRadius);
                outVec[outBase + d * B + b] = curCdf - prevCdf;
                prevCdf = curCdf;
            }
        }
        break;
    }

    case CYNNL_ENC_SPHERICAL_HARMONICS: {
        float x = cynnlSanitizeInput(inVec[inBase + 0u]);
        float y = cynnlSanitizeInput(inVec[inBase + 1u]);
        float z = cynnlSanitizeInput(inVec[inBase + 2u]);
        if (sl.auxFlagOrFeatures != 0u) {
            float len = sqrt(x * x + y * y + z * z);
            float invLen = (len > 1e-8) ? (1.0 / len) : 0.0;
            x *= invLen;
            y *= invLen;
            z *= invLen;
        } else {
            float3 v = cynnlSphericalHarmonicsInput(float3(x, y, z));
            x = v.x; y = v.y; z = v.z;
        }
        uint L = sl.numLevelsOrFreqs;
        outVec[outBase + 0u] = 0.28209479177387814;
        outVec[outBase + 1u] = -0.4886025119029199 * y;
        outVec[outBase + 2u] =  0.4886025119029199 * z;
        outVec[outBase + 3u] = -0.4886025119029199 * x;
        if (L >= 3u) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            outVec[outBase + 4u] =  1.0925484305920792 * xy;
            outVec[outBase + 5u] = -1.0925484305920792 * yz;
            outVec[outBase + 6u] =  0.31539156525252005 * (3.0 * zz - 1.0);
            outVec[outBase + 7u] = -1.0925484305920792 * xz;
            outVec[outBase + 8u] =  0.5462742152960396 * (xx - yy);
            if (L >= 4u) {
                outVec[outBase + 9u]  = -0.5900435899266435 * y * (3.0 * xx - yy);
                outVec[outBase + 10u] =  2.890611442640554  * xy * z;
                outVec[outBase + 11u] = -0.4570457994644658 * y * (5.0 * zz - 1.0);
                outVec[outBase + 12u] =  0.3731763325901154 * z * (5.0 * zz - 3.0);
                outVec[outBase + 13u] = -0.4570457994644658 * x * (5.0 * zz - 1.0);
                outVec[outBase + 14u] =  1.445305721320277  * z * (xx - yy);
                outVec[outBase + 15u] = -0.5900435899266435 * x * (xx - 3.0 * yy);
            }
        }
        break;
    }

    case CYNNL_ENC_GRID_2D: {
        float u = cynnlGridCoord(inVec[inBase + 0u], sl.gridFlags);
        float v = cynnlGridCoord(inVec[inBase + 1u], sl.gridFlags);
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

            uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
            uint i00 = base + (iy * stride + ix) * F;
            uint i10 = base + (iy * stride + ix1) * F;
            uint i01 = base + (iy1 * stride + ix) * F;
            uint i11 = base + (iy1 * stride + ix1) * F;

            for (uint f = 0u; f < F; ++f) {
                outVec[outBase + l * F + f] =
                    w00 * gEncParams[i00 + f] +
                    w10 * gEncParams[i10 + f] +
                    w01 * gEncParams[i01 + f] +
                    w11 * gEncParams[i11 + f];
            }
        }
        break;
    }

    case CYNNL_ENC_HASH_GRID_3D: {
        float x = clamp(cynnlSanitizeInput(inVec[inBase + 0u]), 0.0, 1.0);
        float y = clamp(cynnlSanitizeInput(inVec[inBase + 1u]), 0.0, 1.0);
        float z = clamp(cynnlSanitizeInput(inVec[inBase + 2u]), 0.0, 1.0);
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

            float wx[2] = { 1.0 - fx, fx };
            float wy[2] = { 1.0 - fy, fy };
            float wz[2] = { 1.0 - fz, fz };

            uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
            for (uint f = 0u; f < F; ++f) {
                outVec[outBase + l * F + f] = 0.0;
            }
            for (uint dz = 0u; dz < 2u; ++dz) {
                for (uint dy = 0u; dy < 2u; ++dy) {
                    float wyz = wy[dy] * wz[dz];
                    for (uint dx = 0u; dx < 2u; ++dx) {
                        float w = wx[dx] * wyz;
                        uint idx = base + cynnlGridIndex3D(lvl, ix + dx, iy + dy, iz + dz) * F;
                        for (uint f = 0u; f < F; ++f) {
                            outVec[outBase + l * F + f] += w * gEncParams[idx + f];
                        }
                    }
                }
            }
        }
        break;
    }

    default:
        break;
    }
}

// Inline backward parameter gradient scatter for Grid2D / HashGrid3D
public void cynnlEncodeSliceBackwardParams<TGridLevels : ICynnlArray<CynnlGridLevelDesc>>(
    CynnlEncodingSliceDesc sl,
    TGridLevels gGridLevels,
    uint netEncBaseOffset,
    float inVec[CYNNL_MAX_HIDDEN],
    float dOutVec[CYNNL_MAX_HIDDEN],
    RWStructuredBuffer<uint> gEncGradsU32)
{
    uint inBase = sl.inputOffset;
    uint outBase = sl.outOffset;

    if (sl.type == CYNNL_ENC_GRID_2D) {
        float u = cynnlGridCoord(inVec[inBase + 0u], sl.gridFlags);
        float v = cynnlGridCoord(inVec[inBase + 1u], sl.gridFlags);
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

            uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
            uint i00 = base + (iy * stride + ix) * F;
            uint i10 = base + (iy * stride + ix1) * F;
            uint i01 = base + (iy1 * stride + ix) * F;
            uint i11 = base + (iy1 * stride + ix1) * F;

            for (uint f = 0u; f < F; ++f) {
                float g = dOutVec[outBase + l * F + f];
                cynnlAtomicAddFloat(gEncGradsU32, i00 + f, w00 * g);
                cynnlAtomicAddFloat(gEncGradsU32, i10 + f, w10 * g);
                cynnlAtomicAddFloat(gEncGradsU32, i01 + f, w01 * g);
                cynnlAtomicAddFloat(gEncGradsU32, i11 + f, w11 * g);
            }
        }
    } else if (sl.type == CYNNL_ENC_HASH_GRID_3D) {
        float x = clamp(cynnlSanitizeInput(inVec[inBase + 0u]), 0.0, 1.0);
        float y = clamp(cynnlSanitizeInput(inVec[inBase + 1u]), 0.0, 1.0);
        float z = clamp(cynnlSanitizeInput(inVec[inBase + 2u]), 0.0, 1.0);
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

            float wx[2] = { 1.0 - fx, fx };
            float wy[2] = { 1.0 - fy, fy };
            float wz[2] = { 1.0 - fz, fz };

            uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
            for (uint dz = 0u; dz < 2u; ++dz) {
                for (uint dy = 0u; dy < 2u; ++dy) {
                    float wyz = wy[dy] * wz[dz];
                    for (uint dx = 0u; dx < 2u; ++dx) {
                        float w = wx[dx] * wyz;
                        uint idx = base + cynnlGridIndex3D(lvl, ix + dx, iy + dy, iz + dz) * F;
                        for (uint f = 0u; f < F; ++f) {
                            float g = dOutVec[outBase + l * F + f];
                            cynnlAtomicAddFloat(gEncGradsU32, idx + f, w * g);
                        }
                    }
                }
            }
        }
    }
}

public void cynnlEncodeComposite<TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParams : ICynnlArray<float>>(
    uint sliceCount,
    uint paddedOutDim,
    TSlices gSlices,
    TGridLevels gGridLevels,
    TEncParams gEncParams,
    uint netEncBaseOffset,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    for (uint i = 0u; i < paddedOutDim; ++i) {
        outVec[i] = 0.0;
    }
    for (uint s = 0u; s < sliceCount; ++s) {
        cynnlEncodeSlice(gSlices[s], gGridLevels, gEncParams, netEncBaseOffset, inVec, outVec);
    }
}

// ===========================================================================
// FP16 (half2 packed) Inline Encoding Evaluators (2x less VRAM bandwidth!)
// Consumes VkNetwork::encodingParamsHalfBuffer() directly with zero copy.
// ===========================================================================
// halfElemBase must be even (cynnlLoadHalf2AsFloat2 takes any index).
public float2 cynnlLoadHalf2At<TEncParamsFp16 : ICynnlBytes>(TEncParamsFp16 gEncParamsFp16, uint halfElemBase) {
    uint word = gEncParamsFp16.Load(halfElemBase * 2u);
    return float2(f16tof32(word & 0xFFFFu), f16tof32(word >> 16u));
}

public void cynnlEncodeGrid2DFp16<TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes>(
    CynnlEncodingSliceDesc sl,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    uint netEncBaseOffset,
    float2 uvIn,
    inout float outVec[CYNNL_MAX_HIDDEN])
{
    float u = cynnlGridCoord(uvIn.x, sl.gridFlags);
    float v = cynnlGridCoord(uvIn.y, sl.gridFlags);
    uint L = sl.numLevelsOrFreqs;
    uint F = sl.auxFlagOrFeatures;
    uint outBase = sl.outOffset;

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

        uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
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
            outVec[outBase + l * 2u + 0u] = val.x;
            outVec[outBase + l * 2u + 1u] = val.y;
        } else if (pairs) {
            for (uint f = 0u; f < F; f += 2u) {
                float2 val = w00 * cynnlLoadHalf2At(gEncParamsFp16, i00 + f) +
                             w10 * cynnlLoadHalf2At(gEncParamsFp16, i10 + f) +
                             w01 * cynnlLoadHalf2At(gEncParamsFp16, i01 + f) +
                             w11 * cynnlLoadHalf2At(gEncParamsFp16, i11 + f);
                outVec[outBase + l * F + f + 0u] = val.x;
                outVec[outBase + l * F + f + 1u] = val.y;
            }
        } else {
            for (uint f = 0u; f < F; ++f) {
                outVec[outBase + l * F + f] =
                    w00 * cynnlLoadHalfAsFloat(gEncParamsFp16, i00 + f) +
                    w10 * cynnlLoadHalfAsFloat(gEncParamsFp16, i10 + f) +
                    w01 * cynnlLoadHalfAsFloat(gEncParamsFp16, i01 + f) +
                    w11 * cynnlLoadHalfAsFloat(gEncParamsFp16, i11 + f);
            }
        }
    }
}

public void cynnlEncodeHashGrid3DFp16<TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes>(
    CynnlEncodingSliceDesc sl,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    uint netEncBaseOffset,
    float3 posIn,
    inout float outVec[CYNNL_MAX_HIDDEN])
{
    float x = clamp(cynnlSanitizeInput(posIn.x), 0.0, 1.0);
    float y = clamp(cynnlSanitizeInput(posIn.y), 0.0, 1.0);
    float z = clamp(cynnlSanitizeInput(posIn.z), 0.0, 1.0);
    uint L = sl.numLevelsOrFreqs;
    uint F = sl.auxFlagOrFeatures;
    uint outBase = sl.outOffset;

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

        uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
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
            outVec[outBase + l * 2u + 0u] = val.x;
            outVec[outBase + l * 2u + 1u] = val.y;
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
                outVec[outBase + l * F + f + 0u] = val.x;
                outVec[outBase + l * F + f + 1u] = val.y;
            }
        } else {
            for (uint f = 0u; f < F; ++f) {
                outVec[outBase + l * F + f] =
                    w000 * cynnlLoadHalfAsFloat(gEncParamsFp16, c000 + f) +
                    w100 * cynnlLoadHalfAsFloat(gEncParamsFp16, c100 + f) +
                    w010 * cynnlLoadHalfAsFloat(gEncParamsFp16, c010 + f) +
                    w110 * cynnlLoadHalfAsFloat(gEncParamsFp16, c110 + f) +
                    w001 * cynnlLoadHalfAsFloat(gEncParamsFp16, c001 + f) +
                    w101 * cynnlLoadHalfAsFloat(gEncParamsFp16, c101 + f) +
                    w011 * cynnlLoadHalfAsFloat(gEncParamsFp16, c011 + f) +
                    w111 * cynnlLoadHalfAsFloat(gEncParamsFp16, c111 + f);
            }
        }
    }
}

public void cynnlEncodeSliceFp16<TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes>(
    CynnlEncodingSliceDesc sl,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    uint netEncBaseOffset,
    float inVec[CYNNL_MAX_HIDDEN],
    inout float outVec[CYNNL_MAX_HIDDEN])
{
    uint inBase = sl.inputOffset;
    uint outBase = sl.outOffset;

    switch (sl.type) {
    case CYNNL_ENC_IDENTITY:
        for (uint d = 0u; d < sl.inputDim; ++d) {
            outVec[outBase + d] = cynnlSanitizeInput(inVec[inBase + d]);
        }
        break;

    case CYNNL_ENC_FREQUENCY: {
        uint o = outBase;
        if (sl.auxFlagOrFeatures != 0u) {
            for (uint d = 0u; d < sl.inputDim; ++d) outVec[o++] = cynnlSanitizeInput(inVec[inBase + d]);
        }
        for (uint d = 0u; d < sl.inputDim; ++d) {
            float x = cynnlSanitizeInput(inVec[inBase + d]);
            float halfScale = 0.5; // 2^(k-1), exact
            for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                float phase = CYNNL_FREQ_TWO_PI * cynnlFrequencyReduceTurns(x * halfScale);
                outVec[o++] = sin(phase);
                outVec[o++] = cos(phase);
                halfScale *= 2.0;
            }
        }
        break;
    }

    case CYNNL_ENC_TRIANGLE_WAVE: {
        uint o = outBase;
        if (sl.auxFlagOrFeatures != 0u) {
            for (uint d = 0u; d < sl.inputDim; ++d) outVec[o++] = cynnlSanitizeInput(inVec[inBase + d]);
        }
        for (uint d = 0u; d < sl.inputDim; ++d) {
            float x = cynnlTriangleWaveInput(inVec[inBase + d]);
            float scale = 1.0;
            for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                float p = x * scale;
                float u = p - floor(p);
                outVec[o++] = (u < 0.5) ? (4.0 * u - 1.0) : (3.0 - 4.0 * u);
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
            float x = cynnlSanitizeInput(inVec[inBase + d]);
            float prevCdf = cynnlQuarticCdf((0.0 - x) * invRadius);
            for (uint b = 0u; b < B; ++b) {
                float edgeR = float(b + 1u) * invB;
                float curCdf = cynnlQuarticCdf((edgeR - x) * invRadius);
                outVec[outBase + d * B + b] = curCdf - prevCdf;
                prevCdf = curCdf;
            }
        }
        break;
    }

    case CYNNL_ENC_SPHERICAL_HARMONICS: {
        float x = cynnlSanitizeInput(inVec[inBase + 0u]);
        float y = cynnlSanitizeInput(inVec[inBase + 1u]);
        float z = cynnlSanitizeInput(inVec[inBase + 2u]);
        if (sl.auxFlagOrFeatures != 0u) {
            float len = sqrt(x * x + y * y + z * z);
            float invLen = (len > 1e-8) ? (1.0 / len) : 0.0;
            x *= invLen; y *= invLen; z *= invLen;
        } else {
            float3 v = cynnlSphericalHarmonicsInput(float3(x, y, z));
            x = v.x; y = v.y; z = v.z;
        }
        uint L = sl.numLevelsOrFreqs;
        outVec[outBase + 0u] = 0.28209479177387814;
        outVec[outBase + 1u] = -0.4886025119029199 * y;
        outVec[outBase + 2u] =  0.4886025119029199 * z;
        outVec[outBase + 3u] = -0.4886025119029199 * x;
        if (L >= 3u) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            outVec[outBase + 4u] =  1.0925484305920792 * xy;
            outVec[outBase + 5u] = -1.0925484305920792 * yz;
            outVec[outBase + 6u] =  0.31539156525252005 * (3.0 * zz - 1.0);
            outVec[outBase + 7u] = -1.0925484305920792 * xz;
            outVec[outBase + 8u] =  0.5462742152960396 * (xx - yy);
            if (L >= 4u) {
                outVec[outBase + 9u]  = -0.5900435899266435 * y * (3.0 * xx - yy);
                outVec[outBase + 10u] =  2.890611442640554  * xy * z;
                outVec[outBase + 11u] = -0.4570457994644658 * y * (5.0 * zz - 1.0);
                outVec[outBase + 12u] =  0.3731763325901154 * z * (5.0 * zz - 3.0);
                outVec[outBase + 13u] = -0.4570457994644658 * x * (5.0 * zz - 1.0);
                outVec[outBase + 14u] =  1.445305721320277  * z * (xx - yy);
                outVec[outBase + 15u] = -0.5900435899266435 * x * (xx - 3.0 * yy);
            }
        }
        break;
    }

    case CYNNL_ENC_GRID_2D:
        cynnlEncodeGrid2DFp16(sl, gGridLevels, gEncParamsFp16, netEncBaseOffset,
                              float2(cynnlSanitizeInput(inVec[inBase + 0u]), cynnlSanitizeInput(inVec[inBase + 1u])), outVec);
        break;

    case CYNNL_ENC_HASH_GRID_3D:
        cynnlEncodeHashGrid3DFp16(sl, gGridLevels, gEncParamsFp16, netEncBaseOffset,
                                  float3(cynnlSanitizeInput(inVec[inBase + 0u]), cynnlSanitizeInput(inVec[inBase + 1u]), cynnlSanitizeInput(inVec[inBase + 2u])), outVec);
        break;

    default:
        break;
    }
}

public void cynnlEncodeCompositeFp16<TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes>(
    uint sliceCount,
    uint paddedOutDim,
    TSlices gSlices,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    uint netEncBaseOffset,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    for (uint i = 0u; i < paddedOutDim; ++i) {
        outVec[i] = 0.0;
    }
    for (uint s = 0u; s < sliceCount; ++s) {
        cynnlEncodeSliceFp16(gSlices[s], gGridLevels, gEncParamsFp16, netEncBaseOffset, inVec, outVec);
    }
}
