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
    public uint pad0;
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
public void cynnlEncodeSlice(
    CynnlEncodingSliceDesc sl,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    StructuredBuffer<float> gEncParams,
    uint netEncBaseOffset,
    float inVec[CYNNL_MAX_HIDDEN],
    inout float outVec[CYNNL_MAX_HIDDEN])
{
    uint inBase = sl.inputOffset;
    uint outBase = sl.outOffset;

    switch (sl.type) {
    case CYNNL_ENC_IDENTITY:
        for (uint d = 0u; d < sl.inputDim; ++d) {
            outVec[outBase + d] = inVec[inBase + d];
        }
        break;

    case CYNNL_ENC_FREQUENCY: {
        uint o = outBase;
        if (sl.auxFlagOrFeatures != 0u) {
            for (uint d = 0u; d < sl.inputDim; ++d) {
                outVec[o++] = inVec[inBase + d];
            }
        }
        for (uint d = 0u; d < sl.inputDim; ++d) {
            float x = inVec[inBase + d];
            float freq = CYNNL_PI;
            for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                float phase = x * freq;
                outVec[o++] = sin(phase);
                outVec[o++] = cos(phase);
                freq *= 2.0;
            }
        }
        break;
    }

    case CYNNL_ENC_TRIANGLE_WAVE: {
        uint o = outBase;
        if (sl.auxFlagOrFeatures != 0u) {
            for (uint d = 0u; d < sl.inputDim; ++d) {
                outVec[o++] = inVec[inBase + d];
            }
        }
        for (uint d = 0u; d < sl.inputDim; ++d) {
            float x = inVec[inBase + d];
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
            float x = inVec[inBase + d];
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
        float x = inVec[inBase + 0u];
        float y = inVec[inBase + 1u];
        float z = inVec[inBase + 2u];
        if (sl.auxFlagOrFeatures != 0u) {
            float len = sqrt(x * x + y * y + z * z);
            float invLen = (len > 1e-8) ? (1.0 / len) : 0.0;
            x *= invLen;
            y *= invLen;
            z *= invLen;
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
        float u = clamp(inVec[inBase + 0u], 0.0, 1.0);
        float v = clamp(inVec[inBase + 1u], 0.0, 1.0);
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

            float w00 = (1.0 - fx) * (1.0 - fy);
            float w10 = fx * (1.0 - fy);
            float w01 = (1.0 - fx) * fy;
            float w11 = fx * fy;

            uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
            uint i00 = base + (iy * stride + ix) * F;
            uint i10 = base + (iy * stride + (ix + 1u)) * F;
            uint i01 = base + ((iy + 1u) * stride + ix) * F;
            uint i11 = base + ((iy + 1u) * stride + (ix + 1u)) * F;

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
        float x = clamp(inVec[inBase + 0u], 0.0, 1.0);
        float y = clamp(inVec[inBase + 1u], 0.0, 1.0);
        float z = clamp(inVec[inBase + 2u], 0.0, 1.0);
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
public void cynnlEncodeSliceBackwardParams(
    CynnlEncodingSliceDesc sl,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    uint netEncBaseOffset,
    float inVec[CYNNL_MAX_HIDDEN],
    float dOutVec[CYNNL_MAX_HIDDEN],
    RWStructuredBuffer<uint> gEncGradsU32)
{
    uint inBase = sl.inputOffset;
    uint outBase = sl.outOffset;

    if (sl.type == CYNNL_ENC_GRID_2D) {
        float u = clamp(inVec[inBase + 0u], 0.0, 1.0);
        float v = clamp(inVec[inBase + 1u], 0.0, 1.0);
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

            float w00 = (1.0 - fx) * (1.0 - fy);
            float w10 = fx * (1.0 - fy);
            float w01 = (1.0 - fx) * fy;
            float w11 = fx * fy;

            uint base = netEncBaseOffset + sl.paramOffset + lvl.paramOffset;
            uint i00 = base + (iy * stride + ix) * F;
            uint i10 = base + (iy * stride + (ix + 1u)) * F;
            uint i01 = base + ((iy + 1u) * stride + ix) * F;
            uint i11 = base + ((iy + 1u) * stride + (ix + 1u)) * F;

            for (uint f = 0u; f < F; ++f) {
                float g = dOutVec[outBase + l * F + f];
                cynnlAtomicAddFloat(gEncGradsU32, i00 + f, w00 * g);
                cynnlAtomicAddFloat(gEncGradsU32, i10 + f, w10 * g);
                cynnlAtomicAddFloat(gEncGradsU32, i01 + f, w01 * g);
                cynnlAtomicAddFloat(gEncGradsU32, i11 + f, w11 * g);
            }
        }
    } else if (sl.type == CYNNL_ENC_HASH_GRID_3D) {
        float x = clamp(inVec[inBase + 0u], 0.0, 1.0);
        float y = clamp(inVec[inBase + 1u], 0.0, 1.0);
        float z = clamp(inVec[inBase + 2u], 0.0, 1.0);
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

public void cynnlEncodeComposite(
    uint sliceCount,
    uint paddedOutDim,
    StructuredBuffer<CynnlEncodingSliceDesc> gSlices,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    StructuredBuffer<float> gEncParams,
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
