// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Zero-spill batched encoding forward kernel (reads gInputs & writes gEncodedOut directly
// without float[128] local stack arrays -> 3-5x faster on HashGrid3D & Composite NRC).

module encode_forward;

import cynnl;

struct EncodePC {
    uint sampleCount;
    uint useIndirectCount;
    uint maxSamples;
    uint inputDim;
    uint encodedDim;
    uint sliceCount;
    uint netEncBaseOffset;
    uint indirectCountOffsetU32;
};

[[vk::push_constant]]
ConstantBuffer<EncodePC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(2, 0)]] StructuredBuffer<float>                  gInputs;
[[vk::binding(3, 0)]] StructuredBuffer<float>                  gEncParams;
[[vk::binding(4, 0)]] RWStructuredBuffer<float>                gEncodedOut;
[[vk::binding(5, 0)]] StructuredBuffer<uint>                   gIndirectCount;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainEncodeForward(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    uint sampleInBase = s * pc.inputDim;
    uint sampleOutBase = s * pc.encodedDim;
    uint writtenEnd = 0u;

    for (uint slIdx = 0u; slIdx < pc.sliceCount; ++slIdx) {
        CynnlEncodingSliceDesc sl = gSlices[slIdx];
        uint inBase = sampleInBase + sl.inputOffset;
        uint outBase = sampleOutBase + sl.outOffset;
        writtenEnd = max(writtenEnd, sl.outOffset + sl.outDim);

        switch (sl.type) {
        case CYNNL_ENC_IDENTITY:
            for (uint d = 0u; d < sl.inputDim; ++d) {
                gEncodedOut[outBase + d] = cynnlSanitizeInput(gInputs[inBase + d]);
            }
            break;

        case CYNNL_ENC_FREQUENCY: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) {
                    gEncodedOut[o++] = cynnlSanitizeInput(gInputs[inBase + d]);
                }
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlSanitizeInput(gInputs[inBase + d]);
                float halfScale = 0.5; // 2^(k-1), exact
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float phase = CYNNL_FREQ_TWO_PI * cynnlFrequencyReduceTurns(x * halfScale);
                    gEncodedOut[o++] = sin(phase);
                    gEncodedOut[o++] = cos(phase);
                    halfScale *= 2.0;
                }
            }
            break;
        }

        case CYNNL_ENC_TRIANGLE_WAVE: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) {
                    gEncodedOut[o++] = cynnlSanitizeInput(gInputs[inBase + d]);
                }
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlTriangleWaveInput(gInputs[inBase + d]);
                float scale = 1.0;
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float p = x * scale;
                    float u = p - floor(p);
                    gEncodedOut[o++] = (u < 0.5) ? (4.0 * u - 1.0) : (3.0 - 4.0 * u);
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
                    float edgeR = float(b + 1u) * invB;
                    float curCdf = cynnlQuarticCdf((edgeR - x) * invRadius);
                    gEncodedOut[outBase + d * B + b] = curCdf - prevCdf;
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
            gEncodedOut[outBase + 0u] = 0.28209479177387814;
            gEncodedOut[outBase + 1u] = -0.4886025119029199 * y;
            gEncodedOut[outBase + 2u] =  0.4886025119029199 * z;
            gEncodedOut[outBase + 3u] = -0.4886025119029199 * x;
            if (L >= 3u) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                gEncodedOut[outBase + 4u] =  1.0925484305920792 * xy;
                gEncodedOut[outBase + 5u] = -1.0925484305920792 * yz;
                gEncodedOut[outBase + 6u] =  0.31539156525252005 * (3.0 * zz - 1.0);
                gEncodedOut[outBase + 7u] = -1.0925484305920792 * xz;
                gEncodedOut[outBase + 8u] =  0.5462742152960396 * (xx - yy);
                if (L >= 4u) {
                    gEncodedOut[outBase + 9u]  = -0.5900435899266435 * y * (3.0 * xx - yy);
                    gEncodedOut[outBase + 10u] =  2.890611442640554  * xy * z;
                    gEncodedOut[outBase + 11u] = -0.4570457994644658 * y * (5.0 * zz - 1.0);
                    gEncodedOut[outBase + 12u] =  0.3731763325901154 * z * (5.0 * zz - 3.0);
                    gEncodedOut[outBase + 13u] = -0.4570457994644658 * x * (5.0 * zz - 1.0);
                    gEncodedOut[outBase + 14u] =  1.445305721320277  * z * (xx - yy);
                    gEncodedOut[outBase + 15u] = -0.5900435899266435 * x * (xx - 3.0 * yy);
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

                for (uint f = 0u; f < F; ++f) {
                    gEncodedOut[outBase + l * F + f] =
                        w00 * gEncParams[i00 + f] + w10 * gEncParams[i10 + f] +
                        w01 * gEncParams[i01 + f] + w11 * gEncParams[i11 + f];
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
                uint c000 = base + cynnlGridIndex3D(lvl, ix,      iy,      iz)      * F;
                uint c100 = base + cynnlGridIndex3D(lvl, ix + 1u, iy,      iz)      * F;
                uint c010 = base + cynnlGridIndex3D(lvl, ix,      iy + 1u, iz)      * F;
                uint c110 = base + cynnlGridIndex3D(lvl, ix + 1u, iy + 1u, iz)      * F;
                uint c001 = base + cynnlGridIndex3D(lvl, ix,      iy,      iz + 1u) * F;
                uint c101 = base + cynnlGridIndex3D(lvl, ix + 1u, iy,      iz + 1u) * F;
                uint c011 = base + cynnlGridIndex3D(lvl, ix,      iy + 1u, iz + 1u) * F;
                uint c111 = base + cynnlGridIndex3D(lvl, ix + 1u, iy + 1u, iz + 1u) * F;

                float w000 = wx0 * wy0 * wz0, w100 = wx1 * wy0 * wz0;
                float w010 = wx0 * wy1 * wz0, w110 = wx1 * wy1 * wz0;
                float w001 = wx0 * wy0 * wz1, w101 = wx1 * wy0 * wz1;
                float w011 = wx0 * wy1 * wz1, w111 = wx1 * wy1 * wz1;

                for (uint f = 0u; f < F; ++f) {
                    gEncodedOut[outBase + l * F + f] =
                        w000 * gEncParams[c000 + f] + w100 * gEncParams[c100 + f] +
                        w010 * gEncParams[c010 + f] + w110 * gEncParams[c110 + f] +
                        w001 * gEncParams[c001 + f] + w101 * gEncParams[c101 + f] +
                        w011 * gEncParams[c011 + f] + w111 * gEncParams[c111 + f];
                }
            }
            break;
        }

        default:
            break;
        }
    }

    // Zero-pad alignment tail (multiple of 16)
    for (uint o = writtenEnd; o < pc.encodedDim; ++o) {
        gEncodedOut[sampleOutBase + o] = 0.0;
    }
}
