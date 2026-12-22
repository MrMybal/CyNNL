// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Zero-spill, 2D level-parallel (folded x/y = sample, z = grid level) encoding backward
// kernel for Grid2D & HashGrid3D. Supports hardware float32 InterlockedAdd
// (VK_EXT_shader_atomic_float) when CYNNL_USE_HW_FLOAT_ATOMIC=1, with universal CAS fallback.

module encode_backward;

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
[[vk::binding(3, 0)]] StructuredBuffer<float>                  gDEncoded;
#ifdef CYNNL_USE_HW_FLOAT_ATOMIC
[[vk::binding(4, 0)]] RWStructuredBuffer<float>                gEncGrads;
#else
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>                 gEncGrads;
#endif
[[vk::binding(5, 0)]] StructuredBuffer<uint>                   gIndirectCount;

void addGrad(uint idx, float delta) {
    if (delta == 0.0) return;
#ifdef CYNNL_USE_HW_FLOAT_ATOMIC
    InterlockedAdd(gEncGrads[idx], delta);
#else
    cynnlAtomicAddFloat(gEncGrads, idx, delta);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainEncodeBackward(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    // x/y: folded linear sample groups, z: grid level
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    uint l = tid.y;
    if (s >= count) {
        return;
    }

    uint sampleInBase = s * pc.inputDim;
    uint sampleOutBase = s * pc.encodedDim;

    for (uint slIdx = 0u; slIdx < pc.sliceCount; ++slIdx) {
        CynnlEncodingSliceDesc sl = gSlices[slIdx];
        if (l >= sl.numLevelsOrFreqs) {
            continue;
        }
        uint inBase = sampleInBase + sl.inputOffset;
        uint outBase = sampleOutBase + sl.outOffset;

        if (sl.type == CYNNL_ENC_GRID_2D) {
            float u = cynnlGridCoord(gInputs[inBase + 0u], sl.gridFlags);
            float v = cynnlGridCoord(gInputs[inBase + 1u], sl.gridFlags);
            uint F = sl.auxFlagOrFeatures;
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
                float g = gDEncoded[outBase + l * F + f];
                addGrad(i00 + f, w00 * g);
                addGrad(i10 + f, w10 * g);
                addGrad(i01 + f, w01 * g);
                addGrad(i11 + f, w11 * g);
            }
        } else if (sl.type == CYNNL_ENC_HASH_GRID_3D) {
            float x = clamp(cynnlSanitizeInput(gInputs[inBase + 0u]), 0.0, 1.0);
            float y = clamp(cynnlSanitizeInput(gInputs[inBase + 1u]), 0.0, 1.0);
            float z = clamp(cynnlSanitizeInput(gInputs[inBase + 2u]), 0.0, 1.0);
            uint F = sl.auxFlagOrFeatures;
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

            for (uint f = 0u; f < F; ++f) {
                float g = gDEncoded[outBase + l * F + f];
                if (g == 0.0) continue;
                addGrad(c000 + f, w000 * g);
                addGrad(c100 + f, w100 * g);
                addGrad(c010 + f, w010 * g);
                addGrad(c110 + f, w110 * g);
                addGrad(c001 + f, w001 * g);
                addGrad(c101 + f, w101 * g);
                addGrad(c011 + f, w011 * g);
                addGrad(c111 + f, w111 * g);
            }
        }
    }
}
