// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Universal single-pass FUSED Encoding (FP16 half2) + MLP Inference kernels
// for GpuFp16 (all Vulkan 1.3 GPUs & Lavapipe) and GpuDp4a (INT8 dot4add_i8packed).

module mlp_infer_fused_fp16;

import cynnl;

struct FusedUniversalPC {
    uint sampleCount;
    uint useIndirectCount;
    uint maxSamples;
    uint rawInputDim;
    uint encodedDim;
    uint sliceCount;
    uint netEncBaseOffset;
    uint outputDim;
    uint numLayers;
    uint netMlpParamOffset;
    uint netQuantWeightByteOffset;
    uint netQuantScaleOffset;
    uint indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

[[vk::push_constant]]
ConstantBuffer<FusedUniversalPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(2, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(4, 0)]] ByteAddressBuffer                        gFp16Params;
[[vk::binding(5, 0)]] StructuredBuffer<float>                  gInputs;
[[vk::binding(6, 0)]] RWStructuredBuffer<float>                gOutputs;
[[vk::binding(7, 0)]] StructuredBuffer<uint>                   gIndirectCount;
// Additional bindings for DP4a entry point
[[vk::binding(8, 0)]] ByteAddressBuffer                        gInt8Weights;
[[vk::binding(9, 0)]] StructuredBuffer<float>                  gInt8Scales;
[[vk::binding(10, 0)]] StructuredBuffer<float>                 gMlpFloatParams;

// Hidden width fixed at pipeline creation (VkNetwork passes cfg.mlp.hiddenWidth as specialization
// constant 0), so the driver folds the width dispatch to one variant and sizes registers for it.
// 0 = read it from the layers (a pipeline built without specialization).
[vk::constant_id(0)] const uint kCynnlSpecHiddenWidth = 0u;

// Hidden width of the bound network: layer 0 maps the encoded input to the hidden width whenever
// there is a hidden layer (numLayers >= 2); otherwise the dispatchers fall back to the dynamic
// evaluators whatever this returns.
uint hiddenWidthFromLayers() {
    return (kCynnlSpecHiddenWidth != 0u) ? kCynnlSpecHiddenWidth : gLayers[0].outDim;
}

// Widest DP4a variant the dispatch may pick: all of them once the width is specialized.
uint dp4aAutoMaxWidth() {
    return (kCynnlSpecHiddenWidth != 0u) ? 128u : CYNNL_MLP_DP4A_AUTO_MAX_WIDTH;
}

void encodeSampleDirectToFloatBuf(uint sampleInBase, out float buf[CYNNL_MAX_HIDDEN]) {
    for (uint i = 0u; i < pc.encodedDim; ++i) {
        buf[i] = 0.0;
    }

    for (uint slIdx = 0u; slIdx < pc.sliceCount; ++slIdx) {
        CynnlEncodingSliceDesc sl = gSlices[slIdx];
        uint inBase = sampleInBase + sl.inputOffset;
        uint outBase = sl.outOffset;

        switch (sl.type) {
        case CYNNL_ENC_IDENTITY:
            for (uint d = 0u; d < sl.inputDim; ++d) buf[outBase + d] = cynnlSanitizeInput(gInputs[inBase + d]);
            break;

        case CYNNL_ENC_FREQUENCY: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) buf[o++] = cynnlSanitizeInput(gInputs[inBase + d]);
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlSanitizeInput(gInputs[inBase + d]);
                float halfScale = 0.5; // 2^(k-1), exact
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float phase = CYNNL_FREQ_TWO_PI * cynnlFrequencyReduceTurns(x * halfScale);
                    buf[o++] = sin(phase);
                    buf[o++] = cos(phase);
                    halfScale *= 2.0;
                }
            }
            break;
        }

        case CYNNL_ENC_TRIANGLE_WAVE: {
            uint o = outBase;
            if (sl.auxFlagOrFeatures != 0u) {
                for (uint d = 0u; d < sl.inputDim; ++d) buf[o++] = cynnlSanitizeInput(gInputs[inBase + d]);
            }
            for (uint d = 0u; d < sl.inputDim; ++d) {
                float x = cynnlTriangleWaveInput(gInputs[inBase + d]);
                float scale = 1.0;
                for (uint k = 0u; k < sl.numLevelsOrFreqs; ++k) {
                    float p = x * scale;
                    float u = p - floor(p);
                    buf[o++] = (u < 0.5) ? (4.0 * u - 1.0) : (3.0 - 4.0 * u);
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
                    buf[outBase + d * B + b] = curCdf - prevCdf;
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
            buf[outBase + 0u] = 0.28209479177387814;
            buf[outBase + 1u] = -0.4886025119029199 * y;
            buf[outBase + 2u] =  0.4886025119029199 * z;
            buf[outBase + 3u] = -0.4886025119029199 * x;
            if (L >= 3u) {
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, yz = y * z, xz = x * z;
                buf[outBase + 4u] =  1.0925484305920792 * xy;
                buf[outBase + 5u] = -1.0925484305920792 * yz;
                buf[outBase + 6u] =  0.31539156525252005 * (3.0 * zz - 1.0);
                buf[outBase + 7u] = -1.0925484305920792 * xz;
                buf[outBase + 8u] =  0.5462742152960396 * (xx - yy);
                if (L >= 4u) {
                    buf[outBase + 9u]  = -0.5900435899266435 * y * (3.0 * xx - yy);
                    buf[outBase + 10u] =  2.890611442640554  * xy * z;
                    buf[outBase + 11u] = -0.4570457994644658 * y * (5.0 * zz - 1.0);
                    buf[outBase + 12u] =  0.3731763325901154 * z * (5.0 * zz - 3.0);
                    buf[outBase + 13u] = -0.4570457994644658 * x * (5.0 * zz - 1.0);
                    buf[outBase + 14u] =  1.445305721320277  * z * (xx - yy);
                    buf[outBase + 15u] = -0.5900435899266435 * x * (xx - 3.0 * yy);
                }
            }
            break;
        }

        case CYNNL_ENC_GRID_2D:
            cynnlEncodeGrid2DFp16(sl, gGridLevels, gEncParamsFp16, pc.netEncBaseOffset,
                                  float2(cynnlSanitizeInput(gInputs[inBase + 0u]), cynnlSanitizeInput(gInputs[inBase + 1u])), buf);
            break;

        case CYNNL_ENC_HASH_GRID_3D:
            cynnlEncodeHashGrid3DFp16(sl, gGridLevels, gEncParamsFp16, pc.netEncBaseOffset,
                                      float3(cynnlSanitizeInput(gInputs[inBase + 0u]), cynnlSanitizeInput(gInputs[inBase + 1u]), cynnlSanitizeInput(gInputs[inBase + 2u])), buf);
            break;

        default:
            break;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInferFusedFp16(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    float buf[CYNNL_MAX_HIDDEN];
    encodeSampleDirectToFloatBuf(s * pc.rawInputDim, buf);

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    cynnlMlpEvalFp16Auto(hiddenWidthFromLayers(), pc.numLayers, pc.netMlpParamOffset, gLayers, gFp16Params, ap, buf);

    uint outBase = s * pc.outputDim;
    for (uint o = 0u; o < pc.outputDim; ++o) {
        gOutputs[outBase + o] = buf[o];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInferFusedDp4a(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    float buf[CYNNL_MAX_HIDDEN];
    encodeSampleDirectToFloatBuf(s * pc.rawInputDim, buf);

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    cynnlMlpEvalDp4aAutoUpTo(hiddenWidthFromLayers(), dp4aAutoMaxWidth(), pc.numLayers, pc.netQuantWeightByteOffset,
                         pc.netQuantScaleOffset, pc.netMlpParamOffset, gLayers, gInt8Weights,
                         gInt8Scales, gMlpFloatParams, ap, buf);

    uint outBase = s * pc.outputDim;
    for (uint o = 0u; o < pc.outputDim; ++o) {
        gOutputs[outBase + o] = buf[o];
    }
}
