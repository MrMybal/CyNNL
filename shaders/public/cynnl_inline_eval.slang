// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Inline inference contract (v0.3, roadmap I6): one fixed-size descriptor block that tells a host
// shader everything it needs to encode + evaluate one sample of a VkNetwork inline (fragment,
// compute, ray tracing), without hard-coding dimensions, per-network strides or activation
// parameters. Filled on the host by cynnl::vk::makeInlineEvalDesc() / InlineEvalDescBuffer
// (include/cynnl/vk/inline_eval.hpp) from VkNetwork's public API.
//
//   import cynnl;                      // re-exports this module (FP16 + DP4a evaluators)
//   import cynnl_inline_eval_coopvec;  // cynnlEvalInlineCoopVec (VK_NV_cooperative_vector)
//
// Network buffers, in the order returned by cynnl::vk::inlineInferBindings() (InlineBinding):
//   CYNNL_INLINE_BINDING_ENC_SLICES        StructuredBuffer<CynnlEncodingSliceDesc>
//   CYNNL_INLINE_BINDING_GRID_LEVELS       StructuredBuffer<CynnlGridLevelDesc>
//   CYNNL_INLINE_BINDING_ENC_PARAMS_FP16   ByteAddressBuffer (packed half encoding parameters)
//   CYNNL_INLINE_BINDING_MLP_LAYERS        StructuredBuffer<CynnlLayerDesc>
//   CYNNL_INLINE_BINDING_MLP_FP16          ByteAddressBuffer (packed half MLP parameters)
//   CYNNL_INLINE_BINDING_INT8_WEIGHTS      ByteAddressBuffer (DP4a)
//   CYNNL_INLINE_BINDING_INT8_SCALES       StructuredBuffer<float> (DP4a)
//   CYNNL_INLINE_BINDING_MLP_FP32          StructuredBuffer<float> (DP4a biases)
//   CYNNL_INLINE_BINDING_COOP_LAYERS       StructuredBuffer<CynnlCoopLayerMeta> (CoopVec)
//   CYNNL_INLINE_BINDING_COOP_WEIGHTS      ByteAddressBuffer (CoopVec, row-major or optimal)
//   CYNNL_INLINE_BINDING_COOP_BIASES       ByteAddressBuffer (CoopVec)
// These are indices into that list, not Vulkan binding numbers: the host chooses its own layout.
// Per-path subsets (cynnl::vk::InlineInferBindings::forPath) keep the same relative order.
//
// Per-layer offsets live in the layer descriptor buffers (CynnlLayerDesc / CynnlCoopLayerMeta),
// which the evaluators read; the descriptor only carries per-NETWORK strides.

module cynnl_inline_eval;

import cynnl_common;
import cynnl_encodings;
import cynnl_mlp_inline;

public static const uint CYNNL_INLINE_EVAL_DESC_VERSION = 1u;

public static const uint CYNNL_INLINE_BINDING_ENC_SLICES      = 0u;
public static const uint CYNNL_INLINE_BINDING_GRID_LEVELS     = 1u;
public static const uint CYNNL_INLINE_BINDING_ENC_PARAMS_FP16 = 2u;
public static const uint CYNNL_INLINE_BINDING_MLP_LAYERS      = 3u;
public static const uint CYNNL_INLINE_BINDING_MLP_FP16        = 4u;
public static const uint CYNNL_INLINE_BINDING_INT8_WEIGHTS    = 5u;
public static const uint CYNNL_INLINE_BINDING_INT8_SCALES     = 6u;
public static const uint CYNNL_INLINE_BINDING_MLP_FP32        = 7u;
public static const uint CYNNL_INLINE_BINDING_COOP_LAYERS     = 8u;
public static const uint CYNNL_INLINE_BINDING_COOP_WEIGHTS    = 9u;
public static const uint CYNNL_INLINE_BINDING_COOP_BIASES     = 10u;
public static const uint CYNNL_INLINE_BINDING_COUNT           = 11u;

// CynnlInlineEvalDesc.flags
public static const uint CYNNL_INLINE_FLAG_USE_EMA        = 1u; // bound parameters are the EMA copy
public static const uint CYNNL_INLINE_FLAG_DP4A_LIVE      = 2u; // INT8 buffers re-quantized by every train step
public static const uint CYNNL_INLINE_FLAG_COOPVEC_LIVE   = 4u; // CoopVec buffers re-synced by every train step
public static const uint CYNNL_INLINE_FLAG_HAS_ENC_PARAMS = 8u; // the encoding has trainable grids
public static const uint CYNNL_INLINE_FLAG_COOPVEC_READY  = 16u; // v0.4: the CoopVec buffers hold this network
                                                                // (shape supported, and kept in sync or frozen)

// 128-byte block, scalars only (identical std140 / std430 / scalar layout): bind it as a
// ConstantBuffer, a StructuredBuffer element or push constants. Mirrors cynnl::vk::InlineEvalDesc.
public struct CynnlInlineEvalDesc {
    public uint version;               // CYNNL_INLINE_EVAL_DESC_VERSION
    public uint inputDim;              // raw input floats per sample
    public uint encodedDim;            // encoding output (MLP input) width
    public uint paddedEncodedDim;      // encodedDim rounded up to 16 (CoopVec input width)
    public uint outputDim;
    public uint hiddenWidth;
    public uint numLayers;             // hidden layers + 1
    public uint sliceCount;            // entries of the encoding slice buffer
    public uint networkCount;
    public uint encParamStride;        // elements per network in the encoding parameter buffers
    public uint mlpParamStride;        // elements per network in the FP16 / FP32 MLP buffers
    public uint int8WeightByteStride;  // bytes per network in the INT8 weight buffer
    public uint int8ScaleStride;       // floats per network in the INT8 scale buffer
    public uint coopVecWeightByteStride; // bytes per network in the CoopVec weight buffer
    public uint coopVecBiasHalfStride; // halves per network in the CoopVec bias buffer
    public uint coopVecOptimalLayout;  // 1: CoopVec weights are in InferencingOptimal layout
    public uint flags;                 // CYNNL_INLINE_FLAG_*
    public uint activeInferBackend;    // cynnl::ExecutionBackend of the batch path (information)
    public float leakyAlpha;
    public float softplusBeta;
    public float safeExpMaxLog;
    public uint reserved0;
    public uint reserved1;
    public uint reserved2;
    public uint reserved3;
    public uint reserved4;
    public uint reserved5;
    public uint reserved6;
    public uint reserved7;
    public uint reserved8;
    public uint reserved9;
    public uint reserved10;
};

public CynnlActivationParams cynnlInlineActivationParams(CynnlInlineEvalDesc desc) {
    CynnlActivationParams ap;
    ap.leakyAlpha = desc.leakyAlpha;
    ap.softplusBeta = desc.softplusBeta;
    ap.safeExpMaxLog = desc.safeExpMaxLog;
    return ap;
}

// Per-network element / byte offsets (networkId < desc.networkCount).
public uint cynnlInlineEncParamOffset(CynnlInlineEvalDesc desc, uint networkId) {
    return networkId * desc.encParamStride;
}
public uint cynnlInlineMlpParamOffset(CynnlInlineEvalDesc desc, uint networkId) {
    return networkId * desc.mlpParamStride;
}

// Encodes one sample (inVec[0, inputDim)) into encVec[0, paddedEncodedDim) (zero padded) with the
// FP16 encoding parameters, exactly like the fused batch kernels.
public void cynnlInlineEncodeFp16<TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TSlices gSlices,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    float inVec[CYNNL_MAX_HIDDEN],
    out float encVec[CYNNL_MAX_HIDDEN])
{
    cynnlEncodeCompositeFp16(desc.sliceCount, desc.paddedEncodedDim, gSlices, gGridLevels,
                             gEncParamsFp16, cynnlInlineEncParamOffset(desc, networkId), inVec, encVec);
}

// Encoding + FP16 MLP for one sample (any Vulkan 1.3 GPU). outVec[0, outputDim) is the network
// output; the same arithmetic as VkNetwork::recordInfer on the GpuFp16 backend.
public void cynnlEvalInlineFp16<TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes, TLayers : ICynnlArray<CynnlLayerDesc>, TMlpFp16 : ICynnlBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TSlices gSlices,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    TLayers gLayers,
    TMlpFp16 gMlpFp16,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    cynnlInlineEncodeFp16(desc, networkId, gSlices, gGridLevels, gEncParamsFp16, inVec, outVec);
    cynnlMlpEvalFp16Auto(desc.hiddenWidth, desc.numLayers, cynnlInlineMlpParamOffset(desc, networkId),
                         gLayers, gMlpFp16, cynnlInlineActivationParams(desc), outVec);
}

// Encoding + INT8 DP4a MLP for one sample (VK_KHR_shader_integer_dot_product; compile with the
// sm_6_4 capability). Same arithmetic as VkNetwork::recordInfer on the GpuDp4a backend. The INT8
// buffers follow training only when (desc.flags & CYNNL_INLINE_FLAG_DP4A_LIVE) != 0.
public void cynnlEvalInlineDp4a<TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes, TLayers : ICynnlArray<CynnlLayerDesc>, TInt8Weights : ICynnlBytes, TInt8Scales : ICynnlArray<float>, TMlpFloatParams : ICynnlArray<float>>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TSlices gSlices,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    TLayers gLayers,
    TInt8Weights gInt8Weights,
    TInt8Scales gInt8Scales,
    TMlpFloatParams gMlpFloatParams,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    cynnlInlineEncodeFp16(desc, networkId, gSlices, gGridLevels, gEncParamsFp16, inVec, outVec);
    cynnlMlpEvalDp4aAuto(desc.hiddenWidth,
                         desc.numLayers,
                         networkId * desc.int8WeightByteStride,
                         networkId * desc.int8ScaleStride,
                         cynnlInlineMlpParamOffset(desc, networkId),
                         gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams,
                         cynnlInlineActivationParams(desc), outVec);
}

// =============================================================================================
// One interface for both paths (v0.4)
// =============================================================================================
// cynnlEvalInline(desc, networkId, net, inVec, outVec) has the same signature here and in
// cynnl_inline_eval_coopvec, so one host shader builds both variants without changing its code:
//
//   import cynnl;
//   #if defined(CYVEYL_COOPVEC)               // or any define of the host's CoopVec variant
//   import cynnl_inline_eval_coopvec;         // its cynnlEvalInline overloads take precedence
//   #endif
//   ...
//   CynnlInlineAddresses net = ...;           // or CynnlInlineBuffers (bound buffers)
//   float outVec[CYNNL_MAX_HIDDEN];
//   cynnlEvalInline(desc, networkId, net, inVec, outVec);
//
// This module evaluates the FP16 path (any Vulkan 1.3 GPU). cynnl_inline_eval_coopvec evaluates the
// CoopVec path when CYNNL_INLINE_FLAG_COOPVEC_READY is set in desc.flags, and the FP16 path
// otherwise, so the network buffers of both paths are given in both variants (a variant that does
// not read a buffer leaves it out of its SPIR-V). Both read the same network: a model trained or
// loaded on one path is evaluated on the other, within the CoopVec parity tolerance.

// Network buffers bound by the host (cynnl::vk::inlineInferBindings, InlineBinding order).
public struct CynnlInlineBuffers {
    public StructuredBuffer<CynnlEncodingSliceDesc> encodingSlices; // CYNNL_INLINE_BINDING_ENC_SLICES
    public StructuredBuffer<CynnlGridLevelDesc> gridLevels;         // CYNNL_INLINE_BINDING_GRID_LEVELS
    public ByteAddressBuffer encodingParamsFp16;                    // CYNNL_INLINE_BINDING_ENC_PARAMS_FP16
    public StructuredBuffer<CynnlLayerDesc> mlpLayers;              // CYNNL_INLINE_BINDING_MLP_LAYERS
    public ByteAddressBuffer mlpFp16;                               // CYNNL_INLINE_BINDING_MLP_FP16
    public StructuredBuffer<CynnlCoopLayerMeta> coopLayers;         // CYNNL_INLINE_BINDING_COOP_LAYERS
    public ByteAddressBuffer coopWeights;                           // CYNNL_INLINE_BINDING_COOP_WEIGHTS
    public ByteAddressBuffer coopBiases;                            // CYNNL_INLINE_BINDING_COOP_BIASES
};

// Device addresses of the network buffers (cynnl::vk::inlineInferAddresses, the C++ struct
// cynnl::vk::InlineInferAddresses; 88 bytes, 8-byte aligned, the same in scalar and std430 layout).
// The network is created with VkNetworkCreateInfo::deviceAddressBuffers.
public struct CynnlInlineAddresses {
    public uint64_t encodingSlices;
    public uint64_t gridLevels;
    public uint64_t encodingParamsFp16;
    public uint64_t mlpLayers;
    public uint64_t mlpFp16;
    public uint64_t int8Weights;
    public uint64_t int8Scales;
    public uint64_t mlpFp32;
    public uint64_t coopLayers;
    public uint64_t coopWeights;
    public uint64_t coopBiases;
};

public interface ICynnlInlineNetwork {
    // Encoding + FP16 MLP of one sample (cynnlEvalInlineFp16 on this network's buffers).
    public void cynnlEvalFp16(CynnlInlineEvalDesc desc, uint networkId, float inVec[CYNNL_MAX_HIDDEN],
                              out float outVec[CYNNL_MAX_HIDDEN]);
}

public extension CynnlInlineBuffers : ICynnlInlineNetwork {
    public void cynnlEvalFp16(CynnlInlineEvalDesc desc, uint networkId, float inVec[CYNNL_MAX_HIDDEN],
                              out float outVec[CYNNL_MAX_HIDDEN]) {
        cynnlEvalInlineFp16(desc, networkId, encodingSlices, gridLevels, encodingParamsFp16, mlpLayers, mlpFp16,
                            inVec, outVec);
    }
}

public extension CynnlInlineAddresses : ICynnlInlineNetwork {
    public void cynnlEvalFp16(CynnlInlineEvalDesc desc, uint networkId, float inVec[CYNNL_MAX_HIDDEN],
                              out float outVec[CYNNL_MAX_HIDDEN]) {
        cynnlEvalInlineFp16(desc, networkId, CynnlArrayAt<CynnlEncodingSliceDesc>(encodingSlices),
                            CynnlArrayAt<CynnlGridLevelDesc>(gridLevels), CynnlBytesAt(encodingParamsFp16),
                            CynnlArrayAt<CynnlLayerDesc>(mlpLayers), CynnlBytesAt(mlpFp16), inVec, outVec);
    }
}

// Encoding + MLP of one sample on the FP16 path. outVec[0, outputDim) is the network output.
public void cynnlEvalInline<TNet : ICynnlInlineNetwork>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TNet net,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    net.cynnlEvalFp16(desc, networkId, inVec, outVec);
}
