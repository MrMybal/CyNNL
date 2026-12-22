// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// CoopVec flavour of the inline inference contract (see cynnl_inline_eval.slang). Requires
// VK_NV_cooperative_vector (compile with the spvCooperativeVectorNV capability, SPIR-V 1.6):
//   import cynnl;
//   import cynnl_inline_eval_coopvec;
// Its cynnlEvalInline overloads have the signature of cynnl_inline_eval's and take precedence over
// it (non-generic), so the same host code builds the FP16 and the CoopVec variant.
//
// Range: the last layer is in half precision here. An output beyond 65 504, before or after its
// activation, comes out infinite; the FP16 and DP4a evaluators of cynnl_inline_eval return it.

module cynnl_inline_eval_coopvec;

import cynnl_common;
import cynnl_encodings;
import cynnl_mlp_inline;
__exported import cynnl_coopvec; // CynnlCoopLayerMeta, ICynnlCoopVecBytes, the CoopVec MLP evaluators
__exported import cynnl_inline_eval;

void cynnlInlineCoopVecStore<int OutN>(CoopVec<half, OutN> y, uint outputDim, inout float outVec[CYNNL_MAX_HIDDEN]) {
    for (uint o = 0u; o < outputDim; ++o) {
        outVec[o] = float(y[int(o)]);
    }
}

void cynnlInlineCoopVecEval<int HidN, TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc, float enc[CYNNL_MAX_HIDDEN], uint rowMajorHalfOff, uint optByteOff, uint biasHalfOff,
    bool opt, TCoopLayers gCoopLayers, TCoopBytes gCoopWeights,
    TCoopBytes gCoopBiases, CynnlActivationParams ap, inout float outVec[CYNNL_MAX_HIDDEN])
{
    CoopVec<half, HidN> h = cynnlMlpEvalCoopVecHidden<HidN>(enc, desc.paddedEncodedDim, desc.numLayers, rowMajorHalfOff,
                                                           optByteOff, biasHalfOff, opt, gCoopLayers, gCoopWeights,
                                                           gCoopBiases, ap);
    CynnlCoopLayerMeta lo = gCoopLayers[desc.numLayers - 1u];
    uint paddedOut = (desc.outputDim + 15u) & ~15u;
    if (paddedOut <= 16u) {
        cynnlInlineCoopVecStore<16>(cynnlCoopVecLayer<HidN, 16>(h, lo, rowMajorHalfOff, optByteOff, biasHalfOff, opt,
                                                               gCoopWeights, gCoopBiases, ap), desc.outputDim, outVec);
    } else if (paddedOut == 32u) {
        cynnlInlineCoopVecStore<32>(cynnlCoopVecLayer<HidN, 32>(h, lo, rowMajorHalfOff, optByteOff, biasHalfOff, opt,
                                                               gCoopWeights, gCoopBiases, ap), desc.outputDim, outVec);
    } else if (paddedOut == 48u) {
        cynnlInlineCoopVecStore<48>(cynnlCoopVecLayer<HidN, 48>(h, lo, rowMajorHalfOff, optByteOff, biasHalfOff, opt,
                                                               gCoopWeights, gCoopBiases, ap), desc.outputDim, outVec);
    } else {
        cynnlInlineCoopVecStore<64>(cynnlCoopVecLayer<HidN, 64>(h, lo, rowMajorHalfOff, optByteOff, biasHalfOff, opt,
                                                               gCoopWeights, gCoopBiases, ap), desc.outputDim, outVec);
    }
}

// Encoding + CoopVec MLP for one sample, the same arithmetic as VkNetwork::recordInfer on the
// GpuCoopVec backend. outVec[0, outputDim) is the network output (outputDim <= 64).
// Limits (cynnl::vk::queryInlineCompatibility): outputDim <= 64, paddedEncodedDim <= 128,
// hiddenWidth in {16, 32, 64, 128}, 1..6 hidden layers. The CoopVec buffers follow training only
// when (desc.flags & CYNNL_INLINE_FLAG_COOPVEC_LIVE) != 0.
public void cynnlEvalInlineCoopVec<TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes, TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TSlices gSlices,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    TCoopLayers gCoopLayers,
    TCoopBytes gCoopWeights,
    TCoopBytes gCoopBiases,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    float enc[CYNNL_MAX_HIDDEN];
    cynnlInlineEncodeFp16(desc, networkId, gSlices, gGridLevels, gEncParamsFp16, inVec, enc);

    bool opt = (desc.coopVecOptimalLayout != 0u);
    uint wStride = networkId * desc.coopVecWeightByteStride;
    uint rowMajorHalfOff = opt ? 0u : (wStride / 2u);
    uint optByteOff = opt ? wStride : 0u;
    uint biasHalfOff = networkId * desc.coopVecBiasHalfStride;
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);

    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        outVec[i] = 0.0;
    }
    if (desc.numLayers < 2u) {
        return;
    }
    if (desc.hiddenWidth == 16u) {
        cynnlInlineCoopVecEval<16>(desc, enc, rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap, outVec);
    } else if (desc.hiddenWidth == 32u) {
        cynnlInlineCoopVecEval<32>(desc, enc, rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap, outVec);
    } else if (desc.hiddenWidth == 64u) {
        cynnlInlineCoopVecEval<64>(desc, enc, rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap, outVec);
    } else {
        cynnlInlineCoopVecEval<128>(desc, enc, rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap, outVec);
    }
}

// =============================================================================================
// One interface for both paths (v0.4): see cynnl_inline_eval.slang
// =============================================================================================
public bool cynnlInlineCoopVecReady(CynnlInlineEvalDesc desc) {
    return (desc.flags & CYNNL_INLINE_FLAG_COOPVEC_READY) != 0u;
}

// CoopVec path when the network's CoopVec buffers are ready (CYNNL_INLINE_FLAG_COOPVEC_READY),
// FP16 path otherwise.
public void cynnlEvalInline(
    CynnlInlineEvalDesc desc,
    uint networkId,
    CynnlInlineBuffers net,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    if (cynnlInlineCoopVecReady(desc)) {
        cynnlEvalInlineCoopVec(desc, networkId, net.encodingSlices, net.gridLevels, net.encodingParamsFp16,
                               net.coopLayers, net.coopWeights, net.coopBiases, inVec, outVec);
    } else {
        cynnlEvalInlineFp16(desc, networkId, net.encodingSlices, net.gridLevels, net.encodingParamsFp16,
                            net.mlpLayers, net.mlpFp16, inVec, outVec);
    }
}

public void cynnlEvalInline(
    CynnlInlineEvalDesc desc,
    uint networkId,
    CynnlInlineAddresses net,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    if (cynnlInlineCoopVecReady(desc)) {
        cynnlEvalInlineCoopVec(desc, networkId, CynnlArrayAt<CynnlEncodingSliceDesc>(net.encodingSlices),
                               CynnlArrayAt<CynnlGridLevelDesc>(net.gridLevels), CynnlBytesAt(net.encodingParamsFp16),
                               CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers), CynnlBytesAt(net.coopWeights),
                               CynnlBytesAt(net.coopBiases), inVec, outVec);
    } else {
        cynnlEvalInlineFp16(desc, networkId, CynnlArrayAt<CynnlEncodingSliceDesc>(net.encodingSlices),
                            CynnlArrayAt<CynnlGridLevelDesc>(net.gridLevels), CynnlBytesAt(net.encodingParamsFp16),
                            CynnlArrayAt<CynnlLayerDesc>(net.mlpLayers), CynnlBytesAt(net.mlpFp16), inVec, outVec);
    }
}
