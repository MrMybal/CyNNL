// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// CoopVec flavour of the inline inference contract (see cynnl_inline_eval.slang). Requires
// VK_NV_cooperative_vector (compile with the spvCooperativeVectorNV capability, SPIR-V 1.6):
//   import cynnl;
//   import cynnl_inline_eval_coopvec;

module cynnl_inline_eval_coopvec;

import cynnl_common;
import cynnl_encodings;
import cynnl_coopvec;
import cynnl_inline_eval;

void cynnlInlineCoopVecStore<int OutN>(CoopVec<half, OutN> y, uint outputDim, inout float outVec[CYNNL_MAX_HIDDEN]) {
    for (uint o = 0u; o < outputDim; ++o) {
        outVec[o] = float(y[int(o)]);
    }
}

void cynnlInlineCoopVecEval<int HidN>(
    CynnlInlineEvalDesc desc, float enc[CYNNL_MAX_HIDDEN], uint rowMajorHalfOff, uint optByteOff, uint biasHalfOff,
    bool opt, StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers, ByteAddressBuffer gCoopWeights,
    ByteAddressBuffer gCoopBiases, CynnlActivationParams ap, inout float outVec[CYNNL_MAX_HIDDEN])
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
public void cynnlEvalInlineCoopVec(
    CynnlInlineEvalDesc desc,
    uint networkId,
    StructuredBuffer<CynnlEncodingSliceDesc> gSlices,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    ByteAddressBuffer gEncParamsFp16,
    StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers,
    ByteAddressBuffer gCoopWeights,
    ByteAddressBuffer gCoopBiases,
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
