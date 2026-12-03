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

// Encoding + CoopVec MLP for one sample, the same arithmetic as VkNetwork::recordInfer on the
// GpuCoopVec backend. outVec[0, outputDim) is the network output (outputDim <= 16).
// Limits (cynnl::vk::queryInlineCompatibility): outputDim <= 16, paddedEncodedDim <= 128,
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

    CoopVec<half, 16> y;
    if (desc.hiddenWidth == 16u) {
        y = cynnlMlpEvalCoopVec<16>(enc, desc.paddedEncodedDim, desc.numLayers, rowMajorHalfOff, optByteOff,
                                    biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap);
    } else if (desc.hiddenWidth == 32u) {
        y = cynnlMlpEvalCoopVec<32>(enc, desc.paddedEncodedDim, desc.numLayers, rowMajorHalfOff, optByteOff,
                                    biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap);
    } else if (desc.hiddenWidth == 64u) {
        y = cynnlMlpEvalCoopVec<64>(enc, desc.paddedEncodedDim, desc.numLayers, rowMajorHalfOff, optByteOff,
                                    biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap);
    } else {
        y = cynnlMlpEvalCoopVec<128>(enc, desc.paddedEncodedDim, desc.numLayers, rowMajorHalfOff, optByteOff,
                                     biasHalfOff, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap);
    }

    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        outVec[i] = 0.0;
    }
    for (uint o = 0u; o < 16u; ++o) {
        outVec[o] = float(y[int(o)]);
    }
}
