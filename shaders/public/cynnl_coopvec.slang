// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Public inline Slang module for VK_NV_cooperative_vector (register-resident per-thread MLP).
// Usable inside fragment, compute, raygeneration, or closesthit shaders:
//   import cynnl;
//   import cynnl_coopvec;

module cynnl_coopvec;

import cynnl_common;

public struct CynnlCoopLayerMeta {
    public uint inDim;
    public uint outDim;
    public uint paddedIn;
    public uint paddedOut;
    public uint srcWeightOffset;
    public uint srcBiasOffset;
    public uint dstWeightHalfOff;
    public uint dstBiasHalfOff;
    public uint optWeightByteOff;
    public uint useBias;
    public uint activation;
    public uint pad0;
};

public CoopVec<half, N> cynnlCoopVecActivate<int N>(
    CoopVec<half, N> v, uint act, CynnlActivationParams ap)
{
    if (act == CYNNL_ACT_NONE) {
        return v;
    }
    CoopVec<half, N> r;
    [ForceUnroll]
    for (int i = 0; i < N; ++i) {
        r[i] = half(cynnlActivateForward(act, float(v[i]), ap));
    }
    return r;
}

public CoopVec<half, OutN> cynnlCoopVecLinear<int InN, int OutN>(
    CoopVec<half, InN> x,
    ByteAddressBuffer wBytes,
    uint wByteOffset,
    ByteAddressBuffer bBytes,
    uint bByteOffset,
    bool useOptimalLayout)
{
    if (useOptimalLayout) {
        return coopVecMatMulAdd<half, OutN, InN>(
            x,
            CoopVecComponentType.Float16,
            wBytes,
            wByteOffset,
            CoopVecComponentType.Float16,
            bBytes,
            bByteOffset,
            CoopVecComponentType.Float16,
            CoopVecMatrixLayout.InferencingOptimal,
            false,
            0u);
    }
    return coopVecMatMulAdd<half, OutN, InN>(
        x,
        CoopVecComponentType.Float16,
        wBytes,
        wByteOffset,
        CoopVecComponentType.Float16,
        bBytes,
        bByteOffset,
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.RowMajor,
        false,
        uint(InN) * 2u);
}

// One CyNNL layer (weights + bias + activation) from its CynnlCoopLayerMeta. InN / OutN are the
// layer's paddedIn / paddedOut (multiples of 16).
public CoopVec<half, OutN> cynnlCoopVecLayer<int InN, int OutN>(
    CoopVec<half, InN> x,
    CynnlCoopLayerMeta lm,
    uint netRowMajorWeightHalfOff,
    uint netOptWeightByteOff,
    uint netBiasHalfOff,
    bool useOptimalLayout,
    ByteAddressBuffer gWeightBytes,
    ByteAddressBuffer gBiasBytes,
    CynnlActivationParams ap)
{
    uint wOff = useOptimalLayout
        ? (netOptWeightByteOff + lm.optWeightByteOff)
        : ((netRowMajorWeightHalfOff + lm.dstWeightHalfOff) * 2u);
    uint bOff = (netBiasHalfOff + lm.dstBiasHalfOff) * 2u;
    CoopVec<half, OutN> y = cynnlCoopVecLinear<InN, OutN>(x, gWeightBytes, wOff, gBiasBytes, bOff, useOptimalLayout);
    return cynnlCoopVecActivate<OutN>(y, lm.activation, ap);
}

// First layer (paddedIn -> HidN) and the hidden layers (HidN -> HidN) of a network with
// numLayers >= 2. paddedIn in {16, 32, ..., 128}; inputVec[i] for i >= paddedIn is ignored.
public CoopVec<half, HidN> cynnlMlpEvalCoopVecHidden<int HidN>(
    float inputVec[CYNNL_MAX_HIDDEN],
    uint paddedIn,
    uint numLayers,
    uint netRowMajorWeightHalfOff,
    uint netOptWeightByteOff,
    uint netBiasHalfOff,
    bool useOptimalLayout,
    StructuredBuffer<CynnlCoopLayerMeta> gLayers,
    ByteAddressBuffer gWeightBytes,
    ByteAddressBuffer gBiasBytes,
    CynnlActivationParams ap)
{
    CynnlCoopLayerMeta l0 = gLayers[0u];
    CoopVec<half, HidN> h;
    if (paddedIn == 16u) {
        CoopVec<half, 16> x;
        [ForceUnroll] for (int i = 0; i < 16; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<16, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    } else if (paddedIn == 32u) {
        CoopVec<half, 32> x;
        [ForceUnroll] for (int i = 0; i < 32; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<32, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    } else if (paddedIn == 48u) {
        CoopVec<half, 48> x;
        [ForceUnroll] for (int i = 0; i < 48; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<48, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    } else if (paddedIn == 64u) {
        CoopVec<half, 64> x;
        [ForceUnroll] for (int i = 0; i < 64; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<64, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    } else if (paddedIn == 80u) {
        CoopVec<half, 80> x;
        [ForceUnroll] for (int i = 0; i < 80; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<80, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    } else if (paddedIn == 96u) {
        CoopVec<half, 96> x;
        [ForceUnroll] for (int i = 0; i < 96; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<96, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    } else if (paddedIn == 112u) {
        CoopVec<half, 112> x;
        [ForceUnroll] for (int i = 0; i < 112; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<112, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    } else {
        CoopVec<half, 128> x;
        [ForceUnroll] for (int i = 0; i < 128; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLayer<128, HidN>(x, l0, netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    }
    for (uint l = 1u; l + 1u < numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(h, gLayers[l], netRowMajorWeightHalfOff, netOptWeightByteOff, netBiasHalfOff,
                                          useOptimalLayout, gWeightBytes, gBiasBytes, ap);
    }
    return h;
}

// Full inline per-thread MLP evaluation with a fixed hidden width HidN in {16, 32, 64, 128} and a
// padded output width OutN in {16, 32, 48, 64} (= align16(outputDim) of the network).
// numLayers must be >= 2 (CyNNL networks have 1..6 hidden layers); numLayers < 2 returns zeros.
// paddedIn in {16, 32, 48, 64, 80, 96, 112, 128}.
public CoopVec<half, OutN> cynnlMlpEvalCoopVecOut<int HidN, int OutN>(
    float inputVec[CYNNL_MAX_HIDDEN],
    uint paddedIn,
    uint numLayers,
    uint netRowMajorWeightHalfOff,
    uint netOptWeightByteOff,
    uint netBiasHalfOff,
    bool useOptimalLayout,
    StructuredBuffer<CynnlCoopLayerMeta> gLayers,
    ByteAddressBuffer gWeightBytes,
    ByteAddressBuffer gBiasBytes,
    CynnlActivationParams ap)
{
    CoopVec<half, OutN> zero = CoopVec<half, OutN>(half(0.0));
    if (numLayers < 2u) {
        return zero;
    }
    CoopVec<half, HidN> h = cynnlMlpEvalCoopVecHidden<HidN>(inputVec, paddedIn, numLayers, netRowMajorWeightHalfOff,
                                                           netOptWeightByteOff, netBiasHalfOff, useOptimalLayout,
                                                           gLayers, gWeightBytes, gBiasBytes, ap);
    return cynnlCoopVecLayer<HidN, OutN>(h, gLayers[numLayers - 1u], netRowMajorWeightHalfOff, netOptWeightByteOff,
                                         netBiasHalfOff, useOptimalLayout, gWeightBytes, gBiasBytes, ap);
}

// 0.2-compatible entry point: outputDim <= 16.
public CoopVec<half, 16> cynnlMlpEvalCoopVec<int HidN>(
    float inputVec[CYNNL_MAX_HIDDEN],
    uint paddedIn,
    uint numLayers,
    uint netRowMajorWeightHalfOff,
    uint netOptWeightByteOff,
    uint netBiasHalfOff,
    bool useOptimalLayout,
    StructuredBuffer<CynnlCoopLayerMeta> gLayers,
    ByteAddressBuffer gWeightBytes,
    ByteAddressBuffer gBiasBytes,
    CynnlActivationParams ap)
{
    return cynnlMlpEvalCoopVecOut<HidN, 16>(inputVec, paddedIn, numLayers, netRowMajorWeightHalfOff,
                                            netOptWeightByteOff, netBiasHalfOff, useOptimalLayout,
                                            gLayers, gWeightBytes, gBiasBytes, ap);
}
