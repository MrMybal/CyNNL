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

// Inline per-thread register-resident MLP evaluation for fixed hidden width HidN
// Supports hiddenLayers in [1..6], paddedIn in {16, 32, 48, 64, 80, 96, 112, 128}, outputDim <= 16.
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
    CynnlCoopLayerMeta l0 = gLayers[0u];
    uint wOff0 = useOptimalLayout
        ? (netOptWeightByteOff + l0.optWeightByteOff)
        : ((netRowMajorWeightHalfOff + l0.dstWeightHalfOff) * 2u);
    uint bOff0 = (netBiasHalfOff + l0.dstBiasHalfOff) * 2u;

    CoopVec<half, HidN> h;
    if (paddedIn == 16u) {
        CoopVec<half, 16> x;
        [ForceUnroll] for (int i = 0; i < 16; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<16, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    } else if (paddedIn == 32u) {
        CoopVec<half, 32> x;
        [ForceUnroll] for (int i = 0; i < 32; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<32, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    } else if (paddedIn == 48u) {
        CoopVec<half, 48> x;
        [ForceUnroll] for (int i = 0; i < 48; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<48, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    } else if (paddedIn == 64u) {
        CoopVec<half, 64> x;
        [ForceUnroll] for (int i = 0; i < 64; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<64, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    } else if (paddedIn == 80u) {
        CoopVec<half, 80> x;
        [ForceUnroll] for (int i = 0; i < 80; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<80, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    } else if (paddedIn == 96u) {
        CoopVec<half, 96> x;
        [ForceUnroll] for (int i = 0; i < 96; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<96, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    } else if (paddedIn == 112u) {
        CoopVec<half, 112> x;
        [ForceUnroll] for (int i = 0; i < 112; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<112, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    } else {
        CoopVec<half, 128> x;
        [ForceUnroll] for (int i = 0; i < 128; ++i) x[i] = half(inputVec[i]);
        h = cynnlCoopVecLinear<128, HidN>(x, gWeightBytes, wOff0, gBiasBytes, bOff0, useOptimalLayout);
    }
    h = cynnlCoopVecActivate<HidN>(h, l0.activation, ap);

    // Remaining hidden layers: HidN -> HidN
    for (uint l = 1u; l + 1u < numLayers; ++l) {
        CynnlCoopLayerMeta lm = gLayers[l];
        uint wOff = useOptimalLayout
            ? (netOptWeightByteOff + lm.optWeightByteOff)
            : ((netRowMajorWeightHalfOff + lm.dstWeightHalfOff) * 2u);
        uint bOff = (netBiasHalfOff + lm.dstBiasHalfOff) * 2u;
        h = cynnlCoopVecLinear<HidN, HidN>(h, gWeightBytes, wOff, gBiasBytes, bOff, useOptimalLayout);
        h = cynnlCoopVecActivate<HidN>(h, lm.activation, ap);
    }

    // Output layer: HidN -> 16
    CynnlCoopLayerMeta lo = gLayers[numLayers - 1u];
    uint wOffOut = useOptimalLayout
        ? (netOptWeightByteOff + lo.optWeightByteOff)
        : ((netRowMajorWeightHalfOff + lo.dstWeightHalfOff) * 2u);
    uint bOffOut = (netBiasHalfOff + lo.dstBiasHalfOff) * 2u;
    CoopVec<half, 16> outV = cynnlCoopVecLinear<HidN, 16>(
        h, gWeightBytes, wOffOut, gBiasBytes, bOffOut, useOptimalLayout);
    return cynnlCoopVecActivate<16>(outV, lo.activation, ap);
}
