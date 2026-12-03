// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Zero-spill batched VK_NV_cooperative_vector inference kernel (loads directly from
// gEncodedIn into CoopVec<half, InN> registers — zero float[128] local memory spills).

module mlp_infer_coopvec;

import cynnl;
import cynnl_coopvec;

struct CoopVecInferPC {
    uint sampleCount;
    uint useIndirectCount;
    uint maxSamples;
    uint inputDim;
    uint paddedInputDim;
    uint hiddenWidth;
    uint outputDim;
    uint numLayers;
    uint netRowMajorWeightHalfOff;
    uint netOptWeightByteOff;
    uint netBiasHalfOff;
    uint useOptimalLayout;
    uint indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

[[vk::push_constant]]
ConstantBuffer<CoopVecInferPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(1, 0)]] ByteAddressBuffer                    gWeightBytes;
[[vk::binding(2, 0)]] ByteAddressBuffer                    gBiasBytes;
[[vk::binding(3, 0)]] StructuredBuffer<float>              gEncodedIn;
[[vk::binding(4, 0)]] RWStructuredBuffer<float>            gOutputs;
[[vk::binding(5, 0)]] StructuredBuffer<uint>               gIndirectCount;

CoopVec<half, N> loadCoopVecInput<int N>(uint inBase, uint validDim) {
    CoopVec<half, N> x;
    [ForceUnroll]
    for (int i = 0; i < N; ++i) {
        x[i] = (uint(i) < validDim) ? half(gEncodedIn[inBase + uint(i)]) : half(0.0);
    }
    return x;
}

CoopVec<half, HidN> evalCoopVecHidden<int HidN>(uint inBase, CynnlActivationParams ap) {
    bool opt = (pc.useOptimalLayout != 0u);
    CynnlCoopLayerMeta l0 = gCoopLayers[0u];
    uint wOff0 = opt
        ? (pc.netOptWeightByteOff + l0.optWeightByteOff)
        : ((pc.netRowMajorWeightHalfOff + l0.dstWeightHalfOff) * 2u);
    uint bOff0 = (pc.netBiasHalfOff + l0.dstBiasHalfOff) * 2u;

    CoopVec<half, HidN> h;
    if (pc.paddedInputDim == 16u) {
        h = cynnlCoopVecLinear<16, HidN>(loadCoopVecInput<16>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (pc.paddedInputDim == 32u) {
        h = cynnlCoopVecLinear<32, HidN>(loadCoopVecInput<32>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (pc.paddedInputDim == 48u) {
        h = cynnlCoopVecLinear<48, HidN>(loadCoopVecInput<48>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (pc.paddedInputDim == 64u) {
        h = cynnlCoopVecLinear<64, HidN>(loadCoopVecInput<64>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (pc.paddedInputDim == 80u) {
        h = cynnlCoopVecLinear<80, HidN>(loadCoopVecInput<80>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (pc.paddedInputDim == 96u) {
        h = cynnlCoopVecLinear<96, HidN>(loadCoopVecInput<96>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else if (pc.paddedInputDim == 112u) {
        h = cynnlCoopVecLinear<112, HidN>(loadCoopVecInput<112>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    } else {
        h = cynnlCoopVecLinear<128, HidN>(loadCoopVecInput<128>(inBase, pc.inputDim), gWeightBytes, wOff0, gBiasBytes, bOff0, opt);
    }
    h = cynnlCoopVecActivate<HidN>(h, l0.activation, ap);

    for (uint l = 1u; l + 1u < pc.numLayers; ++l) {
        CynnlCoopLayerMeta lm = gCoopLayers[l];
        uint wOff = opt
            ? (pc.netOptWeightByteOff + lm.optWeightByteOff)
            : ((pc.netRowMajorWeightHalfOff + lm.dstWeightHalfOff) * 2u);
        uint bOff = (pc.netBiasHalfOff + lm.dstBiasHalfOff) * 2u;
        h = cynnlCoopVecLinear<HidN, HidN>(h, gWeightBytes, wOff, gBiasBytes, bOff, opt);
        h = cynnlCoopVecActivate<HidN>(h, lm.activation, ap);
    }

    return h;
}

void storeOutputs<int HidN, int OutN>(CoopVec<half, HidN> h, uint s, CynnlActivationParams ap) {
    CoopVec<half, OutN> y = cynnlCoopVecLayer<HidN, OutN>(h, gCoopLayers[pc.numLayers - 1u], pc.netRowMajorWeightHalfOff,
                                                          pc.netOptWeightByteOff, pc.netBiasHalfOff,
                                                          pc.useOptimalLayout != 0u, gWeightBytes, gBiasBytes, ap);
    uint outBase = s * pc.outputDim;
    for (uint o = 0u; o < pc.outputDim; ++o) {
        gOutputs[outBase + o] = float(y[int(o)]);
    }
}

// Output width dispatch: paddedOut in {16, 32, 48, 64} (host guarantees outputDim <= 64).
void evalAndStore<int HidN>(uint inBase, uint s, CynnlActivationParams ap) {
    CoopVec<half, HidN> h = evalCoopVecHidden<HidN>(inBase, ap);
    uint paddedOut = (pc.outputDim + 15u) & ~15u;
    if (paddedOut <= 16u)      storeOutputs<HidN, 16>(h, s, ap);
    else if (paddedOut == 32u) storeOutputs<HidN, 32>(h, s, ap);
    else if (paddedOut == 48u) storeOutputs<HidN, 48>(h, s, ap);
    else                       storeOutputs<HidN, 64>(h, s, ap);
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainInferCoopVec(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint3 tid = uint3(cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u), cynnlGid.z, 0u);
    uint count = (pc.useIndirectCount != 0u)
        ? min(gIndirectCount[pc.indirectCountOffsetU32], pc.maxSamples)
        : pc.sampleCount;
    uint s = tid.x;
    if (s >= count) {
        return;
    }

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    uint inBase = s * pc.inputDim;
    // Host guarantees hiddenWidth in {16, 32, 64, 128}.
    if (pc.hiddenWidth == 16u)      evalAndStore<16>(inBase, s, ap);
    else if (pc.hiddenWidth == 32u) evalAndStore<32>(inBase, s, ap);
    else if (pc.hiddenWidth == 64u) evalAndStore<64>(inBase, s, ap);
    else                            evalAndStore<128>(inBase, s, ap);
}
