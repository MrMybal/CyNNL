// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// GPU quantization-aware training, step 1: fake-quantize the MLP weights of one network row by row
// (per-output-channel symmetric INT8, cynnl/core/qat.hpp) into a shadow parameter buffer that the
// FP16 training kernels read instead of the master weights. Biases are copied unchanged.

module qat_fake_quant;

import cynnl;

struct FakeQuantPC {
    uint numLayers;
    uint netParamOffset;
    uint totalRows;
    uint useBias;
};

[[vk::push_constant]]
ConstantBuffer<FakeQuantPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlLayerDesc> gLayers;
[[vk::binding(1, 0)]] StructuredBuffer<float>          gMaster;
[[vk::binding(2, 0)]] RWStructuredBuffer<float>        gQat;

// One thread per output row (all layers concatenated).
[shader("compute")]
[numthreads(64, 1, 1)]
public void mainFakeQuantWeights(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    uint row = cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u);
    if (row >= pc.totalRows) {
        return;
    }
    uint l = 0u;
    CynnlLayerDesc lay = gLayers[0u];
    while (row >= lay.outDim && l + 1u < pc.numLayers) {
        row -= lay.outDim;
        ++l;
        lay = gLayers[l];
    }
    uint base = pc.netParamOffset + lay.weightOffset + row * lay.inDim;
    float m = 0.0;
    for (uint i = 0u; i < lay.inDim; ++i) {
        m = cynnlMaxAbsAccumulate(m, gMaster[base + i]);
    }
    float scale = cynnlInt8SymmetricScale(m);
    float invScale = 1.0 / scale;
    for (uint i = 0u; i < lay.inDim; ++i) {
        gQat[base + i] = cynnlFakeQuant(gMaster[base + i], scale, invScale);
    }
    if (pc.useBias != 0u) {
        uint b = pc.netParamOffset + lay.biasOffset + row;
        gQat[b] = gMaster[b];
    }
}
