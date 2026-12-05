// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.4: one host shader, the two variants of Cyveyl's path tracers. The source never changes: the
// CoopVec variant is built with CYVEYL_COOPVEC (and spvCooperativeVectorNV), exactly like
// Cyveyl's <name>.coopvec.spv, with Cyveyl's flags (-profile spirv_1_6 -fvk-use-scalar-layout
// -fvk-use-entrypoint-name). CYNNL_TEST_ADDRESSES picks how the network is reached: device
// addresses in push constants (CynnlInlineAddresses) or bound buffers (CynnlInlineBuffers).
// Bindings: 0 = descriptor, 1..8 = CynnlInlineBuffers fields, 9 = inputs, 10 = outputs.

import cynnl;
#if defined(CYVEYL_COOPVEC)
import cynnl_inline_eval_coopvec;
#endif

struct InlineCommonPC {
    uint sampleCount;
    uint networkId;
    CynnlInlineAddresses net;
};

[[vk::push_constant]] ConstantBuffer<InlineCommonPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gMlpFp16;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(7, 0)]] ByteAddressBuffer                        gCoopWeights;
[[vk::binding(8, 0)]] ByteAddressBuffer                        gCoopBiases;
[[vk::binding(9, 0)]] StructuredBuffer<float>                  gIn;
[[vk::binding(10, 0)]] RWStructuredBuffer<float>               gOut;

[shader("compute")]
[numthreads(64, 1, 1)]
void mainInlineCommon(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) {
        return;
    }
    CynnlInlineEvalDesc desc = gDesc[0];

    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < desc.inputDim; ++i) {
        inVec[i] = gIn[s * desc.inputDim + i];
    }
#if defined(CYNNL_TEST_ADDRESSES)
    CynnlInlineAddresses net = pc.net;
#else
    CynnlInlineBuffers net;
    net.encodingSlices = gSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;
#endif
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc, pc.networkId, net, inVec, outVec);
    for (uint o = 0u; o < desc.outputDim; ++o) {
        gOut[s * desc.outputDim + o] = outVec[o];
    }
}
