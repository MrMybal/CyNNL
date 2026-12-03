// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Deterministic reductions (VkNetworkCreateInfo::deterministicReductions). In that mode the
// training kernels write one partial per workgroup (loss) and per split-K slice (MLP dW/dB)
// instead of adding them with float atomics; these kernels then sum the partials in a fixed
// order, so two runs with the same inputs produce bit-identical losses and MLP gradients.
//
// Partials layout (floats): [0, lossSlots) loss partials, then splitK slices of partialStride
// floats, slice k holding the MLP gradient contribution of split k for parameters [0, paramCount).

module optim_ordered_reduce;

import cynnl;

struct OrderedReducePC {
    uint paramCount;
    uint netParamOffset;
    uint splitK;
    uint lossSlots;
    uint partialStride;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<OrderedReducePC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float>   gPartials;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gGrads;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint>  gTrainState;

// One thread per parameter: grads[netParamOffset + i] = sum over k (in order) of slice k.
[shader("compute")]
[numthreads(64, 1, 1)]
public void mainReduceGrads(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint i = cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u);
    if (i >= pc.paramCount) {
        return;
    }
    float sum = 0.0;
    for (uint k = 0u; k < pc.splitK; ++k) {
        sum += gPartials[pc.lossSlots + k * pc.partialStride + i];
    }
    gGrads[pc.netParamOffset + i] = sum;
}

// Single thread: loss = sum of the per-workgroup partials in workgroup order.
[shader("compute")]
[numthreads(1, 1, 1)]
public void mainReduceLoss(uint3 gid : SV_GroupID) {
    float sum = 0.0;
    for (uint g = 0u; g < pc.lossSlots; ++g) {
        sum += gPartials[g];
    }
    gTrainState[CYNNL_TRAIN_STATE_LOSS] = asuint(sum);
}
