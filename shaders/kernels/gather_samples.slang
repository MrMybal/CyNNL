// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// GPU reservoir gather (v0.3, roadmap I13), recorded by cynnl::vk::GatherKernel. Builds a training
// batch from a pool with EXACTLY the CPU rule of CpuNetwork::trainStepGather:
//   count = useIndirectPoolCount ? min(gPoolCount[poolCountOffsetU32], maxPool) : directPoolCount
//   count == 0 or batchSize == 0      -> batch of 0 samples
//   sequentialIfFits && count <= batch -> rows 0..count-1 of the pool, in order (batch = count)
//   otherwise                          -> row i = pool[gatherIndex(seed, i, count)], batch = batchSize
// One thread per batch row; thread 0 writes the batch size to gOutCount[outCountOffsetU32] (the
// indirect count of VkNetwork::recordTrainStepIndirect).

module gather_samples;

import cynnl;

struct GatherPC {
    uint useIndirectPoolCount;
    uint directPoolCount;
    uint maxPool;
    uint poolCountOffsetU32;
    uint batchSize;
    uint seedLo;
    uint seedHi;
    uint sequentialIfFits;
    uint inputDim;
    uint targetDim;
    uint outCountOffsetU32;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<GatherPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float>   gPoolInputs;
[[vk::binding(1, 0)]] StructuredBuffer<float>   gPoolTargets;
[[vk::binding(2, 0)]] StructuredBuffer<uint>    gPoolCount;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gOutInputs;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gOutTargets;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint>  gOutCount;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainGatherSamples(uint3 cynnlGid : SV_GroupID, uint3 cynnlGtid : SV_GroupThreadID) {
    const uint i = cynnlLinearThreadIndex(cynnlGid, cynnlGtid, 64u);

    uint count = (pc.useIndirectPoolCount != 0u)
        ? min(gPoolCount[pc.poolCountOffsetU32], pc.maxPool)
        : pc.directPoolCount;
    bool sequential = (pc.sequentialIfFits != 0u) && (count <= pc.batchSize);
    uint batch = (count == 0u) ? 0u : (sequential ? count : pc.batchSize);

    if (i == 0u) {
        gOutCount[pc.outCountOffsetU32] = batch;
    }
    if (i >= batch) {
        return;
    }

    uint src = sequential ? i : cynnlGatherIndex(pc.seedLo, pc.seedHi, i, count);
    for (uint d = 0u; d < pc.inputDim; ++d) {
        gOutInputs[i * pc.inputDim + d] = gPoolInputs[src * pc.inputDim + d];
    }
    for (uint d = 0u; d < pc.targetDim; ++d) {
        gOutTargets[i * pc.targetDim + d] = gPoolTargets[src * pc.targetDim + d];
    }
}
