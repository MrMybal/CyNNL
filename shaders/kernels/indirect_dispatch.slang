// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Builds every VkDispatchIndirectCommand a record* call needs in ONE dispatch (v0.3):
//   cmd[0] = 64-wide groups, cmd[1] = 32-wide, cmd[2] = 16-wide, cmd[3] = 64-wide x `levels` (Z).
// Group counts above maxGroupsX are folded into (x, y) exactly like cynnl::vk::dispatchLinear();
// kernels recover the linear group with cynnlLinearGroupIndex() and bound-check against count.

module indirect_dispatch;

struct IndirectDispatchPC {
    uint maxSamples;
    uint countOffsetU32; // uint32 index of the sample count inside gSampleCount
    uint maxGroupsX;     // device maxComputeWorkGroupCount[0]
    uint levels;         // Z of cmd[3] (grid levels for encoding backward)
};

[[vk::push_constant]]
ConstantBuffer<IndirectDispatchPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint>   gSampleCount;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gDispatchCmd; // 4 x VkDispatchIndirectCommand (16 B stride)

void writeCmd(uint slot, uint count, uint groupSize, uint z) {
    uint groups = (count + groupSize - 1u) / groupSize;
    uint maxX = max(pc.maxGroupsX, 1u);
    uint x = min(groups, maxX);
    uint y = (x == 0u) ? 1u : (groups + x - 1u) / x;
    gDispatchCmd[slot * 4u + 0u] = x;
    gDispatchCmd[slot * 4u + 1u] = max(y, 1u);
    gDispatchCmd[slot * 4u + 2u] = max(z, 1u);
    gDispatchCmd[slot * 4u + 3u] = 0u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void mainBuildIndirectDispatch() {
    uint count = min(gSampleCount[pc.countOffsetU32], pc.maxSamples);
    writeCmd(0u, count, 64u, 1u);
    writeCmd(1u, count, 32u, 1u);
    writeCmd(2u, count, 16u, 1u);
    writeCmd(3u, count, 64u, pc.levels);
}
