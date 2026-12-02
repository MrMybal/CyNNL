// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

module indirect_dispatch;

struct IndirectDispatchPC {
    uint maxSamples;
    uint workgroupSize;
    uint countOffsetU32;
    uint groupsY;
};

[[vk::push_constant]]
ConstantBuffer<IndirectDispatchPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint>   gSampleCount;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gDispatchCmd; // VkDispatchIndirectCommand: [x, y, z]

[shader("compute")]
[numthreads(1, 1, 1)]
public void mainBuildIndirectDispatch() {
    uint count = min(gSampleCount[pc.countOffsetU32], pc.maxSamples);
    uint groupsX = (count + pc.workgroupSize - 1u) / pc.workgroupSize;
    gDispatchCmd[0] = groupsX;
    gDispatchCmd[1] = max(pc.groupsY, 1u);
    gDispatchCmd[2] = 1u;
}
