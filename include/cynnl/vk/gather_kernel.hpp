// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// GPU reservoir gather (v0.3, roadmap I13). Builds a training batch from a sample pool on the GPU with
// exactly the rule of CpuNetwork::trainStepGather (cynnl::gatherIndex, include/cynnl/core/gather.hpp):
//
//   count = poolCountSlice.valid() ? min(*poolCountSlice, maxPool) : poolCount
//   count == 0 or batchSize == 0       -> batch of 0 samples
//   sequentialIfFits && count <= batch -> pool rows 0..count-1 in order (batch = count)
//   otherwise                          -> row i = pool[gatherIndex(seed, i, count)] (with replacement)
//
// The batch size is written to outCount (uint32), ready for VkNetwork::recordTrainStepIndirect:
//
//   gather.record(cmd, info);                                   // info.outCount = countSlice
//   net.recordTrainStepIndirect(cmd, info.outInputs, info.outTargets, countSlice, info.batchSize);
//
// That pair trains on the same samples as cpuNet.trainStepGather(pool..., count, batchSize, seed,
// sequentialIfFits). Synchronisation follows VkNetwork's contract: record() starts with an entry
// barrier (all prior compute/transfer writes, e.g. a pass that filled the pool, are visible) and every
// VkNetwork::record* starts with its own, so gather -> train needs no host barrier; any other consumer
// of the outputs records its own barrier.

#pragma once

#include "cynnl/core/types.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>

namespace cynnl::vk {

struct GatherRecordInfo {
    BufferSlice poolInputs;      // FP32 [>= maxPoolRows][inputDim]
    BufferSlice poolTargets;     // FP32 [>= maxPoolRows][targetDim] (may be empty when targetDim == 0)
    BufferSlice poolCountSlice;  // optional uint32 written on the GPU (4-byte aligned offset)
    uint32_t poolCount = 0;      // used when poolCountSlice is empty
    uint32_t maxPool = 0;        // clamp of the GPU count; required with poolCountSlice
    uint32_t batchSize = 0;
    uint64_t seed = 0;
    bool sequentialIfFits = false;
    uint32_t inputDim = 0;
    uint32_t targetDim = 0;
    BufferSlice outInputs;       // FP32 [batchSize][inputDim]
    BufferSlice outTargets;      // FP32 [batchSize][targetDim]
    BufferSlice outCount;        // optional uint32 receiving the batch size (4-byte aligned offset)
};

class GatherKernel {
public:
    GatherKernel() = default;
    ~GatherKernel();
    GatherKernel(const GatherKernel&) = delete;
    GatherKernel& operator=(const GatherKernel&) = delete;
    GatherKernel(GatherKernel&&) noexcept;
    GatherKernel& operator=(GatherKernel&&) noexcept;

    // maxFramesInFlight / pipelineCache: as in VkNetworkCreateInfo (descriptor sets are only used
    // without VK_KHR_push_descriptor; with N > 0 frames call beginFrame(slot) once per frame).
    static Result<GatherKernel> create(const VkContext& ctx, uint32_t maxFramesInFlight = 0,
                                       VkPipelineCache pipelineCache = VK_NULL_HANDLE);

    Status record(VkCommandBuffer cmd, const GatherRecordInfo& info);

    // Positional form: poolCountSlice valid -> GPU count clamped to maxPool, otherwise poolCount.
    Status record(VkCommandBuffer cmd,
                  BufferSlice poolInputs,
                  BufferSlice poolTargets,
                  BufferSlice poolCountSlice,
                  uint32_t poolCount,
                  uint32_t maxPool,
                  uint32_t batchSize,
                  uint64_t seed,
                  bool sequentialIfFits,
                  uint32_t inputDim,
                  uint32_t targetDim,
                  BufferSlice outInputs,
                  BufferSlice outTargets,
                  BufferSlice outCount);

    void beginFrame(uint32_t frameSlot) noexcept;
    [[nodiscard]] bool valid() const noexcept { return kernel_.valid(); }

private:
    VkContext ctx_{};
    ComputeKernel kernel_;
    DescriptorArena arena_;
    GpuBuffer dummy_; // stands in for an absent count slice
};

} // namespace cynnl::vk
