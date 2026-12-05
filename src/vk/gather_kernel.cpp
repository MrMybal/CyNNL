// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/gather_kernel.hpp"


#include <algorithm>
#include <array>
#include <string>

namespace cynnl::vk {

namespace {

struct GatherPC {
    uint32_t useIndirectPoolCount;
    uint32_t directPoolCount;
    uint32_t maxPool;
    uint32_t poolCountOffsetU32;
    uint32_t batchSize;
    uint32_t seedLo;
    uint32_t seedHi;
    uint32_t sequentialIfFits;
    uint32_t inputDim;
    uint32_t targetDim;
    uint32_t outCountOffsetU32;
    uint32_t pad0;
};
static_assert(sizeof(GatherPC) == 48);

// Rebinds a uint32 slice at an offset aligned to minStorageBufferOffsetAlignment; returns the word
// index of the value inside the bound range.
Status alignCountSlice(const VkContext& ctx, BufferSlice& s, uint32_t& offsetU32, const char* name) {
    if (s.size < sizeof(uint32_t)) {
        return Status::error(StatusCode::InvalidArgument, std::string("GatherKernel: ") + name + " is smaller than 4 bytes");
    }
    if ((s.offset % sizeof(uint32_t)) != 0u) {
        return Status::error(StatusCode::InvalidArgument, std::string("GatherKernel: ") + name + " offset must be 4-byte aligned");
    }
    const VkDeviceSize align = std::max<VkDeviceSize>(ctx.limits().minStorageBufferOffsetAlignment, 4u);
    const VkDeviceSize aligned = (s.offset / align) * align;
    const VkDeviceSize delta = s.offset - aligned;
    offsetU32 = static_cast<uint32_t>(delta / sizeof(uint32_t));
    s.offset = aligned;
    s.size += delta;
    return Status::success();
}

Status checkDataSlice(const VkContext& ctx, const BufferSlice& s, uint64_t floats, const char* name) {
    if (floats == 0u) return Status::success();
    if (!s.valid()) {
        return Status::error(StatusCode::InvalidArgument, std::string("GatherKernel: ") + name + " is empty");
    }
    const VkDeviceSize align = std::max<VkDeviceSize>(ctx.limits().minStorageBufferOffsetAlignment, 4u);
    if ((s.offset % align) != 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string("GatherKernel: ") + name + " offset is not a multiple of minStorageBufferOffsetAlignment");
    }
    if (s.size < floats * sizeof(float)) {
        return Status::error(StatusCode::InvalidArgument, std::string("GatherKernel: ") + name + " is too small");
    }
    return Status::success();
}

} // namespace

GatherKernel::~GatherKernel() = default;
GatherKernel::GatherKernel(GatherKernel&&) noexcept = default;
GatherKernel& GatherKernel::operator=(GatherKernel&&) noexcept = default;

Result<GatherKernel> GatherKernel::create(const VkContext& ctx, uint32_t maxFramesInFlight,
                                          VkPipelineCache pipelineCache) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "GatherKernel::create: invalid VkContext");
    }
    GatherKernel g;
    g.ctx_ = ctx;

    auto spirv = ctx.programSpirv("gather_samples");
    if (!spirv.ok()) return spirv.status();
    ComputeKernelDesc kd{};
    kd.spirv = spirv.value();
    kd.entryPoint = "mainGatherSamples";
    kd.storageBufferCount = 6;
    kd.pushConstantBytes = sizeof(GatherPC);
    kd.pipelineCache = pipelineCache;
    auto kRes = ComputeKernel::create(ctx, kd);
    if (!kRes.ok()) return kRes.status();
    g.kernel_ = std::move(kRes.value());

    DescriptorArenaDesc ad{};
    if (maxFramesInFlight > 0u) ad.frameSlots = maxFramesInFlight;
    ad.maxBuffersPerSet = 6;
    auto aRes = DescriptorArena::create(ctx, ad);
    if (!aRes.ok()) return aRes.status();
    g.arena_ = std::move(aRes.value());

    auto dRes = GpuBuffer::create(ctx, 256,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dRes.ok()) return dRes.status();
    g.dummy_ = std::move(dRes.value());
    return g;
}

void GatherKernel::beginFrame(uint32_t frameSlot) noexcept {
    arena_.beginFrame(frameSlot % std::max(1u, arena_.frameSlotCount()));
}

Status GatherKernel::record(VkCommandBuffer cmd, const GatherRecordInfo& info) {
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "GatherKernel::record: kernel not created");
    }
    if (info.inputDim == 0u) {
        return Status::error(StatusCode::InvalidArgument, "GatherKernel::record: inputDim is 0");
    }
    const bool indirect = info.poolCountSlice.valid();
    if (indirect && info.maxPool == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "GatherKernel::record: maxPool is required with a GPU pool count");
    }
    const uint64_t maxRows = indirect ? info.maxPool : info.poolCount;
    if (auto st = checkDataSlice(ctx_, info.poolInputs, maxRows * info.inputDim, "poolInputs"); !st.ok()) return st;
    if (auto st = checkDataSlice(ctx_, info.poolTargets, maxRows * info.targetDim, "poolTargets"); !st.ok()) return st;
    const uint64_t outRows = (maxRows == 0u) ? 0u : info.batchSize;
    if (auto st = checkDataSlice(ctx_, info.outInputs, outRows * info.inputDim, "outInputs"); !st.ok()) return st;
    if (auto st = checkDataSlice(ctx_, info.outTargets, outRows * info.targetDim, "outTargets"); !st.ok()) return st;

    GatherPC pc{};
    BufferSlice poolCount = dummy_.slice();
    if (indirect) {
        poolCount = info.poolCountSlice;
        if (auto st = alignCountSlice(ctx_, poolCount, pc.poolCountOffsetU32, "poolCountSlice"); !st.ok()) return st;
    }
    BufferSlice outCount = dummy_.slice();
    if (info.outCount.buffer != VK_NULL_HANDLE) {
        outCount = info.outCount;
        if (auto st = alignCountSlice(ctx_, outCount, pc.outCountOffsetU32, "outCount"); !st.ok()) return st;
    }
    auto orDummy = [&](const BufferSlice& s) { return s.valid() ? s : dummy_.slice(); };

    pc.useIndirectPoolCount = indirect ? 1u : 0u;
    pc.directPoolCount = info.poolCount;
    pc.maxPool = info.maxPool;
    pc.batchSize = info.batchSize;
    pc.seedLo = static_cast<uint32_t>(info.seed);
    pc.seedHi = static_cast<uint32_t>(info.seed >> 32u);
    pc.sequentialIfFits = info.sequentialIfFits ? 1u : 0u;
    pc.inputDim = info.inputDim;
    pc.targetDim = info.targetDim;

    const std::array<BufferSlice, 6> bufs = {
        orDummy(info.poolInputs), orDummy(info.poolTargets), poolCount,
        orDummy(info.outInputs), orDummy(info.outTargets), outCount
    };

    ctx_.barrierAllComputeTransfer(cmd); // same entry contract as VkNetwork::record*
    if (auto st = kernel_.bind(cmd, bufs, &pc, sizeof(pc), &arena_, BindingHint::Transient); !st.ok()) {
        return st;
    }
    // At least one group: thread 0 always writes the batch size (0 included).
    kernel_.dispatchLinear(cmd, std::max<uint64_t>(1u, (static_cast<uint64_t>(info.batchSize) + 63u) / 64u));
    return Status::success();
}

Status GatherKernel::record(VkCommandBuffer cmd, BufferSlice poolInputs, BufferSlice poolTargets,
                            BufferSlice poolCountSlice, uint32_t poolCount, uint32_t maxPool,
                            uint32_t batchSize, uint64_t seed, bool sequentialIfFits, uint32_t inputDim,
                            uint32_t targetDim, BufferSlice outInputs, BufferSlice outTargets,
                            BufferSlice outCount) {
    GatherRecordInfo info{};
    info.poolInputs = poolInputs;
    info.poolTargets = poolTargets;
    info.poolCountSlice = poolCountSlice;
    info.poolCount = poolCount;
    info.maxPool = maxPool;
    info.batchSize = batchSize;
    info.seed = seed;
    info.sequentialIfFits = sequentialIfFits;
    info.inputDim = inputDim;
    info.targetDim = targetDim;
    info.outInputs = outInputs;
    info.outTargets = outTargets;
    info.outCount = outCount;
    return record(cmd, info);
}

} // namespace cynnl::vk
