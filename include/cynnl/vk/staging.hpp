// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// StagingRing (v0.3, roadmap I16): one host-visible, persistently mapped buffer used as a ring of
// upload/readback staging space. allocate() hands out {buffer, offset, mapped pointer}; retire()
// ties every allocation made since the previous retire() to a SubmitTicket, and that space becomes
// reusable once the ticket completed (queried through the SubmitContext). Not thread-safe.

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/submit.hpp"

#include <cstdint>
#include <deque>
#include <memory>

namespace cynnl::vk {

struct StagingAllocation {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;   // byte offset inside `buffer` (and inside the mapped range)
    VkDeviceSize size = 0;
    void* mapped = nullptr;    // host pointer to the first byte of the allocation

    [[nodiscard]] bool valid() const noexcept { return buffer != VK_NULL_HANDLE && size > 0; }
    [[nodiscard]] BufferSlice slice() const noexcept { return {buffer, offset, size}; }
};

struct StagingRingDesc {
    VkDeviceSize capacity = 16ull << 20;  // bytes
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    // HOST_VISIBLE is always required. Preferred flags pick among the host-visible types, e.g.
    // HOST_CACHED for a readback ring or DEVICE_LOCAL for a resizable-BAR upload ring.
    VkMemoryPropertyFlags preferredMemory = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // Issue vkFlush/vkInvalidateMappedMemoryRanges even on host-coherent memory (debug aid; the
    // calls are legal and no-ops there). Non-coherent memory is always flushed/invalidated.
    bool alwaysFlush = false;
};

class StagingRing {
public:
    StagingRing() = default;
    // destroy(): waits for every retired ticket, then unmaps and frees the ring.
    ~StagingRing();
    StagingRing(const StagingRing&) = delete;
    StagingRing& operator=(const StagingRing&) = delete;
    StagingRing(StagingRing&& other) noexcept;
    StagingRing& operator=(StagingRing&& other) noexcept;

    // `submit` tells the ring when retired tickets complete. The ring keeps a reference to the
    // SubmitContext's internal state, so moving the SubmitContext afterwards is safe; once the
    // SubmitContext is destroyed (which waits for its work) every retired ticket counts as complete.
    static Result<StagingRing> create(const VkContext& ctx, const SubmitContext& submit,
                                      const StagingRingDesc& desc = {});

    [[nodiscard]] bool valid() const noexcept { return buffer_ != VK_NULL_HANDLE; }

    // Allocates `bytes` (offset aligned to `alignment`, 0 = 1). When the ring is
    // full, completed space is reclaimed first; if that is not enough and `waitIfFull`, waits for
    // the oldest retired ticket (repeatedly). Fails with OutOfRange when bytes > capacity or when
    // only not-yet-retired allocations block the space (or the ring is full and !waitIfFull).
    // Errors of the wait itself (e.g. device lost) are returned as is.
    Result<StagingAllocation> allocate(VkDeviceSize bytes, VkDeviceSize alignment = 16,
                                       bool waitIfFull = true);

    // Every allocation made since the previous retire() is released once `ticket` completed.
    // Call it right after submitting the command buffer that reads/writes those allocations.
    void retire(SubmitTicket ticket);

    // Reclaims the space of every completed retired ticket (non-blocking). allocate() calls it.
    void reclaim() noexcept;

    // Host writes -> device: flushes the allocation when the memory is not host-coherent
    // (range rounded to nonCoherentAtomSize). recordUpload() calls it.
    Status flush(const StagingAllocation& alloc) const;
    // Device writes -> host: invalidates the allocation (non-coherent memory) before reading it
    // after the ticket completed. The command buffer must contain a transfer/compute -> host
    // barrier (VkContext::barrierToHost) after the writes.
    Status invalidate(const StagingAllocation& alloc) const;

    // Flushes `src`, then records vkCmdCopyBuffer(src -> dst). `dst.size` must be >= src.size;
    // exactly src.size bytes are copied. Host writes done before vkQueueSubmit need no barrier;
    // add VkContext::barrierTransferToCompute() before compute shaders read `dst`.
    Status recordUpload(VkCommandBuffer cmd, const StagingAllocation& src, BufferSlice dst) const;
    // Readback: records vkCmdCopyBuffer of dst.size bytes from the start of `src` (src.size must
    // be >= dst.size) into `dst`. Follow with VkContext::barrierToHost(), then call invalidate(dst)
    // once the ticket completed and read dst.mapped.
    Status recordDownload(VkCommandBuffer cmd, BufferSlice src, const StagingAllocation& dst) const;

    [[nodiscard]] VkBuffer buffer() const noexcept { return buffer_; }
    [[nodiscard]] VkDeviceSize capacity() const noexcept { return capacity_; }
    // Bytes currently held (open + retired-but-not-completed allocations, wrap padding included).
    [[nodiscard]] VkDeviceSize usedBytes() const noexcept { return used_; }
    [[nodiscard]] bool hostCoherent() const noexcept { return coherent_; }

    void destroy() noexcept;

private:
    struct Retired {
        VkDeviceSize end = 0;       // head position after the last allocation of the group
        VkDeviceSize consumed = 0;  // bytes (padding included) released with this group
        uint64_t ticket = 0;
    };
    Status flushOrInvalidate(const StagingAllocation& alloc, bool flushRange) const;

    VkContext ctx_{};
    std::shared_ptr<SubmitContext::State> submit_;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    VkDeviceSize capacity_ = 0;
    VkDeviceSize memorySize_ = 0;
    VkDeviceSize head_ = 0;
    VkDeviceSize tail_ = 0;
    VkDeviceSize used_ = 0;
    VkDeviceSize openConsumed_ = 0;
    bool coherent_ = true;
    bool alwaysFlush_ = false;
    std::deque<Retired> retired_;
};

} // namespace cynnl::vk
