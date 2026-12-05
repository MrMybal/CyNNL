// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/staging.hpp"

#include "submit_state.hpp"

#include <algorithm>
#include <utility>

namespace cynnl::vk {

StagingRing::~StagingRing() {
    destroy();
}

StagingRing::StagingRing(StagingRing&& other) noexcept {
    *this = std::move(other);
}

StagingRing& StagingRing::operator=(StagingRing&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = std::exchange(other.ctx_, VkContext{});
        submit_ = std::move(other.submit_);
        buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
        memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
        mapped_ = std::exchange(other.mapped_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        memorySize_ = std::exchange(other.memorySize_, 0);
        head_ = std::exchange(other.head_, 0);
        tail_ = std::exchange(other.tail_, 0);
        used_ = std::exchange(other.used_, 0);
        openConsumed_ = std::exchange(other.openConsumed_, 0);
        coherent_ = std::exchange(other.coherent_, true);
        alwaysFlush_ = std::exchange(other.alwaysFlush_, false);
        retired_ = std::move(other.retired_);
        other.retired_.clear();
    }
    return *this;
}

void StagingRing::destroy() noexcept {
    if (ctx_.valid()) {
        // The GPU may still read retired allocations: wait for their tickets first.
        if (submit_) {
            for (const Retired& r : retired_) {
                (void)submit_->wait(r.ticket, UINT64_MAX);
            }
        }
        const auto& tbl = ctx_.table();
        if (mapped_ != nullptr) {
            tbl.vkUnmapMemory(ctx_.device(), memory_);
        }
        if (buffer_ != VK_NULL_HANDLE) {
            tbl.vkDestroyBuffer(ctx_.device(), buffer_, ctx_.allocationCallbacks());
        }
        if (memory_ != VK_NULL_HANDLE) {
            tbl.vkFreeMemory(ctx_.device(), memory_, ctx_.allocationCallbacks());
            ctx_.noteDeviceMemoryFreed(memorySize_);
        }
    }
    ctx_ = VkContext{};
    submit_.reset();
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    mapped_ = nullptr;
    capacity_ = memorySize_ = head_ = tail_ = used_ = openConsumed_ = 0;
    retired_.clear();
}

Result<StagingRing> StagingRing::create(const VkContext& ctx, const SubmitContext& submit,
                                        const StagingRingDesc& desc) {
    if (!ctx.valid() || !submit.valid()) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing::create: invalid context or SubmitContext");
    }
    if (submit.s_->ctx.device() != ctx.device()) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing::create: SubmitContext uses another VkDevice");
    }
    if (desc.capacity == 0) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing::create: capacity must be > 0");
    }

    StagingRing ring;
    ring.ctx_ = ctx;
    ring.submit_ = submit.s_;
    ring.capacity_ = desc.capacity;
    ring.alwaysFlush_ = desc.alwaysFlush;

    const auto& tbl = ctx.table();
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = desc.capacity;
    bci.usage = desc.usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (const VkResult r = tbl.vkCreateBuffer(ctx.device(), &bci, ctx.allocationCallbacks(), &ring.buffer_); r != VK_SUCCESS) {
        ring.buffer_ = VK_NULL_HANDLE;
        return vkResultError("vkCreateBuffer", r);
    }

    VkMemoryRequirements req{};
    tbl.vkGetBufferMemoryRequirements(ctx.device(), ring.buffer_, &req);
    auto type = ctx.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, desc.preferredMemory);
    if (!type.ok()) {
        return type.status();
    }
    ring.coherent_ = ctx.isHostCoherent(type.value());

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type.value();
    if (const VkResult r = tbl.vkAllocateMemory(ctx.device(), &mai, ctx.allocationCallbacks(), &ring.memory_); r != VK_SUCCESS) {
        ring.memory_ = VK_NULL_HANDLE;
        return vkResultError("vkAllocateMemory", r);
    }
    ring.memorySize_ = req.size;
    ctx.noteDeviceMemoryAllocated(req.size);
    if (const VkResult r = tbl.vkBindBufferMemory(ctx.device(), ring.buffer_, ring.memory_, 0); r != VK_SUCCESS) {
        return vkResultError("vkBindBufferMemory", r);
    }
    if (const VkResult r = tbl.vkMapMemory(ctx.device(), ring.memory_, 0, VK_WHOLE_SIZE, 0, &ring.mapped_);
        r != VK_SUCCESS) {
        ring.mapped_ = nullptr;
        return vkResultError("vkMapMemory", r);
    }
    return ring;
}

void StagingRing::reclaim() noexcept {
    while (!retired_.empty()) {
        const Retired& r = retired_.front();
        if (submit_ && !submit_->isComplete(r.ticket)) {
            break;
        }
        tail_ = r.end;
        used_ -= r.consumed;
        retired_.pop_front();
    }
    if (used_ == 0) {
        head_ = tail_ = 0; // empty: restart at the beginning for the largest contiguous space
    }
}

Result<StagingAllocation> StagingRing::allocate(VkDeviceSize bytes, VkDeviceSize alignment, bool waitIfFull) {
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing not initialized");
    }
    if (bytes == 0) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing::allocate: zero bytes");
    }
    if (bytes > capacity_) {
        return Status::error(StatusCode::OutOfRange, "StagingRing::allocate: request larger than the ring");
    }
    alignment = std::max<VkDeviceSize>(alignment, 1);

    for (;;) {
        reclaim();

        // Live data is [tail_, head_) circularly; used_ disambiguates empty from full.
        bool placed = false;
        VkDeviceSize offset = 0;
        VkDeviceSize consumed = 0;
        if (used_ == 0 || head_ > tail_) {
            const VkDeviceSize a = alignUp64(head_, alignment);
            if (a <= capacity_ && bytes <= capacity_ - a) {
                offset = a;
                consumed = a + bytes - head_;
                placed = true;
            } else if (used_ != 0 && bytes <= tail_) {
                offset = 0; // wrap: the tail end [head_, capacity_) becomes padding
                consumed = (capacity_ - head_) + bytes;
                placed = true;
            }
        } else if (head_ < tail_) {
            const VkDeviceSize a = alignUp64(head_, alignment);
            if (a <= tail_ && bytes <= tail_ - a) {
                offset = a;
                consumed = a + bytes - head_;
                placed = true;
            }
        }

        if (placed) {
            head_ = offset + bytes;
            used_ += consumed;
            openConsumed_ += consumed;
            StagingAllocation alloc;
            alloc.buffer = buffer_;
            alloc.offset = offset;
            alloc.size = bytes;
            alloc.mapped = static_cast<char*>(mapped_) + offset;
            return alloc;
        }
        if (retired_.empty()) {
            return Status::error(StatusCode::OutOfRange,
                                 "StagingRing::allocate: ring exhausted by allocations not retired yet");
        }
        if (!waitIfFull) {
            return Status::error(StatusCode::OutOfRange, "StagingRing::allocate: ring full");
        }
        if (Status st = submit_->wait(retired_.front().ticket, UINT64_MAX); !st.ok()) {
            return st;
        }
    }
}

void StagingRing::retire(SubmitTicket ticket) {
    if (openConsumed_ == 0) {
        return;
    }
    retired_.push_back(Retired{head_, openConsumed_, ticket.value});
    openConsumed_ = 0;
}

Status StagingRing::flushOrInvalidate(const StagingAllocation& alloc, bool flushRange) const {
    if (!valid() || alloc.buffer != buffer_ || alloc.offset > capacity_ || alloc.size > capacity_ - alloc.offset) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing: allocation does not belong to this ring");
    }
    if ((coherent_ && !alwaysFlush_) || alloc.size == 0) {
        return Status::success();
    }
    // Non-coherent ranges must start and end on nonCoherentAtomSize (or end at the allocation end).
    const VkDeviceSize atom = std::max<VkDeviceSize>(ctx_.limits().nonCoherentAtomSize, 1);
    const VkDeviceSize begin = alloc.offset / atom * atom;
    const VkDeviceSize end = alignUp64(alloc.offset + alloc.size, atom);
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory_;
    range.offset = begin;
    range.size = (end >= memorySize_) ? VK_WHOLE_SIZE : end - begin;
    const auto& tbl = ctx_.table();
    const VkResult r = flushRange ? tbl.vkFlushMappedMemoryRanges(ctx_.device(), 1, &range)
                                  : tbl.vkInvalidateMappedMemoryRanges(ctx_.device(), 1, &range);
    return (r == VK_SUCCESS) ? Status::success()
                             : vkResultError(flushRange ? "vkFlushMappedMemoryRanges" : "vkInvalidateMappedMemoryRanges", r);
}

Status StagingRing::flush(const StagingAllocation& alloc) const {
    return flushOrInvalidate(alloc, true);
}

Status StagingRing::invalidate(const StagingAllocation& alloc) const {
    return flushOrInvalidate(alloc, false);
}

Status StagingRing::recordUpload(VkCommandBuffer cmd, const StagingAllocation& src, BufferSlice dst) const {
    if (cmd == VK_NULL_HANDLE || !src.valid() || !dst.valid()) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing::recordUpload: invalid arguments");
    }
    if (dst.size < src.size) {
        return Status::error(StatusCode::OutOfRange, "StagingRing::recordUpload: destination slice too small");
    }
    if (Status st = flush(src); !st.ok()) {
        return st;
    }
    VkBufferCopy region{src.offset, dst.offset, src.size};
    ctx_.table().vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, &region);
    return Status::success();
}

Status StagingRing::recordDownload(VkCommandBuffer cmd, BufferSlice src, const StagingAllocation& dst) const {
    if (cmd == VK_NULL_HANDLE || !src.valid() || !dst.valid() || dst.buffer != buffer_) {
        return Status::error(StatusCode::InvalidArgument, "StagingRing::recordDownload: invalid arguments");
    }
    if (src.size < dst.size) {
        return Status::error(StatusCode::OutOfRange, "StagingRing::recordDownload: source slice too small");
    }
    VkBufferCopy region{src.offset, dst.offset, dst.size};
    ctx_.table().vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, &region);
    return Status::success();
}

} // namespace cynnl::vk
