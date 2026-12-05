// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/allocator.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cynnl::vk {

namespace {

Status vkError(const char* what, VkResult r) {
    return Status::deviceError(static_cast<int32_t>(r),
                         std::string(what) + " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
}

} // namespace

struct DeviceAllocator::Impl {
    struct Block {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        uint32_t typeIndex = 0;
        AllocationTiling tiling = AllocationTiling::Linear;
        bool dedicated = false;
        bool coherent = true;
        void* mapped = nullptr;
        std::map<VkDeviceSize, VkDeviceSize> freeRanges; // offset -> size, sorted, never adjacent
        uint64_t allocationCount = 0;
        VkDeviceSize usedBytes = 0;
    };

    VkContext ctx{};
    DeviceAllocatorDesc desc{};
    VkPhysicalDeviceMemoryProperties memProps{};
    VkDeviceSize granularity = 1;
    VkDeviceSize atom = 1;
    bool deviceAddress = false;
    mutable std::mutex mutex;
    std::vector<std::unique_ptr<Block>> blocks;

    ~Impl() {
        for (auto& b : blocks) {
            destroyBlock(*b);
        }
    }

    void destroyBlock(Block& b) noexcept {
        if (b.memory == VK_NULL_HANDLE) {
            return;
        }
        if (b.mapped != nullptr) {
            ctx.table().vkUnmapMemory(ctx.device(), b.memory);
        }
        ctx.table().vkFreeMemory(ctx.device(), b.memory, ctx.allocationCallbacks());
        ctx.noteDeviceMemoryFreed(b.size);
        b.memory = VK_NULL_HANDLE;
        b.mapped = nullptr;
    }

    [[nodiscard]] bool hostVisible(uint32_t type) const noexcept {
        return (memProps.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u;
    }

    // Linear and optimal resources share blocks only when granularity cannot separate them.
    [[nodiscard]] AllocationTiling tilingClass(AllocationTiling t) const noexcept {
        return (granularity > 1u) ? t : AllocationTiling::Linear;
    }

    Result<Block*> newBlock(uint32_t type, AllocationTiling tiling, VkDeviceSize minSize, bool dedicated) {
        const bool visible = hostVisible(type);
        const bool coherent = ctx.isHostCoherent(type);
        const VkDeviceSize roundTo = (visible && !coherent) ? atom : 1u;
        const VkDeviceSize needed = alignUp64(minSize, roundTo);
        const VkDeviceSize maxSize = std::max<VkDeviceSize>(ctx.limits().maxMemoryAllocationSize, needed);
        VkDeviceSize size = dedicated ? needed : std::min(std::max(desc.blockSize, needed), maxSize);

        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.memoryTypeIndex = type;
        mai.pNext = deviceAddress ? &flags : nullptr;

        VkDeviceMemory memory = VK_NULL_HANDLE;
        for (;;) {
            mai.allocationSize = size;
            const VkResult r = ctx.table().vkAllocateMemory(ctx.device(), &mai, ctx.allocationCallbacks(), &memory);
            if (r == VK_SUCCESS) {
                break;
            }
            const bool oom = (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY);
            if (!oom || size <= needed) {
                return vkError("vkAllocateMemory", r);
            }
            size = std::max(needed, alignUp64(size / 2u, roundTo)); // retry with a smaller block
        }

        ctx.noteDeviceMemoryAllocated(size);
        auto block = std::make_unique<Block>();
        block->memory = memory;
        block->size = size;
        block->typeIndex = type;
        block->tiling = tiling;
        block->dedicated = dedicated;
        block->coherent = coherent;
        if (visible) {
            if (const VkResult r = ctx.table().vkMapMemory(ctx.device(), memory, 0, VK_WHOLE_SIZE, 0, &block->mapped);
                r != VK_SUCCESS) {
                block->mapped = nullptr;
                destroyBlock(*block);
                return vkError("vkMapMemory", r);
            }
        }
        block->freeRanges.emplace(VkDeviceSize{0}, size);
        blocks.push_back(std::move(block));
        return blocks.back().get();
    }

    // First fit inside one block. Returns the aligned offset or UINT64_MAX.
    static VkDeviceSize carve(Block& b, VkDeviceSize reserve, VkDeviceSize alignment) {
        for (auto it = b.freeRanges.begin(); it != b.freeRanges.end(); ++it) {
            const VkDeviceSize start = it->first;
            const VkDeviceSize end = it->first + it->second;
            const VkDeviceSize aligned = alignUp64(start, alignment);
            if (aligned >= end || reserve > end - aligned) {
                continue;
            }
            b.freeRanges.erase(it);
            if (aligned > start) {
                b.freeRanges.emplace(start, aligned - start);
            }
            if (aligned + reserve < end) {
                b.freeRanges.emplace(aligned + reserve, end - (aligned + reserve));
            }
            return aligned;
        }
        return UINT64_MAX;
    }

    [[nodiscard]] Block* findBlock(const void* handle) const noexcept {
        for (const auto& b : blocks) {
            if (b.get() == handle) {
                return b.get();
            }
        }
        return nullptr;
    }

    void releaseBlock(Block* b) noexcept {
        for (auto it = blocks.begin(); it != blocks.end(); ++it) {
            if (it->get() == b) {
                destroyBlock(*b);
                blocks.erase(it);
                return;
            }
        }
    }

    void free(const DeviceAllocation& a) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        Block* b = findBlock(a.block);
        if (b == nullptr || a.reservedSize == 0 || a.offset > b->size || a.reservedSize > b->size - a.offset) {
            return;
        }
        const VkDeviceSize start = a.offset;
        const VkDeviceSize end = a.offset + a.reservedSize;
        // Reject double frees (range overlapping a free range).
        auto next = b->freeRanges.lower_bound(start);
        if (next != b->freeRanges.end() && next->first < end) {
            return;
        }
        if (next != b->freeRanges.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second > start) {
                return;
            }
        }

        VkDeviceSize newStart = start;
        VkDeviceSize newEnd = end;
        if (next != b->freeRanges.end() && next->first == end) {
            newEnd = next->first + next->second;
            next = b->freeRanges.erase(next);
        }
        if (next != b->freeRanges.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == start) {
                newStart = prev->first;
                b->freeRanges.erase(prev);
            }
        }
        b->freeRanges.emplace(newStart, newEnd - newStart);
        b->allocationCount -= 1u;
        b->usedBytes -= a.size;

        if (b->allocationCount == 0u && (b->dedicated || desc.freeEmptyBlocks)) {
            releaseBlock(b);
        }
    }

    Status flushOrInvalidate(const DeviceAllocation& a, VkDeviceSize offset, VkDeviceSize size, bool doFlush) const {
        if (!a.valid() || a.mapped == nullptr) {
            return Status::error(StatusCode::InvalidArgument, "DeviceAllocator: allocation is not host-visible");
        }
        if (offset > a.size) {
            return Status::error(StatusCode::OutOfRange, "DeviceAllocator: flush range outside the allocation");
        }
        if (size == VK_WHOLE_SIZE) {
            size = a.size - offset;
        }
        if (size > a.size - offset) {
            return Status::error(StatusCode::OutOfRange, "DeviceAllocator: flush range outside the allocation");
        }
        if (a.hostCoherent || size == 0) {
            return Status::success();
        }
        // Non-coherent sub-allocations start on an atom and own an atom-padded range.
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = a.memory;
        range.offset = a.offset + offset / atom * atom;
        range.size = std::min(alignUp64(a.offset + offset + size, atom), a.offset + a.reservedSize) - range.offset;
        const VkResult r = doFlush ? ctx.table().vkFlushMappedMemoryRanges(ctx.device(), 1, &range)
                                   : ctx.table().vkInvalidateMappedMemoryRanges(ctx.device(), 1, &range);
        return (r == VK_SUCCESS) ? Status::success()
                                 : vkError(doFlush ? "vkFlushMappedMemoryRanges" : "vkInvalidateMappedMemoryRanges", r);
    }
};

Result<DeviceAllocator> DeviceAllocator::create(const VkContext& ctx, const DeviceAllocatorDesc& desc) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "DeviceAllocator::create: invalid context");
    }
    if (desc.blockSize == 0) {
        return Status::error(StatusCode::InvalidArgument, "DeviceAllocator::create: blockSize must be > 0");
    }
    auto impl = std::make_shared<Impl>();
    impl->ctx = ctx;
    impl->desc = desc;
    if (impl->desc.dedicatedThreshold == 0) {
        impl->desc.dedicatedThreshold = desc.blockSize / 2u;
    }
    vkGetPhysicalDeviceMemoryProperties(ctx.physicalDevice(), &impl->memProps);
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice(), &props);
    impl->granularity = std::max<VkDeviceSize>(props.limits.bufferImageGranularity, 1);
    impl->atom = std::max<VkDeviceSize>(ctx.limits().nonCoherentAtomSize, 1);
    impl->deviceAddress = ctx.capabilities().supportsBufferDeviceAddress;

    DeviceAllocator a;
    a.impl_ = std::move(impl);
    return a;
}

Result<DeviceAllocation> DeviceAllocator::allocate(const VkMemoryRequirements& req, VkMemoryPropertyFlags required,
                                                   VkMemoryPropertyFlags preferred, AllocationTiling tiling) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "DeviceAllocator not initialized");
    }
    if (req.size == 0) {
        return Status::error(StatusCode::InvalidArgument, "DeviceAllocator::allocate: zero size");
    }
    Impl& im = *impl_;
    auto typeRes = im.ctx.findMemoryType(req.memoryTypeBits, required, preferred);
    if (!typeRes.ok()) {
        return typeRes.status();
    }
    const uint32_t type = typeRes.value();
    const bool visible = im.hostVisible(type);
    const bool coherent = im.ctx.isHostCoherent(type);
    VkDeviceSize alignment = std::max<VkDeviceSize>(req.alignment, 1);
    VkDeviceSize reserve = req.size;
    if (visible && !coherent) {
        alignment = std::max(alignment, im.atom); // both are powers of two
        reserve = alignUp64(reserve, im.atom);
    }
    const AllocationTiling cls = im.tilingClass(tiling);

    std::lock_guard<std::mutex> lock(im.mutex);
    Impl::Block* block = nullptr;
    VkDeviceSize offset = UINT64_MAX;
    const bool dedicated = reserve > im.desc.dedicatedThreshold;
    if (!dedicated) {
        for (auto& b : im.blocks) {
            if (b->dedicated || b->typeIndex != type || b->tiling != cls) {
                continue;
            }
            offset = Impl::carve(*b, reserve, alignment);
            if (offset != UINT64_MAX) {
                block = b.get();
                break;
            }
        }
    }
    if (block == nullptr) {
        auto nb = im.newBlock(type, cls, reserve, dedicated);
        if (!nb.ok()) {
            return nb.status();
        }
        block = nb.value();
        offset = Impl::carve(*block, reserve, alignment);
        if (offset == UINT64_MAX) { // cannot happen: offset 0 is aligned and the block is large enough
            im.releaseBlock(block);
            return Status::error(StatusCode::IoError, "DeviceAllocator: new block too small");
        }
    }
    block->allocationCount += 1u;
    block->usedBytes += req.size;

    DeviceAllocation a;
    a.memory = block->memory;
    a.offset = offset;
    a.size = req.size;
    a.memoryTypeIndex = type;
    a.mapped = (block->mapped != nullptr) ? static_cast<char*>(block->mapped) + offset : nullptr;
    a.hostCoherent = coherent;
    a.dedicated = block->dedicated;
    a.block = block;
    a.reservedSize = reserve;
    return a;
}

Result<DeviceAllocation> DeviceAllocator::allocateLeased(const VkContext& ctx, const VkMemoryRequirements& req,
                                                         VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred,
                                                         std::shared_ptr<void>& lease) {
    if (impl_ && impl_->ctx.device() != ctx.device()) {
        return Status::error(StatusCode::InvalidArgument, "DeviceAllocator: buffer and allocator use different VkDevices");
    }
    auto res = allocate(req, required, preferred, AllocationTiling::Linear);
    if (res.ok()) {
        std::shared_ptr<Impl> impl = impl_;
        const DeviceAllocation a = res.value();
        lease = std::shared_ptr<void>(impl.get(), [impl, a](void*) { impl->free(a); });
    }
    return res;
}

void DeviceAllocator::free(const DeviceAllocation& allocation) noexcept {
    if (impl_) {
        impl_->free(allocation);
    }
}

Status DeviceAllocator::flush(const DeviceAllocation& allocation, VkDeviceSize offset, VkDeviceSize size) const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "DeviceAllocator not initialized");
    }
    return impl_->flushOrInvalidate(allocation, offset, size, true);
}

Status DeviceAllocator::invalidate(const DeviceAllocation& allocation, VkDeviceSize offset, VkDeviceSize size) const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "DeviceAllocator not initialized");
    }
    return impl_->flushOrInvalidate(allocation, offset, size, false);
}

void DeviceAllocator::releaseEmptyBlocks() noexcept {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto& blocks = impl_->blocks;
    for (auto it = blocks.begin(); it != blocks.end();) {
        if ((*it)->allocationCount == 0u) {
            impl_->destroyBlock(**it);
            it = blocks.erase(it);
        } else {
            ++it;
        }
    }
}

DeviceAllocatorStats DeviceAllocator::stats() const {
    DeviceAllocatorStats s;
    if (!impl_) {
        return s;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    s.bufferImageGranularity = impl_->granularity;
    for (const auto& b : impl_->blocks) {
        s.blockCount += 1u;
        s.dedicatedBlockCount += b->dedicated ? 1u : 0u;
        s.emptyBlockCount += (b->allocationCount == 0u) ? 1u : 0u;
        s.allocationCount += b->allocationCount;
        s.reservedBytes += b->size;
        s.usedBytes += b->usedBytes;
    }
    return s;
}

const DeviceAllocatorDesc& DeviceAllocator::desc() const noexcept {
    static const DeviceAllocatorDesc kDefault{};
    return impl_ ? impl_->desc : kDefault;
}

} // namespace cynnl::vk
