// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/buffer.hpp"

#include "cynnl/vk/allocator.hpp"

#include <algorithm>
#include <string>

#include <cstring>
#include <utility>

namespace cynnl::vk {

GpuBuffer::~GpuBuffer() {
    destroy();
}

GpuBuffer::GpuBuffer(GpuBuffer&& other) noexcept
    : ctx_(std::move(other.ctx_)), buffer_(other.buffer_), memory_(other.memory_),
      size_(other.size_), memoryBytes_(other.memoryBytes_), deviceAddress_(other.deviceAddress_), hostCoherent_(other.hostCoherent_),
      memoryOffset_(other.memoryOffset_), mapped_(other.mapped_), subAllocation_(std::move(other.subAllocation_)) {
    other.ctx_ = VkContext{};
    other.buffer_ = VK_NULL_HANDLE;
    other.memory_ = VK_NULL_HANDLE;
    other.size_ = 0;
    other.memoryBytes_ = 0;
    other.deviceAddress_ = 0;
    other.memoryOffset_ = 0;
    other.mapped_ = nullptr;
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = std::move(other.ctx_);
        buffer_ = other.buffer_;
        memory_ = other.memory_;
        size_ = other.size_;
        memoryBytes_ = other.memoryBytes_;
        other.memoryBytes_ = 0;
        deviceAddress_ = other.deviceAddress_;
        hostCoherent_ = other.hostCoherent_;
        memoryOffset_ = other.memoryOffset_;
        mapped_ = other.mapped_;
        subAllocation_ = std::move(other.subAllocation_);
        other.ctx_ = VkContext{};
        other.buffer_ = VK_NULL_HANDLE;
        other.memory_ = VK_NULL_HANDLE;
        other.size_ = 0;
        other.deviceAddress_ = 0;
        other.memoryOffset_ = 0;
        other.mapped_ = nullptr;
    }
    return *this;
}

void GpuBuffer::destroy() noexcept {
    if (ctx_.valid()) {
        const auto& tbl = ctx_.table();
        if (buffer_ != VK_NULL_HANDLE) {
            tbl.vkDestroyBuffer(ctx_.device(), buffer_, ctx_.allocationCallbacks());
        }
        if (memory_ != VK_NULL_HANDLE && !subAllocation_) {
            tbl.vkFreeMemory(ctx_.device(), memory_, ctx_.allocationCallbacks());
            ctx_.noteDeviceMemoryFreed(memoryBytes_);
        }
    }
    subAllocation_.reset(); // returns the range to its DeviceAllocator (after the buffer is gone)
    ctx_ = VkContext{};
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    size_ = 0;
    deviceAddress_ = 0;
    memoryOffset_ = 0;
    mapped_ = nullptr;
}

Result<GpuBuffer> GpuBuffer::create(const VkContext& ctx,
                                    VkDeviceSize size,
                                    VkBufferUsageFlags usage,
                                    VkMemoryPropertyFlags memProps) {
    const VkDeviceSize allocSize = (size == 0) ? 16 : size;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = allocSize;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    GpuBuffer buf;
    buf.ctx_ = ctx;
    buf.size_ = allocSize;

    const auto& tbl = ctx.table();
    if (const VkResult vr = tbl.vkCreateBuffer(ctx.device(), &bci, ctx.allocationCallbacks(), &buf.buffer_); vr != VK_SUCCESS) {
        return Status::deviceError(vr, "vkCreateBuffer failed");
    }

    VkMemoryRequirements req{};
    tbl.vkGetBufferMemoryRequirements(ctx.device(), buf.buffer_, &req);

    auto memTypeRes = ctx.findMemoryType(req.memoryTypeBits, memProps);
    if (!memTypeRes.ok()) {
        buf.destroy();
        return memTypeRes.status();
    }

    VkMemoryAllocateFlagsInfo flagsInfo{};
    flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memTypeRes.value();
    buf.hostCoherent_ = ctx.isHostCoherent(memTypeRes.value());
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
        mai.pNext = &flagsInfo;
    }

    if (const VkResult vr = tbl.vkAllocateMemory(ctx.device(), &mai, ctx.allocationCallbacks(), &buf.memory_); vr != VK_SUCCESS) {
        buf.memory_ = VK_NULL_HANDLE;
        buf.destroy();
        return Status::deviceError(vr, "vkAllocateMemory failed");
    }
    buf.memoryBytes_ = mai.allocationSize;
    ctx.noteDeviceMemoryAllocated(mai.allocationSize);

    if (const VkResult vr = tbl.vkBindBufferMemory(ctx.device(), buf.buffer_, buf.memory_, 0); vr != VK_SUCCESS) {
        buf.destroy();
        return Status::deviceError(vr, "vkBindBufferMemory failed");
    }

    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u &&
        tbl.vkGetBufferDeviceAddress != nullptr) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = buf.buffer_;
        buf.deviceAddress_ = tbl.vkGetBufferDeviceAddress(ctx.device(), &bdai);
    }

    return buf;
}

Result<GpuBuffer> GpuBuffer::createSuballocated(const VkContext& ctx,
                                                DeviceAllocator& allocator,
                                                VkDeviceSize size,
                                                VkBufferUsageFlags usage,
                                                VkMemoryPropertyFlags memProps,
                                                VkMemoryPropertyFlags preferredMemProps) {
    if (!ctx.valid() || !allocator.valid()) {
        return Status::error(StatusCode::InvalidArgument, "createSuballocated: invalid context or allocator");
    }
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u && !ctx.capabilities().supportsBufferDeviceAddress) {
        return Status::error(StatusCode::Unsupported,
                             "createSuballocated: SHADER_DEVICE_ADDRESS usage without bufferDeviceAddress");
    }
    const VkDeviceSize allocSize = (size == 0) ? 16 : size;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = allocSize;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    GpuBuffer buf;
    buf.ctx_ = ctx;
    buf.size_ = allocSize;

    const auto& tbl = ctx.table();
    if (const VkResult r = tbl.vkCreateBuffer(ctx.device(), &bci, ctx.allocationCallbacks(), &buf.buffer_); r != VK_SUCCESS) {
        buf.buffer_ = VK_NULL_HANDLE;
        return Status::deviceError(r,
                             "vkCreateBuffer failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
    }
    VkMemoryRequirements req{};
    tbl.vkGetBufferMemoryRequirements(ctx.device(), buf.buffer_, &req);

    std::shared_ptr<void> lease;
    auto allocRes = allocator.allocateLeased(ctx, req, memProps, preferredMemProps, lease);
    if (!allocRes.ok()) {
        return allocRes.status(); // ~GpuBuffer destroys the VkBuffer
    }
    const DeviceAllocation& a = allocRes.value();
    buf.subAllocation_ = std::move(lease);
    buf.memory_ = a.memory;
    buf.memoryOffset_ = a.offset;
    buf.mapped_ = a.mapped;
    buf.hostCoherent_ = a.hostCoherent;

    if (const VkResult r = tbl.vkBindBufferMemory(ctx.device(), buf.buffer_, buf.memory_, buf.memoryOffset_);
        r != VK_SUCCESS) {
        return Status::deviceError(r,
                             "vkBindBufferMemory failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
    }
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u && tbl.vkGetBufferDeviceAddress != nullptr) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = buf.buffer_;
        buf.deviceAddress_ = tbl.vkGetBufferDeviceAddress(ctx.device(), &bdai);
    }
    return buf;
}

Status GpuBuffer::flushSubAllocation(bool doFlush) const {
    if (hostCoherent_) {
        return Status::success();
    }
    // The allocator aligns non-coherent sub-allocations to nonCoherentAtomSize and pads them to it.
    const VkDeviceSize atom = std::max<VkDeviceSize>(ctx_.limits().nonCoherentAtomSize, 1);
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory_;
    range.offset = memoryOffset_;
    range.size = alignUp64(size_, atom);
    const auto& tbl = ctx_.table();
    const VkResult r = doFlush ? tbl.vkFlushMappedMemoryRanges(ctx_.device(), 1, &range)
                               : tbl.vkInvalidateMappedMemoryRanges(ctx_.device(), 1, &range);
    if (r != VK_SUCCESS) {
        return Status::deviceError(r, std::string(doFlush ? "vkFlushMappedMemoryRanges" : "vkInvalidateMappedMemoryRanges") +
                                                      " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
    }
    return Status::success();
}

Status GpuBuffer::uploadHost(const void* data, VkDeviceSize bytes, VkDeviceSize dstOffset) const {
    if (!ctx_.valid() || memory_ == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "Buffer not initialized");
    }
    if (bytes == 0) {
        return Status::success();
    }
    if (dstOffset > size_ || bytes > size_ - dstOffset) {
        return Status::error(StatusCode::OutOfRange, "uploadHost range exceeds buffer size");
    }
    if (subAllocation_) {
        if (mapped_ == nullptr) {
            return Status::error(StatusCode::InvalidArgument, "uploadHost: buffer memory is not host-visible");
        }
        std::memcpy(static_cast<char*>(mapped_) + dstOffset, data, static_cast<size_t>(bytes));
        return flushSubAllocation(true);
    }
    void* mapped = nullptr;
    const auto& tbl = ctx_.table();
    // Map the whole allocation: keeps flush ranges trivially aligned to nonCoherentAtomSize.
    if (const VkResult r = tbl.vkMapMemory(ctx_.device(), memory_, 0, VK_WHOLE_SIZE, 0, &mapped); r != VK_SUCCESS) {
        return Status::deviceError(r,
                             "vkMapMemory failed during uploadHost (VkResult " + std::to_string(static_cast<int>(r)) + ")");
    }
    std::memcpy(static_cast<char*>(mapped) + dstOffset, data, static_cast<size_t>(bytes));
    if (!hostCoherent_) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        tbl.vkFlushMappedMemoryRanges(ctx_.device(), 1, &range);
    }
    tbl.vkUnmapMemory(ctx_.device(), memory_);
    return Status::success();
}

Status GpuBuffer::downloadHost(void* dst, VkDeviceSize bytes, VkDeviceSize srcOffset) const {
    if (!ctx_.valid() || memory_ == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "Buffer not initialized");
    }
    if (bytes == 0) {
        return Status::success();
    }
    if (srcOffset > size_ || bytes > size_ - srcOffset) {
        return Status::error(StatusCode::OutOfRange, "downloadHost range exceeds buffer size");
    }
    if (subAllocation_) {
        if (mapped_ == nullptr) {
            return Status::error(StatusCode::InvalidArgument, "downloadHost: buffer memory is not host-visible");
        }
        if (Status st = flushSubAllocation(false); !st.ok()) {
            return st;
        }
        std::memcpy(dst, static_cast<const char*>(mapped_) + srcOffset, static_cast<size_t>(bytes));
        return Status::success();
    }
    void* mapped = nullptr;
    const auto& tbl = ctx_.table();
    if (const VkResult r = tbl.vkMapMemory(ctx_.device(), memory_, 0, VK_WHOLE_SIZE, 0, &mapped); r != VK_SUCCESS) {
        return Status::deviceError(r,
                             "vkMapMemory failed during downloadHost (VkResult " + std::to_string(static_cast<int>(r)) + ")");
    }
    if (!hostCoherent_) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        tbl.vkInvalidateMappedMemoryRanges(ctx_.device(), 1, &range);
    }
    std::memcpy(dst, static_cast<const char*>(mapped) + srcOffset, static_cast<size_t>(bytes));
    tbl.vkUnmapMemory(ctx_.device(), memory_);
    return Status::success();
}

Status submitOneShot(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                     const std::function<void(VkCommandBuffer)>& recordFn) {
    const auto& tbl = ctx.table();

    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (const VkResult vr = tbl.vkAllocateCommandBuffers(ctx.device(), &ai, &cmd); vr != VK_SUCCESS) {
        return Status::deviceError(vr, "vkAllocateCommandBuffers failed");
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (const VkResult vr = tbl.vkBeginCommandBuffer(cmd, &bi); vr != VK_SUCCESS) {
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::deviceError(vr, "vkBeginCommandBuffer failed");
    }

    recordFn(cmd);

    if (const VkResult vr = tbl.vkEndCommandBuffer(cmd); vr != VK_SUCCESS) {
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::deviceError(vr, "vkEndCommandBuffer failed");
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (const VkResult vr = tbl.vkCreateFence(ctx.device(), &fci, ctx.allocationCallbacks(), &fence); vr != VK_SUCCESS) {
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::deviceError(vr, "vkCreateFence failed");
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    const VkResult subRes = tbl.vkQueueSubmit(queue, 1, &si, fence);
    VkResult waitRes = VK_SUCCESS;
    if (subRes == VK_SUCCESS) {
        waitRes = tbl.vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX);
    }

    if (subRes != VK_SUCCESS) {
        tbl.vkDestroyFence(ctx.device(), fence, ctx.allocationCallbacks());
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::deviceError(subRes,
                             "vkQueueSubmit failed (VkResult " + std::to_string(static_cast<int>(subRes)) + ")");
    }
    if (waitRes != VK_SUCCESS) {
        // Device lost / timeout: the command buffer may still be pending, so it is NOT freed here
        // (freeing a pending command buffer is undefined behaviour). The fence is leaked for the
        // same reason; the device is unusable anyway after VK_ERROR_DEVICE_LOST.
        return Status::deviceError(waitRes,
                             "vkWaitForFences failed (VkResult " + std::to_string(static_cast<int>(waitRes)) + ")");
    }

    tbl.vkDestroyFence(ctx.device(), fence, ctx.allocationCallbacks());
    tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
    return Status::success();
}

} // namespace cynnl::vk
