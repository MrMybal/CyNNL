// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/buffer.hpp"

#include <string>

#include <cstring>
#include <utility>

namespace cynnl::vk {

GpuBuffer::~GpuBuffer() {
    destroy();
}

GpuBuffer::GpuBuffer(GpuBuffer&& other) noexcept
    : ctx_(std::move(other.ctx_)), buffer_(other.buffer_), memory_(other.memory_),
      size_(other.size_), deviceAddress_(other.deviceAddress_), hostCoherent_(other.hostCoherent_) {
    other.ctx_ = VkContext{};
    other.buffer_ = VK_NULL_HANDLE;
    other.memory_ = VK_NULL_HANDLE;
    other.size_ = 0;
    other.deviceAddress_ = 0;
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = std::move(other.ctx_);
        buffer_ = other.buffer_;
        memory_ = other.memory_;
        size_ = other.size_;
        deviceAddress_ = other.deviceAddress_;
        hostCoherent_ = other.hostCoherent_;
        other.ctx_ = VkContext{};
        other.buffer_ = VK_NULL_HANDLE;
        other.memory_ = VK_NULL_HANDLE;
        other.size_ = 0;
        other.deviceAddress_ = 0;
    }
    return *this;
}

void GpuBuffer::destroy() noexcept {
    if (ctx_.valid()) {
        const auto& tbl = ctx_.table();
        if (buffer_ != VK_NULL_HANDLE) {
            tbl.vkDestroyBuffer(ctx_.device(), buffer_, nullptr);
        }
        if (memory_ != VK_NULL_HANDLE) {
            tbl.vkFreeMemory(ctx_.device(), memory_, nullptr);
        }
    }
    ctx_ = VkContext{};
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    size_ = 0;
    deviceAddress_ = 0;
}

Result<GpuBuffer> GpuBuffer::create(const VkContext& ctx,
                                    VkDeviceSize size,
                                    VkBufferUsageFlags usage,
                                    VkMemoryPropertyFlags memProps) {
    const VkDeviceSize allocSize = (size == 0) ? 16 : size;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = allocSize;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    GpuBuffer buf;
    buf.ctx_ = ctx;
    buf.size_ = allocSize;

    const auto& tbl = ctx.table();
    if (tbl.vkCreateBuffer(ctx.device(), &bci, nullptr, &buf.buffer_) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateBuffer failed");
    }

    VkMemoryRequirements req{};
    tbl.vkGetBufferMemoryRequirements(ctx.device(), buf.buffer_, &req);

    auto memTypeRes = ctx.findMemoryType(req.memoryTypeBits, memProps);
    if (!memTypeRes.ok()) {
        buf.destroy();
        return memTypeRes.status();
    }

    VkMemoryAllocateFlagsInfo flagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memTypeRes.value();
    buf.hostCoherent_ = ctx.isHostCoherent(memTypeRes.value());
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
        mai.pNext = &flagsInfo;
    }

    if (tbl.vkAllocateMemory(ctx.device(), &mai, nullptr, &buf.memory_) != VK_SUCCESS) {
        buf.destroy();
        return Status::error(StatusCode::IoError, "vkAllocateMemory failed");
    }

    if (tbl.vkBindBufferMemory(ctx.device(), buf.buffer_, buf.memory_, 0) != VK_SUCCESS) {
        buf.destroy();
        return Status::error(StatusCode::IoError, "vkBindBufferMemory failed");
    }

    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u &&
        tbl.vkGetBufferDeviceAddress != nullptr) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = buf.buffer_;
        buf.deviceAddress_ = tbl.vkGetBufferDeviceAddress(ctx.device(), &bdai);
    }

    return buf;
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
    void* mapped = nullptr;
    const auto& tbl = ctx_.table();
    // Map the whole allocation: keeps flush ranges trivially aligned to nonCoherentAtomSize.
    if (const VkResult r = tbl.vkMapMemory(ctx_.device(), memory_, 0, VK_WHOLE_SIZE, 0, &mapped); r != VK_SUCCESS) {
        return Status::error(StatusCode::IoError,
                             "vkMapMemory failed during uploadHost (VkResult " + std::to_string(static_cast<int>(r)) + ")");
    }
    std::memcpy(static_cast<char*>(mapped) + dstOffset, data, static_cast<size_t>(bytes));
    if (!hostCoherent_) {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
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
    void* mapped = nullptr;
    const auto& tbl = ctx_.table();
    if (const VkResult r = tbl.vkMapMemory(ctx_.device(), memory_, 0, VK_WHOLE_SIZE, 0, &mapped); r != VK_SUCCESS) {
        return Status::error(StatusCode::IoError,
                             "vkMapMemory failed during downloadHost (VkResult " + std::to_string(static_cast<int>(r)) + ")");
    }
    if (!hostCoherent_) {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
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

    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (tbl.vkAllocateCommandBuffers(ctx.device(), &ai, &cmd) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkAllocateCommandBuffers failed");
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (tbl.vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::error(StatusCode::IoError, "vkBeginCommandBuffer failed");
    }

    recordFn(cmd);

    if (tbl.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::error(StatusCode::IoError, "vkEndCommandBuffer failed");
    }

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    if (tbl.vkCreateFence(ctx.device(), &fci, nullptr, &fence) != VK_SUCCESS) {
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::error(StatusCode::IoError, "vkCreateFence failed");
    }

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    const VkResult subRes = tbl.vkQueueSubmit(queue, 1, &si, fence);
    VkResult waitRes = VK_SUCCESS;
    if (subRes == VK_SUCCESS) {
        waitRes = tbl.vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX);
    }

    if (subRes != VK_SUCCESS) {
        tbl.vkDestroyFence(ctx.device(), fence, nullptr);
        tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
        return Status::error(StatusCode::IoError,
                             "vkQueueSubmit failed (VkResult " + std::to_string(static_cast<int>(subRes)) + ")");
    }
    if (waitRes != VK_SUCCESS) {
        // Device lost / timeout: the command buffer may still be pending, so it is NOT freed here
        // (freeing a pending command buffer is undefined behaviour). The fence is leaked for the
        // same reason; the device is unusable anyway after VK_ERROR_DEVICE_LOST.
        return Status::error(StatusCode::IoError,
                             "vkWaitForFences failed (VkResult " + std::to_string(static_cast<int>(waitRes)) + ")");
    }

    tbl.vkDestroyFence(ctx.device(), fence, nullptr);
    tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &cmd);
    return Status::success();
}

} // namespace cynnl::vk
