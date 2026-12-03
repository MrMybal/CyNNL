// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace cynnl::vk {

struct BufferSlice {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;

    [[nodiscard]] bool valid() const noexcept { return buffer != VK_NULL_HANDLE && size > 0; }
};

class DeviceAllocator;

// Lightweight RAII Vulkan buffer allocated on an externally owned VkDevice.
// create(): one dedicated VkDeviceMemory per buffer (0.2 behaviour). createSuballocated(): the
// memory is a range of a DeviceAllocator block (see cynnl/vk/allocator.hpp), released on
// destroy()/move-assignment; memory() is then the shared block and memoryOffset() the range start.
class GpuBuffer {
public:
    GpuBuffer() = default;
    ~GpuBuffer();

    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&& other) noexcept;
    GpuBuffer& operator=(GpuBuffer&& other) noexcept;

    static Result<GpuBuffer> create(const VkContext& ctx,
                                    VkDeviceSize size,
                                    VkBufferUsageFlags usage,
                                    VkMemoryPropertyFlags memProps);

    // v0.3: same buffer, memory sub-allocated from `allocator` (which must use the same VkDevice).
    // `memProps` are required flags, `preferredMemProps` optional ones. The buffer keeps the
    // allocator's state alive until it is destroyed. Host-visible sub-allocations are persistently
    // mapped by the allocator; uploadHost/downloadHost use that mapping.
    static Result<GpuBuffer> createSuballocated(const VkContext& ctx,
                                                DeviceAllocator& allocator,
                                                VkDeviceSize size,
                                                VkBufferUsageFlags usage,
                                                VkMemoryPropertyFlags memProps,
                                                VkMemoryPropertyFlags preferredMemProps = 0);

    void destroy() noexcept;

    [[nodiscard]] VkBuffer handle() const noexcept { return buffer_; }
    [[nodiscard]] VkDeviceMemory memory() const noexcept { return memory_; }
    [[nodiscard]] VkDeviceSize memoryOffset() const noexcept { return memoryOffset_; }
    [[nodiscard]] bool isSuballocated() const noexcept { return subAllocation_ != nullptr; }
    [[nodiscard]] VkDeviceSize size() const noexcept { return size_; }
    [[nodiscard]] VkDeviceAddress deviceAddress() const noexcept { return deviceAddress_; }
    [[nodiscard]] bool valid() const noexcept { return buffer_ != VK_NULL_HANDLE; }
    [[nodiscard]] BufferSlice slice(VkDeviceSize off = 0, VkDeviceSize sz = VK_WHOLE_SIZE) const noexcept {
        return {buffer_, off, (sz == VK_WHOLE_SIZE) ? (size_ - off) : sz};
    }

    // Host-visible map/copy helpers
    Status uploadHost(const void* data, VkDeviceSize bytes, VkDeviceSize dstOffset = 0) const;
    Status downloadHost(void* dst, VkDeviceSize bytes, VkDeviceSize srcOffset = 0) const;

private:
    Status flushSubAllocation(bool doFlush) const; // flush (true) / invalidate (false), non-coherent only

    VkContext ctx_{};          // shared handle (v0.3): survives moves of the host VkContext
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    VkDeviceAddress deviceAddress_ = 0;
    bool hostCoherent_ = true;
    // v0.3 sub-allocation: offset in memory_, persistent mapping (host-visible only) and the lease
    // whose release returns the range to the DeviceAllocator.
    VkDeviceSize memoryOffset_ = 0;
    void* mapped_ = nullptr;
    std::shared_ptr<void> subAllocation_;
};

// One-shot synchronous command submission helper (for staging upload/download & tests)
Status submitOneShot(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                     const std::function<void(VkCommandBuffer)>& recordFn);

} // namespace cynnl::vk
