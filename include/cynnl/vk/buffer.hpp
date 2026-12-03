// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <functional>
#include <span>

namespace cynnl::vk {

struct BufferSlice {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;

    [[nodiscard]] bool valid() const noexcept { return buffer != VK_NULL_HANDLE && size > 0; }
};

// Lightweight RAII Vulkan buffer allocated on an externally owned VkDevice.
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

    void destroy() noexcept;

    [[nodiscard]] VkBuffer handle() const noexcept { return buffer_; }
    [[nodiscard]] VkDeviceMemory memory() const noexcept { return memory_; }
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
    VkContext ctx_{};          // shared handle (v0.3): survives moves of the host VkContext
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    VkDeviceAddress deviceAddress_ = 0;
    bool hostCoherent_ = true;
};

// One-shot synchronous command submission helper (for staging upload/download & tests)
Status submitOneShot(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                     const std::function<void(VkCommandBuffer)>& recordFn);

} // namespace cynnl::vk
