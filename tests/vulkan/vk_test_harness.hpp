// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <memory>
#include <string>

namespace cynnl::vk::test {

// Host-side Vulkan 1.3 fixture that OWNS VkInstance & VkDevice and injects a
// non-owning ExternalVkContext into cynnl::vk::VkContext (verifying non-ownership).
class VkTestHarness {
public:
    VkTestHarness() = default;
    ~VkTestHarness();

    VkTestHarness(const VkTestHarness&) = delete;
    VkTestHarness& operator=(const VkTestHarness&) = delete;

    static VkTestHarness& shared();

    bool init(std::string* outError = nullptr);
    void shutdown() noexcept;

    [[nodiscard]] bool ok() const noexcept { return initialized_; }
    [[nodiscard]] const VkContext& ctx() const noexcept { return *cynnlCtx_; }
    [[nodiscard]] VkQueue queue() const noexcept { return computeQueue_; }
    [[nodiscard]] VkCommandPool commandPool() const noexcept { return cmdPool_; }
    [[nodiscard]] const std::string& initError() const noexcept { return initError_; }

    // Helper: create host-visible storage buffer initialized with vector data
    template <typename T>
    GpuBuffer makeHostStorageBuffer(const std::vector<T>& data,
                                    VkBufferUsageFlags extraUsage = 0) const {
        const VkDeviceSize bytes = std::max<VkDeviceSize>(16, data.size() * sizeof(T));
        auto res = GpuBuffer::create(
            *cynnlCtx_, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | extraUsage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res.ok()) {
            return {};
        }
        auto buf = std::move(res.value());
        if (!data.empty()) {
            (void)buf.uploadHost(data.data(), data.size() * sizeof(T));
        }
        return buf;
    }

    GpuBuffer makeEmptyHostStorageBuffer(VkDeviceSize bytes) const {
        auto res = GpuBuffer::create(
            *cynnlCtx_, std::max<VkDeviceSize>(16, bytes),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        return res.ok() ? std::move(res.value()) : GpuBuffer{};
    }

private:
    bool initialized_ = false;
    std::string initError_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t computeQueueFamily_ = 0;
    VkQueue computeQueue_ = VK_NULL_HANDLE;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    std::unique_ptr<VkContext> cynnlCtx_;
};

} // namespace cynnl::vk::test
