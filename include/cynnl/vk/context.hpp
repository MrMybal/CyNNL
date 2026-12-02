// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <volk.h>

#include <cstdint>
#include <string>

namespace cynnl::vk {

// Non-owning Vulkan context injected by the host application/engine.
// cynnl_vk NEVER creates or destroys VkInstance or VkDevice.
struct ExternalVkContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t computeQueueFamilyIndex = 0;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr; // Optional (auto-loaded via volk if null)
};

struct HardwareCapabilities {
    std::string deviceName;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t apiVersion = 0;
    float timestampPeriodNs = 1.0f;

    bool supportsFp16 = false;
    bool supportsDp4a = false;                // VK_KHR_shader_integer_dot_product
    bool supportsCoopMat = false;             // VK_KHR_cooperative_matrix
    bool supportsCoopVec = false;             // VK_NV_cooperative_vector
    bool supportsSubgroupSizeControl = false; // VK_EXT_subgroup_size_control
    bool supportsBufferDeviceAddress = false; // Vulkan 1.2 BDA (for GPU CoopVec layout conversion)
    bool supportsFloat32AtomicAdd = false;    // VK_EXT_shader_atomic_float (hardware float atomicAdd)

    uint32_t subgroupSize = 32;
    uint32_t minSubgroupSize = 32;
    uint32_t maxSubgroupSize = 32;

    // Dynamically queried via vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR (never hardcoded)
    uint32_t coopMatM = 0;
    uint32_t coopMatN = 0;
    uint32_t coopMatK = 0;
    bool coopMatSupportsFp32Accum = false;
    bool coopMatSupportsFp16Accum = false;
    bool canUseCoopMat16x16x16 = false;       // 16x16x16 + subgroupSize 32 native or controllable

    bool coopVecSupportsOptimalLayout = false;

    ExecutionBackend bestInferBackend = ExecutionBackend::GpuFp16;
    ExecutionBackend bestTrainBackend = ExecutionBackend::GpuFp16;
};

class VkContext {
public:
    static Result<VkContext> create(const ExternalVkContext& ext);

    [[nodiscard]] VkInstance instance() const noexcept { return ext_.instance; }
    [[nodiscard]] VkPhysicalDevice physicalDevice() const noexcept { return ext_.physicalDevice; }
    [[nodiscard]] VkDevice device() const noexcept { return ext_.device; }
    [[nodiscard]] uint32_t computeQueueFamilyIndex() const noexcept { return ext_.computeQueueFamilyIndex; }
    [[nodiscard]] const VolkDeviceTable& table() const noexcept { return table_; }
    [[nodiscard]] const HardwareCapabilities& capabilities() const noexcept { return caps_; }

    [[nodiscard]] Result<uint32_t> findMemoryType(uint32_t typeBits,
                                                  VkMemoryPropertyFlags required) const;

    // Vulkan 1.3 vkCmdPipelineBarrier2 helpers
    void barrierComputeToCompute(VkCommandBuffer cmd) const noexcept;
    void barrierComputeToIndirectAndCompute(VkCommandBuffer cmd) const noexcept;
    void barrierTransferToCompute(VkCommandBuffer cmd) const noexcept;
    void barrierComputeToTransfer(VkCommandBuffer cmd) const noexcept;

private:
    ExternalVkContext ext_{};
    VolkDeviceTable table_{};
    HardwareCapabilities caps_{};
    VkPhysicalDeviceMemoryProperties memProps_{};
};

} // namespace cynnl::vk
