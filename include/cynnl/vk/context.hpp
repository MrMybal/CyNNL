// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
// Third-party header: compiled without CyNNL's (or the host's) warnings.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <volk.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cynnl::vk {

class IShaderBinarySource; // shader_source.hpp

// Non-owning Vulkan context injected by the host application/engine.
// cynnl_vk NEVER creates or destroys VkInstance or VkDevice.
struct ExternalVkContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t computeQueueFamilyIndex = 0;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr; // Optional (auto-loaded via volk if null)

    // ---- v0.3: what the host REALLY enabled on `device` ----------------------------------
    // The feature chain exactly as passed to VkDeviceCreateInfo::pNext (VkPhysicalDeviceFeatures2,
    // VkPhysicalDeviceVulkan11/12/13Features, extension feature structs, in any order). Only read
    // during VkContext::create(). nullptr keeps the 0.2 behaviour (every SUPPORTED feature is
    // assumed enabled), which is wrong whenever the host enabled less than the device supports.
    const void* enabledFeatureChain = nullptr;
    // Device extensions enabled by the host. nullptr keeps the 0.2 behaviour (every supported
    // extension is assumed enabled).
    const char* const* enabledExtensionNames = nullptr;
    uint32_t enabledExtensionCount = 0;
    // Optional host pipeline cache used for every CyNNL compute pipeline (not owned).
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;

    // ---- v0.4 ----------------------------------------------------------------------------------
    // The host's Vulkan allocation callbacks, given to every vkCreate* / vkAllocateMemory and the
    // matching vkDestroy* / vkFreeMemory CyNNL calls (buffers, memory, pipelines, layouts,
    // descriptor pools, fences, command pools, query pools). nullptr: the driver's allocator.
    // Cyveyl: interop::VulkanDeviceInfo::allocationCallbacks. Not owned; must outlive every CyNNL
    // object of this context.
    const VkAllocationCallbacks* allocationCallbacks = nullptr;
    // Two paths, chosen at run time on what the device ENABLED (never on the vendor):
    // VK_NV_cooperative_vector when it is enabled, otherwise VK_KHR_cooperative_matrix when it is,
    // otherwise scalar FP16. These force the slower paths even when the device has the extension
    // (comparison, tests, a faulty driver). HardwareCapabilities and every VkNetwork then behave as
    // if the extension was not enabled.
    bool disableCooperativeVector = false;
    bool disableCooperativeMatrix = false;
    // SPIR-V of CyNNL's compute programs (shader_source.hpp). nullptr: the programs embedded in
    // cynnl_vk. Not owned; must outlive every CyNNL object of this context.
    const IShaderBinarySource* shaderSource = nullptr;
};

// Device memory CyNNL allocated through one VkContext (all its copies), v0.4.
struct DeviceMemoryStats {
    uint64_t allocatedBytes = 0;  // vkAllocateMemory bytes alive now
    uint64_t peakBytes = 0;       // highest allocatedBytes since the context was created
    uint32_t allocationCount = 0; // VkDeviceMemory objects alive now
};

// Device limits CyNNL validates dispatches and allocations against.
struct DeviceLimits {
    std::array<uint32_t, 3> maxComputeWorkGroupCount{65535u, 65535u, 65535u};
    std::array<uint32_t, 3> maxComputeWorkGroupSize{128u, 128u, 64u};
    uint32_t maxComputeWorkGroupInvocations = 128u;
    uint32_t maxComputeSharedMemorySize = 16384u;
    uint32_t maxPushConstantsSize = 128u;
    uint32_t maxStorageBufferRange = 1u << 27;
    uint32_t maxBoundDescriptorSets = 4u;
    uint32_t maxPerStageDescriptorStorageBuffers = 4u;
    uint32_t maxPushDescriptors = 0u;            // 0 when VK_KHR_push_descriptor is not enabled
    VkDeviceSize minStorageBufferOffsetAlignment = 256u;
    VkDeviceSize nonCoherentAtomSize = 256u;
    VkDeviceSize maxMemoryAllocationSize = 1ull << 30;
    uint32_t maxMemoryAllocationCount = 4096u;
};

// Capabilities are the INTERSECTION of what the device supports and what the host enabled
// (see ExternalVkContext::enabledFeatureChain / enabledExtensionNames).
struct HardwareCapabilities {
    std::string deviceName;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t apiVersion = 0;
    float timestampPeriodNs = 1.0f;

    bool supportsFp16 = false;                // shaderFloat16 + shaderInt16 (baseline of every MLP kernel)
    bool supportsStorageBuffer16Bit = false;  // storageBuffer16BitAccess + uniformAndStorageBuffer16BitAccess
    bool supportsVulkanMemoryModel = false;   // vulkanMemoryModel + vulkanMemoryModelDeviceScope
    bool supportsSynchronization2 = false;
    bool supportsDp4a = false;                // VK_KHR_shader_integer_dot_product
    bool supportsCoopMat = false;             // VK_KHR_cooperative_matrix (+16-bit storage + memory model)
    bool supportsCoopVec = false;             // VK_NV_cooperative_vector (+replicated composites)
    bool supportsSubgroupSizeControl = false; // VK_EXT_subgroup_size_control
    bool supportsComputeFullSubgroups = false;
    bool supportsSubgroupArithmetic = false;
    bool supportsBufferDeviceAddress = false; // Vulkan 1.2 BDA (for GPU CoopVec layout conversion)
    bool supportsInt64 = false;               // shaderInt64 (v0.4: shaders reading through device addresses)
    bool supportsStorageImageWriteWithoutFormat = false; // v0.4: VkNetwork::recordInferImages output images
    bool supportsFloat32AtomicAdd = false;    // VK_EXT_shader_atomic_float (hardware float atomicAdd)
    bool supportsPushDescriptor = false;      // VK_KHR_push_descriptor
    bool supportsReplicatedComposites = false;// VK_EXT_shader_replicated_composites
    bool enabledFeaturesKnown = false;        // true when the host passed enabledFeatureChain
    bool coopVecDisabledByHost = false;       // ExternalVkContext::disableCooperativeVector removed it
    bool coopMatDisabledByHost = false;       // ExternalVkContext::disableCooperativeMatrix removed it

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

    DeviceLimits limits{};

    ExecutionBackend bestInferBackend = ExecutionBackend::GpuFp16;
    ExecutionBackend bestTrainBackend = ExecutionBackend::GpuFp16;
};

// ---------------------------------------------------------------------------------------------
// Device requirements helper (v0.3): tells the host which extensions/features to enable on its
// VkDevice so that every CyNNL backend the device supports can be used. CyNNL still never creates
// the device; the host merges these into its own VkDeviceCreateInfo.
// ---------------------------------------------------------------------------------------------
struct DeviceRequirementsRequest {
    bool dp4a = true;
    bool coopMat = true;
    bool coopVec = true;
    bool floatAtomics = true;
    bool pushDescriptor = true;
    bool subgroupSizeControl = true;
    bool bufferDeviceAddress = true;
};

class DeviceRequirements {
public:
    DeviceRequirements();
    DeviceRequirements(const DeviceRequirements& other);
    DeviceRequirements& operator=(const DeviceRequirements& other);

    // Extension names to append to VkDeviceCreateInfo::ppEnabledExtensionNames (static strings).
    std::vector<const char*> extensions;
    // Baseline features CyNNL cannot run without that the device does NOT support (empty = usable).
    std::vector<std::string> missingRequired;

    VkPhysicalDeviceFeatures2 features2{};
    VkPhysicalDeviceVulkan11Features features11{};
    VkPhysicalDeviceVulkan12Features features12{};
    VkPhysicalDeviceVulkan13Features features13{};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMat{};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat{};
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicatedComposites{};
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    VkPhysicalDeviceCooperativeVectorFeaturesNV coopVec{};
#endif
    bool useCoopMat = false;
    bool useCoopVec = false;
    bool useFloatAtomics = false;

    [[nodiscard]] bool usable() const noexcept { return missingRequired.empty(); }

    // Links the feature structs (only the ones whose extension is used) and returns the head
    // (&features2) for VkDeviceCreateInfo::pNext; `next` is appended at the tail. Re-link after
    // copying the object. Pass the same pointer as ExternalVkContext::enabledFeatureChain.
    void* featureChain(void* next = nullptr) noexcept;
};

Result<DeviceRequirements> queryDeviceRequirements(VkInstance instance,
                                                   VkPhysicalDevice physicalDevice,
                                                   const DeviceRequirementsRequest& request = {},
                                                   PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr);

// Lightweight, copyable handle onto shared, immutable context state (v0.3). Every CyNNL object
// keeps its own copy, so moving or destroying the VkContext the host created first can no longer
// leave dangling pointers inside buffers/networks (the 0.2 `const VkContext*` pitfall).
class VkContext {
public:
    VkContext() = default;
    static Result<VkContext> create(const ExternalVkContext& ext);

    [[nodiscard]] bool valid() const noexcept { return s_ != nullptr; }
    [[nodiscard]] VkInstance instance() const noexcept { return s_->ext.instance; }
    [[nodiscard]] VkPhysicalDevice physicalDevice() const noexcept { return s_->ext.physicalDevice; }
    [[nodiscard]] VkDevice device() const noexcept { return s_->ext.device; }
    [[nodiscard]] uint32_t computeQueueFamilyIndex() const noexcept { return s_->ext.computeQueueFamilyIndex; }
    [[nodiscard]] VkPipelineCache pipelineCache() const noexcept { return s_->ext.pipelineCache; }
    // The host's allocation callbacks (ExternalVkContext::allocationCallbacks), or nullptr.
    [[nodiscard]] const VkAllocationCallbacks* allocationCallbacks() const noexcept {
        return s_->ext.allocationCallbacks;
    }
    [[nodiscard]] const IShaderBinarySource* shaderSource() const noexcept { return s_->ext.shaderSource; }
    // SPIR-V of a CyNNL program (shader_source.hpp): the host's source first, then the embedded
    // copy. Error when neither has it.
    [[nodiscard]] Result<std::span<const uint32_t>> programSpirv(std::string_view name) const;

    // Device memory CyNNL allocated on this context, readable at any time from any thread.
    [[nodiscard]] DeviceMemoryStats deviceMemoryStats() const noexcept;
    // Internal accounting, called by CyNNL's allocation helpers around vkAllocateMemory /
    // vkFreeMemory (GpuBuffer, StagingRing, DeviceAllocator).
    void noteDeviceMemoryAllocated(uint64_t bytes) const noexcept;
    void noteDeviceMemoryFreed(uint64_t bytes) const noexcept;
    [[nodiscard]] const VolkDeviceTable& table() const noexcept { return s_->table; }
    [[nodiscard]] const HardwareCapabilities& capabilities() const noexcept { return s_->caps; }
    [[nodiscard]] const DeviceLimits& limits() const noexcept { return s_->caps.limits; }

    [[nodiscard]] Result<uint32_t> findMemoryType(uint32_t typeBits,
                                                  VkMemoryPropertyFlags required) const;
    // Prefers a type that also has `preferred` flags (e.g. HOST_CACHED for readback).
    [[nodiscard]] Result<uint32_t> findMemoryType(uint32_t typeBits,
                                                  VkMemoryPropertyFlags required,
                                                  VkMemoryPropertyFlags preferred) const;
    [[nodiscard]] bool isHostCoherent(uint32_t memoryTypeIndex) const noexcept;

    // Vulkan 1.3 vkCmdPipelineBarrier2 helpers
    void barrierComputeToCompute(VkCommandBuffer cmd) const noexcept;
    void barrierComputeToIndirectAndCompute(VkCommandBuffer cmd) const noexcept;
    void barrierTransferToCompute(VkCommandBuffer cmd) const noexcept;
    void barrierComputeToTransfer(VkCommandBuffer cmd) const noexcept;
    // Any prior write (any stage) -> compute/transfer/indirect access. Entry barrier of record*.
    void barrierAllComputeTransfer(VkCommandBuffer cmd) const noexcept;
    // Compute/transfer writes -> host reads (before mapping a readback buffer after the fence).
    void barrierToHost(VkCommandBuffer cmd) const noexcept;
    // Host writes -> compute/transfer reads (host-written buffers used in this submission).
    void barrierHostToCompute(VkCommandBuffer cmd) const noexcept;
    // Generic helper.
    void memoryBarrier(VkCommandBuffer cmd,
                       VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                       VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) const noexcept;

private:
    struct State {
        ExternalVkContext ext{};
        VolkDeviceTable table{};
        HardwareCapabilities caps{};
        VkPhysicalDeviceMemoryProperties memProps{};
        mutable std::atomic<uint64_t> memAllocated{0};
        mutable std::atomic<uint64_t> memPeak{0};
        mutable std::atomic<uint32_t> memCount{0};
    };
    std::shared_ptr<State> s_;
};

} // namespace cynnl::vk
