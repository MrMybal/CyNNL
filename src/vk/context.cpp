// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/context.hpp"

#include <cstring>
#include <vector>

namespace cynnl::vk {

Result<VkContext> VkContext::create(const ExternalVkContext& ext) {
    if (ext.instance == VK_NULL_HANDLE || ext.physicalDevice == VK_NULL_HANDLE ||
        ext.device == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument,
                             "ExternalVkContext requires valid instance, physicalDevice, and device");
    }

    if (ext.getInstanceProcAddr != nullptr) {
        volkInitializeCustom(ext.getInstanceProcAddr);
    } else if (volkGetInstanceVersion() == 0u) {
        if (volkInitialize() != VK_SUCCESS) {
            return Status::error(StatusCode::Unsupported, "volkInitialize failed");
        }
    }

    volkLoadInstanceOnly(ext.instance);

    VkContext ctx;
    ctx.ext_ = ext;
    volkLoadDeviceTable(&ctx.table_, ext.device);

    // Basic device properties & memory properties
    VkPhysicalDeviceProperties baseProps{};
    vkGetPhysicalDeviceProperties(ext.physicalDevice, &baseProps);
    vkGetPhysicalDeviceMemoryProperties(ext.physicalDevice, &ctx.memProps_);

    auto& caps = ctx.caps_;
    caps.deviceName = baseProps.deviceName;
    caps.vendorId = baseProps.vendorID;
    caps.deviceId = baseProps.deviceID;
    caps.apiVersion = baseProps.apiVersion;
    caps.timestampPeriodNs = baseProps.limits.timestampPeriod;

    if (caps.apiVersion < VK_API_VERSION_1_3) {
        return Status::error(StatusCode::Unsupported,
                             "CyNNL requires Vulkan 1.3+ (device reports older API version)");
    }

    // Enumerate supported device extensions
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(ext.physicalDevice, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    if (extCount > 0) {
        vkEnumerateDeviceExtensionProperties(ext.physicalDevice, nullptr, &extCount, exts.data());
    }
    auto hasExt = [&](const char* name) {
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, name) == 0) {
                return true;
            }
        }
        return false;
    };

    const bool hasCoopMatExt = hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool hasCoopVecExt = hasExt(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
    const bool hasAtomicFloatExt = hasExt(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);

    // Query Vulkan 1.3 + subgroup + DP4a properties
    VkPhysicalDeviceSubgroupProperties sgProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties props13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &sgProps;
    sgProps.pNext = &props13;

#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    VkPhysicalDeviceCooperativeVectorPropertiesNV cvProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV};
    if (hasCoopVecExt) {
        props13.pNext = &cvProps;
    }
#endif

    vkGetPhysicalDeviceProperties2(ext.physicalDevice, &props2);

    caps.subgroupSize = sgProps.subgroupSize;
    caps.minSubgroupSize = props13.minSubgroupSize;
    caps.maxSubgroupSize = props13.maxSubgroupSize;

    // Query features
    VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT afFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    VkPhysicalDeviceCooperativeVectorFeaturesNV cvFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
#endif

    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &feat12;
    feat12.pNext = &feat13;
    void** tail = &feat13.pNext;
    if (hasCoopMatExt) {
        *tail = &cmFeat;
        tail = &cmFeat.pNext;
    }
    if (hasAtomicFloatExt) {
        *tail = &afFeat;
        tail = &afFeat.pNext;
    }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    if (hasCoopVecExt) {
        *tail = &cvFeat;
        tail = &cvFeat.pNext;
    }
#endif

    vkGetPhysicalDeviceFeatures2(ext.physicalDevice, &feat2);

    caps.supportsFp16 = true; // Universal FP16 emulation/unpack works on every Vulkan 1.3 device
    caps.supportsSubgroupSizeControl = (feat13.subgroupSizeControl == VK_TRUE);
    caps.supportsBufferDeviceAddress = (feat12.bufferDeviceAddress == VK_TRUE);
    caps.supportsFloat32AtomicAdd = hasAtomicFloatExt && (afFeat.shaderBufferFloat32AtomicAdd == VK_TRUE);
    caps.supportsDp4a = (feat13.shaderIntegerDotProduct == VK_TRUE) &&
                        (props13.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);

    // Dynamically inspect VK_KHR_cooperative_matrix properties (never hardcoded)
    if (hasCoopMatExt && cmFeat.cooperativeMatrix == VK_TRUE &&
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR != nullptr) {
        uint32_t propCount = 0;
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(ext.physicalDevice, &propCount, nullptr);
        if (propCount > 0) {
            std::vector<VkCooperativeMatrixPropertiesKHR> cmProps(
                propCount, VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(ext.physicalDevice, &propCount, cmProps.data());

            for (const auto& p : cmProps) {
                if (p.scope != VK_SCOPE_SUBGROUP_KHR) continue;
                if (p.AType != VK_COMPONENT_TYPE_FLOAT16_KHR || p.BType != VK_COMPONENT_TYPE_FLOAT16_KHR) continue;
                if (p.CType != VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType != VK_COMPONENT_TYPE_FLOAT32_KHR) continue;

                const bool is16 = (p.MSize == 16u && p.NSize == 16u && p.KSize == 16u);
                if (!caps.supportsCoopMat || (is16 && (caps.coopMatM != 16u || p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR))) {
                    caps.supportsCoopMat = true;
                    caps.coopMatM = p.MSize;
                    caps.coopMatN = p.NSize;
                    caps.coopMatK = p.KSize;
                }
                if (p.MSize == caps.coopMatM && p.NSize == caps.coopMatN && p.KSize == caps.coopMatK) {
                    if (p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                        caps.coopMatSupportsFp32Accum = true;
                    }
                    if (p.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
                        caps.coopMatSupportsFp16Accum = true;
                    }
                }
            }
        }
    }

    const bool canRunWave32 = (caps.subgroupSize == 32u) ||
        (caps.supportsSubgroupSizeControl && caps.minSubgroupSize <= 32u && caps.maxSubgroupSize >= 32u);
    caps.canUseCoopMat16x16x16 = caps.supportsCoopMat &&
        (caps.coopMatM == 16u && caps.coopMatN == 16u && caps.coopMatK == 16u) &&
        canRunWave32;

#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    if (hasCoopVecExt && cvFeat.cooperativeVector == VK_TRUE) {
        caps.supportsCoopVec = true;
        caps.coopVecSupportsOptimalLayout =
            (ctx.table_.vkConvertCooperativeVectorMatrixNV != nullptr) &&
            (ctx.table_.vkCmdConvertCooperativeVectorMatrixNV != nullptr) &&
            caps.supportsBufferDeviceAddress;
    }
#endif

    // Default backend recommendations
    if (caps.supportsCoopVec) {
        caps.bestInferBackend = ExecutionBackend::GpuCoopVec;
    } else if (caps.canUseCoopMat16x16x16) {
        caps.bestInferBackend = ExecutionBackend::GpuCoopMat;
    } else if (caps.supportsDp4a) {
        caps.bestInferBackend = ExecutionBackend::GpuDp4a;
    } else {
        caps.bestInferBackend = ExecutionBackend::GpuFp16;
    }

    caps.bestTrainBackend = (caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp32Accum)
        ? ExecutionBackend::GpuCoopMat
        : ExecutionBackend::GpuFp16;

    return ctx;
}

Result<uint32_t> VkContext::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required) const {
    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) != 0u &&
            (memProps_.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return Status::error(StatusCode::Unsupported, "No matching Vulkan memory type found");
}

void VkContext::barrierComputeToCompute(VkCommandBuffer cmd) const noexcept {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    table_.vkCmdPipelineBarrier2(cmd, &dep);
}

void VkContext::barrierComputeToIndirectAndCompute(VkCommandBuffer cmd) const noexcept {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    table_.vkCmdPipelineBarrier2(cmd, &dep);
}

void VkContext::barrierTransferToCompute(VkCommandBuffer cmd) const noexcept {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    table_.vkCmdPipelineBarrier2(cmd, &dep);
}

void VkContext::barrierComputeToTransfer(VkCommandBuffer cmd) const noexcept {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    table_.vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace cynnl::vk
