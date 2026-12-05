// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/context.hpp"

#include "cynnl/vk/shader_source.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace cynnl::vk {

namespace {

// Flat view of every feature bit CyNNL cares about (supported OR enabled).
struct FeatureFlags {
    bool shaderInt16 = false;
    bool shaderInt64 = false;
    bool storageImageWriteWithoutFormat = false;
    bool shaderFloat16 = false;
    bool storageBuffer16Bit = false;
    bool uniformAndStorageBuffer16Bit = false;
    bool storageBuffer8Bit = false;
    bool shaderInt8 = false;
    bool bufferDeviceAddress = false;
    bool vulkanMemoryModel = false;
    bool vulkanMemoryModelDeviceScope = false;
    bool synchronization2 = false;
    bool shaderIntegerDotProduct = false;
    bool subgroupSizeControl = false;
    bool computeFullSubgroups = false;
    bool cooperativeMatrix = false;
    bool float32Atomics = false;
    bool float32AtomicAdd = false;
    bool cooperativeVector = false;
    bool replicatedComposites = false;
};

FeatureFlags intersect(const FeatureFlags& a, const FeatureFlags& b) {
    FeatureFlags r;
    r.shaderInt16 = a.shaderInt16 && b.shaderInt16;
    r.shaderInt64 = a.shaderInt64 && b.shaderInt64;
    r.storageImageWriteWithoutFormat = a.storageImageWriteWithoutFormat && b.storageImageWriteWithoutFormat;
    r.shaderFloat16 = a.shaderFloat16 && b.shaderFloat16;
    r.storageBuffer16Bit = a.storageBuffer16Bit && b.storageBuffer16Bit;
    r.uniformAndStorageBuffer16Bit = a.uniformAndStorageBuffer16Bit && b.uniformAndStorageBuffer16Bit;
    r.storageBuffer8Bit = a.storageBuffer8Bit && b.storageBuffer8Bit;
    r.shaderInt8 = a.shaderInt8 && b.shaderInt8;
    r.bufferDeviceAddress = a.bufferDeviceAddress && b.bufferDeviceAddress;
    r.vulkanMemoryModel = a.vulkanMemoryModel && b.vulkanMemoryModel;
    r.vulkanMemoryModelDeviceScope = a.vulkanMemoryModelDeviceScope && b.vulkanMemoryModelDeviceScope;
    r.synchronization2 = a.synchronization2 && b.synchronization2;
    r.shaderIntegerDotProduct = a.shaderIntegerDotProduct && b.shaderIntegerDotProduct;
    r.subgroupSizeControl = a.subgroupSizeControl && b.subgroupSizeControl;
    r.computeFullSubgroups = a.computeFullSubgroups && b.computeFullSubgroups;
    r.cooperativeMatrix = a.cooperativeMatrix && b.cooperativeMatrix;
    r.float32Atomics = a.float32Atomics && b.float32Atomics;
    r.float32AtomicAdd = a.float32AtomicAdd && b.float32AtomicAdd;
    r.cooperativeVector = a.cooperativeVector && b.cooperativeVector;
    r.replicatedComposites = a.replicatedComposites && b.replicatedComposites;
    return r;
}

// Walks a VkDeviceCreateInfo::pNext-style feature chain (read-only, any order, unknown sTypes ignored).
FeatureFlags parseFeatureChain(const void* chain) {
    FeatureFlags f;
    auto on = [](VkBool32 v) { return v == VK_TRUE; };
    for (auto* base = static_cast<const VkBaseInStructure*>(chain); base != nullptr; base = base->pNext) {
        switch (base->sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceFeatures2*>(base);
            f.shaderInt16 |= on(s->features.shaderInt16);
            f.shaderInt64 |= on(s->features.shaderInt64);
            f.storageImageWriteWithoutFormat |= on(s->features.shaderStorageImageWriteWithoutFormat);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceVulkan11Features*>(base);
            f.storageBuffer16Bit |= on(s->storageBuffer16BitAccess);
            f.uniformAndStorageBuffer16Bit |= on(s->uniformAndStorageBuffer16BitAccess);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDevice16BitStorageFeatures*>(base);
            f.storageBuffer16Bit |= on(s->storageBuffer16BitAccess);
            f.uniformAndStorageBuffer16Bit |= on(s->uniformAndStorageBuffer16BitAccess);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(base);
            f.shaderFloat16 |= on(s->shaderFloat16);
            f.shaderInt8 |= on(s->shaderInt8);
            f.storageBuffer8Bit |= on(s->storageBuffer8BitAccess);
            f.bufferDeviceAddress |= on(s->bufferDeviceAddress);
            f.vulkanMemoryModel |= on(s->vulkanMemoryModel);
            f.vulkanMemoryModelDeviceScope |= on(s->vulkanMemoryModelDeviceScope);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features*>(base);
            f.shaderFloat16 |= on(s->shaderFloat16);
            f.shaderInt8 |= on(s->shaderInt8);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDevice8BitStorageFeatures*>(base);
            f.storageBuffer8Bit |= on(s->storageBuffer8BitAccess);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceBufferDeviceAddressFeatures*>(base);
            f.bufferDeviceAddress |= on(s->bufferDeviceAddress);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceVulkanMemoryModelFeatures*>(base);
            f.vulkanMemoryModel |= on(s->vulkanMemoryModel);
            f.vulkanMemoryModelDeviceScope |= on(s->vulkanMemoryModelDeviceScope);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(base);
            f.synchronization2 |= on(s->synchronization2);
            f.shaderIntegerDotProduct |= on(s->shaderIntegerDotProduct);
            f.subgroupSizeControl |= on(s->subgroupSizeControl);
            f.computeFullSubgroups |= on(s->computeFullSubgroups);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceSynchronization2Features*>(base);
            f.synchronization2 |= on(s->synchronization2);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceShaderIntegerDotProductFeatures*>(base);
            f.shaderIntegerDotProduct |= on(s->shaderIntegerDotProduct);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(base);
            f.subgroupSizeControl |= on(s->subgroupSizeControl);
            f.computeFullSubgroups |= on(s->computeFullSubgroups);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(base);
            f.cooperativeMatrix |= on(s->cooperativeMatrix);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*>(base);
            f.float32Atomics |= on(s->shaderBufferFloat32Atomics);
            f.float32AtomicAdd |= on(s->shaderBufferFloat32AtomicAdd);
            break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT*>(base);
            f.replicatedComposites |= on(s->shaderReplicatedComposites);
            break;
        }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV: {
            auto* s = reinterpret_cast<const VkPhysicalDeviceCooperativeVectorFeaturesNV*>(base);
            f.cooperativeVector |= on(s->cooperativeVector);
            break;
        }
#endif
        default:
            break;
        }
    }
    return f;
}

struct SupportedInfo {
    std::vector<VkExtensionProperties> extensions;
    FeatureFlags features;

    [[nodiscard]] bool hasExt(const char* name) const {
        for (const auto& e : extensions) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    }
};

SupportedInfo querySupported(VkPhysicalDevice pd) {
    SupportedInfo info;
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, nullptr);
    info.extensions.resize(extCount);
    if (extCount > 0) {
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, info.extensions.data());
        info.extensions.resize(extCount);
    }

    const bool hasCoopMatExt = info.hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool hasAtomicFloatExt = info.hasExt(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    const bool hasReplExt = info.hasExt(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);

    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{};
    cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{};
    af.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT rc{};
    rc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    void** tail = &f13.pNext;
    if (hasCoopMatExt) { *tail = &cm; tail = &cm.pNext; }
    if (hasAtomicFloatExt) { *tail = &af; tail = &af.pNext; }
    if (hasReplExt) { *tail = &rc; tail = &rc.pNext; }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    VkPhysicalDeviceCooperativeVectorFeaturesNV cv{};
    cv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
    if (info.hasExt(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME)) { *tail = &cv; tail = &cv.pNext; }
#endif
    vkGetPhysicalDeviceFeatures2(pd, &f2);

    // The query chain has the same shape as an enable chain.
    info.features = parseFeatureChain(&f2);
    return info;
}

Status ensureVolk(VkInstance instance, PFN_vkGetInstanceProcAddr gipa) {
    if (gipa != nullptr) {
        volkInitializeCustom(gipa);
    } else if (volkGetInstanceVersion() == 0u) {
        if (volkInitialize() != VK_SUCCESS) {
            return Status::error(StatusCode::Unsupported, "volkInitialize failed");
        }
    }
    volkLoadInstanceOnly(instance);
    return Status::success();
}

} // namespace

// ---------------------------------------------------------------------------------------------
// DeviceRequirements
// ---------------------------------------------------------------------------------------------
DeviceRequirements::DeviceRequirements() {
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    coopMat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    atomicFloat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    replicatedComposites.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    coopVec.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
#endif
    (void)featureChain(nullptr);
}

DeviceRequirements::DeviceRequirements(const DeviceRequirements& other) {
    *this = other;
}

DeviceRequirements& DeviceRequirements::operator=(const DeviceRequirements& other) {
    if (this == &other) return *this;
    extensions = other.extensions;
    missingRequired = other.missingRequired;
    features2 = other.features2;
    features11 = other.features11;
    features12 = other.features12;
    features13 = other.features13;
    coopMat = other.coopMat;
    atomicFloat = other.atomicFloat;
    replicatedComposites = other.replicatedComposites;
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    coopVec = other.coopVec;
#endif
    useCoopMat = other.useCoopMat;
    useCoopVec = other.useCoopVec;
    useFloatAtomics = other.useFloatAtomics;
    (void)featureChain(nullptr); // never keep pointers into `other`
    return *this;
}

void* DeviceRequirements::featureChain(void* next) noexcept {
    features2.pNext = &features11;
    features11.pNext = &features12;
    features12.pNext = &features13;
    void** tail = &features13.pNext;
    if (useCoopMat) { *tail = &coopMat; tail = &coopMat.pNext; }
    if (useFloatAtomics) { *tail = &atomicFloat; tail = &atomicFloat.pNext; }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    if (useCoopVec) {
        *tail = &replicatedComposites; tail = &replicatedComposites.pNext;
        *tail = &coopVec; tail = &coopVec.pNext;
    }
#endif
    *tail = next;
    return &features2;
}

Result<DeviceRequirements> queryDeviceRequirements(VkInstance instance,
                                                   VkPhysicalDevice physicalDevice,
                                                   const DeviceRequirementsRequest& request,
                                                   PFN_vkGetInstanceProcAddr getInstanceProcAddr) {
    if (instance == VK_NULL_HANDLE || physicalDevice == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "queryDeviceRequirements: null instance/physicalDevice");
    }
    if (auto st = ensureVolk(instance, getInstanceProcAddr); !st.ok()) {
        return st;
    }

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physicalDevice, &props);

    const SupportedInfo sup = querySupported(physicalDevice);
    const FeatureFlags& s = sup.features;

    DeviceRequirements req;
    auto b = [](bool v) -> VkBool32 { return v ? VK_TRUE : VK_FALSE; };

    if (props.apiVersion < VK_API_VERSION_1_3) req.missingRequired.emplace_back("Vulkan 1.3");
    if (!s.synchronization2) req.missingRequired.emplace_back("synchronization2");
    if (!s.shaderFloat16) req.missingRequired.emplace_back("shaderFloat16");
    if (!s.shaderInt16) req.missingRequired.emplace_back("shaderInt16");

    // Baseline (every MLP kernel)
    req.features2.features.shaderInt16 = b(s.shaderInt16);
    req.features12.shaderFloat16 = b(s.shaderFloat16);
    req.features13.synchronization2 = b(s.synchronization2);
    // 16-bit storage + memory model: required by CoopMat/CoopVec kernels, harmless otherwise.
    req.features11.storageBuffer16BitAccess = b(s.storageBuffer16Bit);
    req.features11.uniformAndStorageBuffer16BitAccess = b(s.uniformAndStorageBuffer16Bit);
    req.features12.vulkanMemoryModel = b(s.vulkanMemoryModel);
    req.features12.vulkanMemoryModelDeviceScope = b(s.vulkanMemoryModelDeviceScope);
    req.features12.shaderInt8 = b(s.shaderInt8);
    req.features12.storageBuffer8BitAccess = b(s.storageBuffer8Bit);

    if (request.bufferDeviceAddress) {
        req.features12.bufferDeviceAddress = b(s.bufferDeviceAddress);
        // v0.4: shaders reach buffers through 64-bit addresses (CynnlBytesAt, CynnlInlineAddresses).
        req.features2.features.shaderInt64 = b(s.shaderInt64);
    }
    // v0.4: VkNetwork::recordInferImages writes its output image without a declared format.
    req.features2.features.shaderStorageImageWriteWithoutFormat = b(s.storageImageWriteWithoutFormat);
    if (request.dp4a) req.features13.shaderIntegerDotProduct = b(s.shaderIntegerDotProduct);
    if (request.subgroupSizeControl) {
        req.features13.subgroupSizeControl = b(s.subgroupSizeControl);
        req.features13.computeFullSubgroups = b(s.computeFullSubgroups);
    }

    if (request.coopMat && s.cooperativeMatrix && sup.hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
        s.storageBuffer16Bit && s.uniformAndStorageBuffer16Bit && s.vulkanMemoryModel &&
        s.vulkanMemoryModelDeviceScope) {
        req.useCoopMat = true;
        req.coopMat.cooperativeMatrix = VK_TRUE;
        req.extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    if (request.floatAtomics && s.float32AtomicAdd && sup.hasExt(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
        req.useFloatAtomics = true;
        req.atomicFloat.shaderBufferFloat32Atomics = b(s.float32Atomics);
        req.atomicFloat.shaderBufferFloat32AtomicAdd = VK_TRUE;
        req.extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    if (request.coopVec && s.cooperativeVector && sup.hasExt(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME) &&
        s.replicatedComposites && sup.hasExt(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME) &&
        s.vulkanMemoryModel) {
        req.useCoopVec = true;
        req.coopVec.cooperativeVector = VK_TRUE;
        req.replicatedComposites.shaderReplicatedComposites = VK_TRUE;
        req.extensions.push_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
        req.extensions.push_back(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
    }
#endif
    if (request.pushDescriptor && sup.hasExt(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
        req.extensions.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    }
    (void)req.featureChain(nullptr);
    return req;
}

// ---------------------------------------------------------------------------------------------
// VkContext
// ---------------------------------------------------------------------------------------------
Result<VkContext> VkContext::create(const ExternalVkContext& ext) {
    if (ext.instance == VK_NULL_HANDLE || ext.physicalDevice == VK_NULL_HANDLE ||
        ext.device == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument,
                             "ExternalVkContext requires valid instance, physicalDevice, and device");
    }
    if (ext.enabledExtensionCount > 0 && ext.enabledExtensionNames == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "ExternalVkContext: enabledExtensionCount > 0 but enabledExtensionNames is null");
    }

    if (auto st = ensureVolk(ext.instance, ext.getInstanceProcAddr); !st.ok()) {
        return st;
    }

    VkContext ctx;
    ctx.s_ = std::make_shared<State>();
    State& st = *ctx.s_;
    st.ext = ext;
    st.ext.enabledFeatureChain = nullptr; // only valid during create()
    st.ext.enabledExtensionNames = nullptr;
    st.ext.enabledExtensionCount = 0;
    volkLoadDeviceTable(&st.table, ext.device);

    VkPhysicalDeviceProperties baseProps{};
    vkGetPhysicalDeviceProperties(ext.physicalDevice, &baseProps);
    vkGetPhysicalDeviceMemoryProperties(ext.physicalDevice, &st.memProps);

    auto& caps = st.caps;
    caps.deviceName = baseProps.deviceName;
    caps.vendorId = baseProps.vendorID;
    caps.deviceId = baseProps.deviceID;
    caps.apiVersion = baseProps.apiVersion;
    caps.timestampPeriodNs = baseProps.limits.timestampPeriod;

    if (caps.apiVersion < VK_API_VERSION_1_3) {
        return Status::error(StatusCode::Unsupported,
                             "CyNNL requires Vulkan 1.3+ (device reports older API version)");
    }

    // ---- Supported vs enabled (features + extensions) ---------------------------------------
    const SupportedInfo sup = querySupported(ext.physicalDevice);
    caps.enabledFeaturesKnown = (ext.enabledFeatureChain != nullptr);
    const FeatureFlags f = caps.enabledFeaturesKnown
        ? intersect(sup.features, parseFeatureChain(ext.enabledFeatureChain))
        : sup.features;

    auto extEnabled = [&](const char* name) {
        if (!sup.hasExt(name)) return false;
        if (ext.enabledExtensionNames == nullptr) return true; // legacy 0.2: assume enabled
        for (uint32_t i = 0; i < ext.enabledExtensionCount; ++i) {
            if (ext.enabledExtensionNames[i] != nullptr && std::strcmp(ext.enabledExtensionNames[i], name) == 0) {
                return true;
            }
        }
        return false;
    };

    const bool coopMatExt = extEnabled(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool atomicFloatExt = extEnabled(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    const bool replExt = extEnabled(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
    const bool pushDescExt = extEnabled(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) &&
                             st.table.vkCmdPushDescriptorSetKHR != nullptr;
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    const bool coopVecExt = extEnabled(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
#else
    const bool coopVecExt = false;
#endif

    // ---- Properties & limits -----------------------------------------------------------------
    VkPhysicalDeviceSubgroupProperties sgProps{};
    sgProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceVulkan11Properties props11{};
    props11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    VkPhysicalDeviceVulkan13Properties props13{};
    props13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDevicePushDescriptorPropertiesKHR pushProps{};
    pushProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sgProps;
    sgProps.pNext = &props11;
    props11.pNext = &props13;
    if (sup.hasExt(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
        props13.pNext = &pushProps;
    }
    vkGetPhysicalDeviceProperties2(ext.physicalDevice, &props2);

    caps.subgroupSize = sgProps.subgroupSize;
    caps.minSubgroupSize = props13.minSubgroupSize;
    caps.maxSubgroupSize = props13.maxSubgroupSize;
    caps.supportsSubgroupArithmetic =
        (sgProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
        (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u;

    const auto& L = baseProps.limits;
    auto& lim = caps.limits;
    for (size_t i = 0; i < 3; ++i) {
        lim.maxComputeWorkGroupCount[i] = L.maxComputeWorkGroupCount[i];
        lim.maxComputeWorkGroupSize[i] = L.maxComputeWorkGroupSize[i];
    }
    lim.maxComputeWorkGroupInvocations = L.maxComputeWorkGroupInvocations;
    lim.maxComputeSharedMemorySize = L.maxComputeSharedMemorySize;
    lim.maxPushConstantsSize = L.maxPushConstantsSize;
    lim.maxStorageBufferRange = L.maxStorageBufferRange;
    lim.maxBoundDescriptorSets = L.maxBoundDescriptorSets;
    lim.maxPerStageDescriptorStorageBuffers = L.maxPerStageDescriptorStorageBuffers;
    lim.minStorageBufferOffsetAlignment = std::max<VkDeviceSize>(1, L.minStorageBufferOffsetAlignment);
    lim.nonCoherentAtomSize = std::max<VkDeviceSize>(1, L.nonCoherentAtomSize);
    lim.maxMemoryAllocationSize = props11.maxMemoryAllocationSize;
    lim.maxMemoryAllocationCount = L.maxMemoryAllocationCount;
    lim.maxPushDescriptors = pushDescExt ? pushProps.maxPushDescriptors : 0u;

    // ---- Capabilities = supported AND enabled -----------------------------------------------
    caps.supportsSynchronization2 = f.synchronization2;
    if (!caps.supportsSynchronization2) {
        return Status::error(StatusCode::Unsupported,
                             "CyNNL requires the Vulkan 1.3 'synchronization2' feature to be enabled on the VkDevice");
    }
    caps.supportsFp16 = f.shaderFloat16 && f.shaderInt16;
    caps.supportsStorageBuffer16Bit = f.storageBuffer16Bit && f.uniformAndStorageBuffer16Bit;
    caps.supportsVulkanMemoryModel = f.vulkanMemoryModel && f.vulkanMemoryModelDeviceScope;
    caps.supportsSubgroupSizeControl = f.subgroupSizeControl;
    caps.supportsComputeFullSubgroups = f.computeFullSubgroups;
    caps.supportsBufferDeviceAddress = f.bufferDeviceAddress;
    caps.supportsInt64 = f.shaderInt64;
    caps.supportsStorageImageWriteWithoutFormat = f.storageImageWriteWithoutFormat;
    caps.supportsFloat32AtomicAdd = atomicFloatExt && f.float32AtomicAdd;
    caps.supportsDp4a = caps.supportsFp16 && f.shaderIntegerDotProduct &&
                        (props13.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);
    caps.supportsPushDescriptor = pushDescExt && lim.maxPushDescriptors >= 16u;
    caps.supportsReplicatedComposites = replExt && f.replicatedComposites;

    // Dynamically inspect VK_KHR_cooperative_matrix properties (never hardcoded)
    const bool coopMatUsable = coopMatExt && f.cooperativeMatrix && caps.supportsFp16 &&
                               caps.supportsStorageBuffer16Bit && caps.supportsVulkanMemoryModel &&
                               caps.supportsSubgroupArithmetic &&
                               vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR != nullptr;
    caps.coopMatDisabledByHost = coopMatUsable && ext.disableCooperativeMatrix;
    if (coopMatUsable && !ext.disableCooperativeMatrix) {
        uint32_t propCount = 0;
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(ext.physicalDevice, &propCount, nullptr);
        if (propCount > 0) {
            VkCooperativeMatrixPropertiesKHR cmPropsInit{};
            cmPropsInit.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            std::vector<VkCooperativeMatrixPropertiesKHR> cmProps(propCount, cmPropsInit);
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(ext.physicalDevice, &propCount, cmProps.data());

            auto fp16AB = [](const VkCooperativeMatrixPropertiesKHR& p) {
                return p.scope == VK_SCOPE_SUBGROUP_KHR && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR;
            };
            for (const auto& p : cmProps) {
                if (!fp16AB(p)) continue;
                if (p.CType != VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType != VK_COMPONENT_TYPE_FLOAT32_KHR) continue;
                const bool is16 = (p.MSize == 16u && p.NSize == 16u && p.KSize == 16u);
                if (!caps.supportsCoopMat || (is16 && caps.coopMatM != 16u)) {
                    caps.supportsCoopMat = true;
                    caps.coopMatM = p.MSize;
                    caps.coopMatN = p.NSize;
                    caps.coopMatK = p.KSize;
                }
            }
            for (const auto& p : cmProps) {
                if (!fp16AB(p)) continue;
                if (p.MSize != caps.coopMatM || p.NSize != caps.coopMatN || p.KSize != caps.coopMatK) continue;
                if (p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                    caps.coopMatSupportsFp32Accum = true;
                }
                if (p.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
                    caps.coopMatSupportsFp16Accum = true;
                }
            }
        }
    }

    const bool canRunWave32 = (caps.subgroupSize == 32u) ||
        (caps.supportsSubgroupSizeControl && caps.supportsComputeFullSubgroups &&
         caps.minSubgroupSize <= 32u && caps.maxSubgroupSize >= 32u);
    caps.canUseCoopMat16x16x16 = caps.supportsCoopMat &&
        (caps.coopMatM == 16u && caps.coopMatN == 16u && caps.coopMatK == 16u) &&
        caps.coopMatSupportsFp16Accum && canRunWave32; // infer/fwd/dX kernels accumulate in FP16

    const bool coopVecUsable = coopVecExt && f.cooperativeVector && caps.supportsReplicatedComposites &&
                               caps.supportsFp16 && f.vulkanMemoryModel;
    caps.coopVecDisabledByHost = coopVecUsable && ext.disableCooperativeVector;
    if (coopVecUsable && !ext.disableCooperativeVector) {
        caps.supportsCoopVec = true;
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        caps.coopVecSupportsOptimalLayout =
            (st.table.vkConvertCooperativeVectorMatrixNV != nullptr) &&
            (st.table.vkCmdConvertCooperativeVectorMatrixNV != nullptr) &&
            caps.supportsBufferDeviceAddress;
#endif
    }

    // Default backend recommendations (only among usable backends)
    if (caps.supportsFp16 && caps.supportsCoopVec) {
        caps.bestInferBackend = ExecutionBackend::GpuCoopVec;
    } else if (caps.supportsFp16 && caps.canUseCoopMat16x16x16) {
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

Result<std::span<const uint32_t>> VkContext::programSpirv(std::string_view name) const {
    if (s_->ext.shaderSource != nullptr) {
        const std::span<const uint32_t> words = s_->ext.shaderSource->spirv(name);
        if (!words.empty()) {
            if (Status st = validateSpirv(words, name); !st.ok()) {
                return st;
            }
            return words;
        }
    }
    const std::span<const uint32_t> embedded = embeddedSpirv(name);
    if (!embedded.empty()) {
        return embedded;
    }
    return Status::error(StatusCode::Unsupported,
                         "no SPIR-V for CyNNL program '" + std::string(name) +
                             (hasEmbeddedSpirv() ? "' (unknown program)"
                                                 : "': cynnl_vk embeds none, give it in ExternalVkContext::shaderSource"));
}

DeviceMemoryStats VkContext::deviceMemoryStats() const noexcept {
    DeviceMemoryStats stats;
    if (s_) {
        stats.allocatedBytes = s_->memAllocated.load(std::memory_order_relaxed);
        stats.peakBytes = s_->memPeak.load(std::memory_order_relaxed);
        stats.allocationCount = s_->memCount.load(std::memory_order_relaxed);
    }
    return stats;
}

void VkContext::noteDeviceMemoryAllocated(uint64_t bytes) const noexcept {
    if (!s_) return;
    const uint64_t now = s_->memAllocated.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    s_->memCount.fetch_add(1u, std::memory_order_relaxed);
    uint64_t peak = s_->memPeak.load(std::memory_order_relaxed);
    while (now > peak && !s_->memPeak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
}

void VkContext::noteDeviceMemoryFreed(uint64_t bytes) const noexcept {
    if (!s_) return;
    s_->memAllocated.fetch_sub(bytes, std::memory_order_relaxed);
    s_->memCount.fetch_sub(1u, std::memory_order_relaxed);
}

Result<uint32_t> VkContext::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required) const {
    for (uint32_t i = 0; i < s_->memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) != 0u &&
            (s_->memProps.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return Status::error(StatusCode::Unsupported, "No matching Vulkan memory type found");
}

Result<uint32_t> VkContext::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required,
                                           VkMemoryPropertyFlags preferred) const {
    const VkMemoryPropertyFlags both = required | preferred;
    for (uint32_t i = 0; i < s_->memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) != 0u && (s_->memProps.memoryTypes[i].propertyFlags & both) == both) {
            return i;
        }
    }
    return findMemoryType(typeBits, required);
}

bool VkContext::isHostCoherent(uint32_t memoryTypeIndex) const noexcept {
    return memoryTypeIndex < s_->memProps.memoryTypeCount &&
           (s_->memProps.memoryTypes[memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;
}

void VkContext::memoryBarrier(VkCommandBuffer cmd,
                              VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                              VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) const noexcept {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = srcStage;
    mb.srcAccessMask = srcAccess;
    mb.dstStageMask = dstStage;
    mb.dstAccessMask = dstAccess;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    s_->table.vkCmdPipelineBarrier2(cmd, &dep);
}

void VkContext::barrierComputeToCompute(VkCommandBuffer cmd) const noexcept {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void VkContext::barrierComputeToIndirectAndCompute(VkCommandBuffer cmd) const noexcept {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                      VK_ACCESS_2_SHADER_WRITE_BIT);
}

void VkContext::barrierTransferToCompute(VkCommandBuffer cmd) const noexcept {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void VkContext::barrierComputeToTransfer(VkCommandBuffer cmd) const noexcept {
    // Also orders prior shader READS before transfer writes (WAR, e.g. vkCmdFillBuffer of a
    // buffer the previous dispatch read). Execution dependency alone covers WAR; the read bit is
    // harmless and documents intent.
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

void VkContext::barrierAllComputeTransfer(VkCommandBuffer cmd) const noexcept {
    // Source = every prior command (host graphics/compute/transfer writes of the inputs, and the
    // previous CyNNL record* reading/writing the shared scratch buffers: covers RAW, WAR, WAW).
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                      VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

void VkContext::barrierToHost(VkCommandBuffer cmd) const noexcept {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

void VkContext::barrierHostToCompute(VkCommandBuffer cmd) const noexcept {
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
}

} // namespace cynnl::vk
