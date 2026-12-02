// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "vk_test_harness.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace cynnl::vk::test {

VkTestHarness::~VkTestHarness() {
    shutdown();
}

VkTestHarness& VkTestHarness::shared() {
    static VkTestHarness instance;
    static bool attempted = false;
    if (!attempted) {
        attempted = true;
        std::string err;
        if (!instance.init(&err)) {
            instance.initError_ = err;
        }
    }
    return instance;
}

bool VkTestHarness::init(std::string* outError) {
    shutdown();

    if (volkInitialize() != VK_SUCCESS) {
        if (outError) *outError = "volkInitialize failed (no Vulkan loader available)";
        return false;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "cynnl-tests-vulkan";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        if (outError) *outError = "vkCreateInstance failed";
        return false;
    }
    volkLoadInstance(instance_);

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance_, &devCount, nullptr);
    if (devCount == 0) {
        if (outError) *outError = "No Vulkan physical devices found";
        shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> devices(devCount);
    vkEnumeratePhysicalDevices(instance_, &devCount, devices.data());

    const char* filterEnv = std::getenv("CYNNL_VK_DEVICE");
    int bestScore = -1;

    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) {
            continue;
        }

        if (filterEnv != nullptr && filterEnv[0] != '\0') {
            std::string dname = props.deviceName;
            std::string filt = filterEnv;
            for (char& c : dname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            for (char& c : filt) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (dname.find(filt) == std::string::npos) {
                continue;
            }
        }

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qProps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qProps.data());

        uint32_t qFam = UINT32_MAX;
        for (uint32_t i = 0; i < qCount; ++i) {
            if ((qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
                qFam = i;
                break;
            }
        }
        if (qFam == UINT32_MAX) continue;

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 60;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 20;

        if (score > bestScore) {
            bestScore = score;
            physicalDevice_ = pd;
            computeQueueFamily_ = qFam;
        }
    }

    if (physicalDevice_ == VK_NULL_HANDLE) {
        if (outError) *outError = "No suitable Vulkan 1.3 compute device found";
        shutdown();
        return false;
    }

    // Query available extensions & features so we enable DP4a / FP16 / CoopMat / CoopVec if supported
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr, &extCount, exts.data());
    auto hasExt = [&](const char* name) {
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    const bool hasCoopMatExt = hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool hasCoopVecExt = hasExt(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
    const bool hasAtomicFloatExt = hasExt(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);

    VkPhysicalDeviceVulkan12Features avail12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features avail13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR availCm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT availAf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    VkPhysicalDeviceCooperativeVectorFeaturesNV availCv{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
#endif

    VkPhysicalDeviceFeatures2 avail2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    avail2.pNext = &avail12;
    avail12.pNext = &avail13;
    void** tail = &avail13.pNext;
    if (hasCoopMatExt) { *tail = &availCm; tail = &availCm.pNext; }
    if (hasAtomicFloatExt) { *tail = &availAf; tail = &availAf.pNext; }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    if (hasCoopVecExt) { *tail = &availCv; tail = &availCv.pNext; }
#endif
    vkGetPhysicalDeviceFeatures2(physicalDevice_, &avail2);

    // Enable Vulkan 1.3 + optional acceleration features
    std::vector<const char*> enabledExts;
    VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    en12.shaderFloat16 = avail12.shaderFloat16;
    en12.storageBuffer8BitAccess = avail12.storageBuffer8BitAccess;
    en12.uniformAndStorageBuffer8BitAccess = avail12.uniformAndStorageBuffer8BitAccess;
    en12.shaderInt8 = avail12.shaderInt8;
    en12.bufferDeviceAddress = avail12.bufferDeviceAddress;
    en12.vulkanMemoryModel = avail12.vulkanMemoryModel;
    en12.vulkanMemoryModelDeviceScope = avail12.vulkanMemoryModelDeviceScope;

    VkPhysicalDeviceVulkan13Features en13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    en13.synchronization2 = VK_TRUE;
    en13.shaderIntegerDotProduct = avail13.shaderIntegerDotProduct;
    en13.subgroupSizeControl = avail13.subgroupSizeControl;
    en13.computeFullSubgroups = avail13.computeFullSubgroups;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enCm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT enAf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    VkPhysicalDeviceCooperativeVectorFeaturesNV enCv{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
#endif

    VkPhysicalDeviceFeatures2 en2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    en2.features.shaderInt16 = avail2.features.shaderInt16;
    en2.pNext = &en12;
    en12.pNext = &en13;
    void** enTail = &en13.pNext;

    if (hasCoopMatExt && availCm.cooperativeMatrix == VK_TRUE) {
        enabledExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        enCm.cooperativeMatrix = VK_TRUE;
        *enTail = &enCm;
        enTail = &enCm.pNext;
    }
    if (hasAtomicFloatExt && availAf.shaderBufferFloat32AtomicAdd == VK_TRUE) {
        enabledExts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
        enAf.shaderBufferFloat32Atomics = availAf.shaderBufferFloat32Atomics;
        enAf.shaderBufferFloat32AtomicAdd = VK_TRUE;
        *enTail = &enAf;
        enTail = &enAf.pNext;
    }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    if (hasCoopVecExt && availCv.cooperativeVector == VK_TRUE) {
        enabledExts.push_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
        enCv.cooperativeVector = VK_TRUE;
        *enTail = &enCv;
        enTail = &enCv.pNext;
    }
#endif

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = computeQueueFamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &en2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enabledExts.size());
    dci.ppEnabledExtensionNames = enabledExts.empty() ? nullptr : enabledExts.data();

    if (vkCreateDevice(physicalDevice_, &dci, nullptr, &device_) != VK_SUCCESS) {
        if (outError) *outError = "vkCreateDevice failed";
        shutdown();
        return false;
    }
    volkLoadDevice(device_);
    vkGetDeviceQueue(device_, computeQueueFamily_, 0, &computeQueue_);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = computeQueueFamily_;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &cmdPool_) != VK_SUCCESS) {
        if (outError) *outError = "vkCreateCommandPool failed";
        shutdown();
        return false;
    }

    // Inject non-owning ExternalVkContext into cynnl::vk::VkContext
    ExternalVkContext ext{};
    ext.instance = instance_;
    ext.physicalDevice = physicalDevice_;
    ext.device = device_;
    ext.computeQueueFamilyIndex = computeQueueFamily_;
    ext.getInstanceProcAddr = vkGetInstanceProcAddr;

    auto ctxRes = VkContext::create(ext);
    if (!ctxRes.ok()) {
        if (outError) *outError = ctxRes.status().message;
        shutdown();
        return false;
    }
    cynnlCtx_ = std::make_unique<VkContext>(std::move(ctxRes.value()));

    const auto& c = cynnlCtx_->capabilities();
    std::cout << "[CyNNL-VK] Device: " << c.deviceName
              << " | subgroup=" << c.subgroupSize
              << " | DP4a=" << (c.supportsDp4a ? "YES" : "NO")
              << " | CoopMat=" << (c.supportsCoopMat
                    ? (std::to_string(c.coopMatM) + "x" + std::to_string(c.coopMatN) + "x" + std::to_string(c.coopMatK))
                    : "NO")
              << " | CoopVec=" << (c.supportsCoopVec ? "YES" : "NO")
              << std::endl;

    initialized_ = true;
    return true;
}

void VkTestHarness::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
    }
    cynnlCtx_.reset();
    if (cmdPool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, cmdPool_, nullptr);
        cmdPool_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    physicalDevice_ = VK_NULL_HANDLE;
    computeQueue_ = VK_NULL_HANDLE;
    initialized_ = false;
}

} // namespace cynnl::vk::test
