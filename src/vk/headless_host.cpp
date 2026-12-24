// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/headless_host.hpp"

#include "cynnl/core/file_io.hpp"
#include "cynnl/vk/buffer.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cynnl::vk {

struct HeadlessHost::DebugState {
    std::atomic<uint32_t> errors{0};
    std::atomic<uint32_t> warnings{0};
    mutable std::mutex mutex;
    std::string lastError;
    bool enabled = false;
};

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool envTrue(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    const std::string s = lower(v);
    return !(s == "0" || s == "false" || s == "off" || s == "no");
}

bool listContains(const std::string& list, const char* token) {
    const std::string l = lower(list);
    size_t start = 0;
    while (start <= l.size()) {
        size_t end = l.find(',', start);
        if (end == std::string::npos) end = l.size();
        std::string item = l.substr(start, end - start);
        item.erase(std::remove_if(item.begin(), item.end(), [](unsigned char c) { return std::isspace(c); }),
                   item.end());
        if (item == token) return true;
        start = end + 1;
    }
    return false;
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data,
                                             void* user) {
    auto* st = static_cast<HeadlessHost::DebugState*>(user);
    const char* msg = (data != nullptr && data->pMessage != nullptr) ? data->pMessage : "(null)";
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0u) {
        st->errors.fetch_add(1u, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            st->lastError = msg;
        }
        std::fprintf(stderr, "[CyNNL-VK validation ERROR] %s\n", msg);
    } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0u) {
        st->warnings.fetch_add(1u, std::memory_order_relaxed);
        std::fprintf(stderr, "[CyNNL-VK validation WARNING] %s\n", msg);
    }
    return VK_FALSE;
}

bool hasInstanceLayer(const char* name) {
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    if (count > 0) vkEnumerateInstanceLayerProperties(&count, layers.data());
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) return true;
    }
    return false;
}

bool hasInstanceExtension(const char* name, const char* layer = nullptr) {
    uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(layer, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    if (count > 0) vkEnumerateInstanceExtensionProperties(layer, &count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

// v0.4.1 HeadlessHostOptions::pipelineCacheFile. Device functions come from the device itself:
// volk's global pointers may have been loaded for another device of the process.
VkPipelineCache openPipelineCache(VkDevice device, const std::filesystem::path& file) {
    const auto create =
        reinterpret_cast<PFN_vkCreatePipelineCache>(vkGetDeviceProcAddr(device, "vkCreatePipelineCache"));
    if (create == nullptr) return VK_NULL_HANDLE;
    std::vector<uint8_t> data;
    if (auto read = readWholeFile(file); read.ok()) {
        data = std::move(read.value());
    }
    VkPipelineCacheCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = data.size();
    info.pInitialData = data.empty() ? nullptr : data.data();
    VkPipelineCache cache = VK_NULL_HANDLE;
    if (create(device, &info, nullptr, &cache) != VK_SUCCESS) {
        info.initialDataSize = 0; // data of another driver or device: start empty
        info.pInitialData = nullptr;
        if (create(device, &info, nullptr, &cache) != VK_SUCCESS) return VK_NULL_HANDLE;
    }
    return cache;
}

void saveAndDestroyPipelineCache(VkDevice device, VkPipelineCache cache, const std::filesystem::path& file) {
    const auto read =
        reinterpret_cast<PFN_vkGetPipelineCacheData>(vkGetDeviceProcAddr(device, "vkGetPipelineCacheData"));
    const auto destroy =
        reinterpret_cast<PFN_vkDestroyPipelineCache>(vkGetDeviceProcAddr(device, "vkDestroyPipelineCache"));
    size_t bytes = 0;
    if (read != nullptr && read(device, cache, &bytes, nullptr) == VK_SUCCESS && bytes > 0) {
        std::vector<uint8_t> data(bytes);
        if (read(device, cache, &bytes, data.data()) == VK_SUCCESS) {
            data.resize(bytes);
            (void)writeFileAtomically(file, data); // a cache: the next run does without it
        }
    }
    if (destroy != nullptr) destroy(device, cache, nullptr);
}

} // namespace

HeadlessHost::~HeadlessHost() {
    destroy();
}

void HeadlessHost::destroy() noexcept {
    if (device_ != VK_NULL_HANDLE && ctx_) {
        ctx_->table().vkDeviceWaitIdle(device_);
    }
    if (cmdPool_ != VK_NULL_HANDLE && ctx_) {
        ctx_->table().vkDestroyCommandPool(device_, cmdPool_, nullptr);
        cmdPool_ = VK_NULL_HANDLE;
    }
    ctx_.reset();
    if (pipelineCache_ != VK_NULL_HANDLE) { // written for the next run
        saveAndDestroyPipelineCache(device_, pipelineCache_, pipelineCacheFile_);
        pipelineCache_ = VK_NULL_HANDLE;
    }
    ownedSpirv_.reset();
    shaderSource_ = nullptr;
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (messenger_ != VK_NULL_HANDLE) {
        // From the instance itself. volk's global pointer is null once another host was created
        // without validation, and the messenger was left alive.
        const auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroyMessenger != nullptr) destroyMessenger(instance_, messenger_, nullptr);
        messenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

bool HeadlessHost::validationEnabled() const noexcept {
    return debug_ && debug_->enabled;
}

uint32_t HeadlessHost::validationErrorCount() const noexcept {
    return debug_ ? debug_->errors.load(std::memory_order_relaxed) : 0u;
}

uint32_t HeadlessHost::validationWarningCount() const noexcept {
    return debug_ ? debug_->warnings.load(std::memory_order_relaxed) : 0u;
}

std::string HeadlessHost::lastValidationError() const {
    if (!debug_) return {};
    std::lock_guard<std::mutex> lock(debug_->mutex);
    return debug_->lastError;
}

void HeadlessHost::resetValidationCounters() noexcept {
    if (!debug_) return;
    debug_->errors.store(0u);
    debug_->warnings.store(0u);
}

Status HeadlessHost::submitAndWait(const std::function<void(VkCommandBuffer)>& fn) const {
    return submitOneShot(*ctx_, queue_, cmdPool_, fn);
}

ExternalVkContext HeadlessHost::externalContext() const {
    ExternalVkContext ext{};
    ext.instance = instance_;
    ext.physicalDevice = physicalDevice_;
    ext.device = device_;
    ext.computeQueueFamilyIndex = queueFamily_;
    ext.getInstanceProcAddr = vkGetInstanceProcAddr;
    ext.shaderSource = shaderSource_;
    ext.pipelineCache = pipelineCache_;
    if (req_) {
        ext.enabledFeatureChain = req_->featureChain(nullptr);
        ext.enabledExtensionNames = req_->extensions.empty() ? nullptr : req_->extensions.data();
        ext.enabledExtensionCount = static_cast<uint32_t>(req_->extensions.size());
        if (req_->extensions.empty()) {
            // Distinguish "no extensions enabled" from the legacy "assume all" (nullptr) convention.
            static const char* const kNone[] = {""};
            ext.enabledExtensionNames = kNone;
            ext.enabledExtensionCount = 1;
        }
    }
    return ext;
}

Result<std::unique_ptr<HeadlessHost>> HeadlessHost::create(const HeadlessHostOptions& inOptions) {
    HeadlessHostOptions opt = inOptions;
    if (opt.readEnvironment) {
        if (envTrue("CYNNL_VK_VALIDATION")) opt.enableValidation = true;
        if (const char* dev = std::getenv("CYNNL_VK_DEVICE"); dev != nullptr && dev[0] != '\0') {
            opt.deviceNameFilter = dev;
        }
        if (const char* dis = std::getenv("CYNNL_VK_DISABLE"); dis != nullptr && dis[0] != '\0') {
            const std::string list = dis;
            if (listContains(list, "coopmat")) opt.features.coopMat = false;
            if (listContains(list, "coopvec")) opt.features.coopVec = false;
            if (listContains(list, "dp4a")) opt.features.dp4a = false;
            if (listContains(list, "atomics")) opt.features.floatAtomics = false;
            if (listContains(list, "push")) opt.features.pushDescriptor = false;
            if (listContains(list, "bda")) opt.features.bufferDeviceAddress = false;
            if (listContains(list, "sgsc")) opt.features.subgroupSizeControl = false;
        }
        if (const char* file = std::getenv("CYNNL_VK_PIPELINE_CACHE"); file != nullptr && file[0] != '\0') {
            const std::string f = lower(file);
            opt.pipelineCacheFile = (f == "off" || f == "0" || f == "none") ? std::filesystem::path{}
                                                                         : std::filesystem::path(file);
        }
        if (const char* dir = std::getenv("CYNNL_VK_SPIRV_DIR"); dir != nullptr && dir[0] != '\0') {
            opt.spirvDirectory = dir;
        }
    }

    if (volkInitialize() != VK_SUCCESS) {
        return Status::error(StatusCode::Unsupported, "volkInitialize failed (no Vulkan loader available)");
    }

    std::unique_ptr<HeadlessHost> host(new HeadlessHost());
    host->debug_ = std::make_unique<DebugState>();

    // ---- Programs (v0.4.1) ----------------------------------------------------------------------
    host->shaderSource_ = opt.shaderSource;
    if (host->shaderSource_ == nullptr && !opt.spirvDirectory.empty()) {
        host->ownedSpirv_ = std::make_unique<SpirvLibrary>();
        auto read = host->ownedSpirv_->loadDirectory(opt.spirvDirectory, /*requireAll=*/true);
        if (!read.ok()) return read.status();
        host->shaderSource_ = host->ownedSpirv_.get();
    }

    // ---- Instance -----------------------------------------------------------------------------
    const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
    bool useValidation = false;
    if (opt.enableValidation) {
        if (!hasInstanceLayer(kValidationLayer)) {
            return Status::error(StatusCode::Unsupported,
                                 "Validation requested but VK_LAYER_KHRONOS_validation is not installed "
                                 "(install the Vulkan SDK or vulkan-validationlayers)");
        }
        useValidation = true;
    }
    const bool hasDebugUtils = useValidation && (hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME) ||
                                                 hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
                                                                      kValidationLayer));
    const bool hasLayerSettings = useValidation &&
        hasInstanceExtension(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME, kValidationLayer);

    std::vector<const char*> instExts;
    std::vector<const char*> layers;
    if (useValidation) layers.push_back(kValidationLayer);
    if (hasDebugUtils) instExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (hasLayerSettings) instExts.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "cynnl-headless-host";
    app.apiVersion = VK_API_VERSION_1_3;

    const VkBool32 kTrue = VK_TRUE;
    std::vector<VkLayerSettingEXT> settings;
    if (useValidation && opt.synchronizationValidation) {
        settings.push_back({kValidationLayer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &kTrue});
    }
    VkLayerSettingsCreateInfoEXT lsci{};
    lsci.sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT;
    lsci.settingCount = static_cast<uint32_t>(settings.size());
    lsci.pSettings = settings.empty() ? nullptr : settings.data();

    VkDebugUtilsMessengerCreateInfoEXT dmci{};
    dmci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    dmci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    dmci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    dmci.pfnUserCallback = &debugCallback;
    dmci.pUserData = host->debug_.get();

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = static_cast<uint32_t>(layers.size());
    ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
    ici.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
    ici.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();
    const void** icTail = &ici.pNext;
    if (hasDebugUtils) { *icTail = &dmci; icTail = const_cast<const void**>(&dmci.pNext); }
    if (hasLayerSettings && !settings.empty()) { *icTail = &lsci; }

    if (vkCreateInstance(&ici, nullptr, &host->instance_) != VK_SUCCESS) {
        return Status::error(StatusCode::Unsupported, "vkCreateInstance failed");
    }
    volkLoadInstance(host->instance_);
    dmci.pNext = nullptr;
    if (hasDebugUtils && vkCreateDebugUtilsMessengerEXT != nullptr) {
        vkCreateDebugUtilsMessengerEXT(host->instance_, &dmci, nullptr, &host->messenger_);
    }
    host->debug_->enabled = useValidation;

    // ---- Physical device ----------------------------------------------------------------------
    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(host->instance_, &devCount, nullptr);
    std::vector<VkPhysicalDevice> devices(devCount);
    if (devCount > 0) vkEnumeratePhysicalDevices(host->instance_, &devCount, devices.data());

    const std::string filter = lower(opt.deviceNameFilter);
    int bestScore = -1;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;
        if (!filter.empty() && lower(props.deviceName).find(filter) == std::string::npos) continue;

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qProps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qProps.data());
        uint32_t qFam = UINT32_MAX;
        for (uint32_t i = 0; i < qCount; ++i) {
            if ((qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) { qFam = i; break; }
        }
        if (qFam == UINT32_MAX) continue;

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 60;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 20;
        if (score > bestScore) {
            bestScore = score;
            host->physicalDevice_ = pd;
            host->queueFamily_ = qFam;
        }
    }
    if (host->physicalDevice_ == VK_NULL_HANDLE) {
        return Status::error(StatusCode::Unsupported, "No suitable Vulkan 1.3 compute device found");
    }

    // ---- Device (exactly what CyNNL asks for) -------------------------------------------------
    auto reqRes = queryDeviceRequirements(host->instance_, host->physicalDevice_, opt.features);
    if (!reqRes.ok()) return reqRes.status();
    host->req_ = std::make_unique<DeviceRequirements>(reqRes.value());
    DeviceRequirements& req = *host->req_;
    if (!req.usable()) {
        std::string missing;
        for (const auto& m : req.missingRequired) missing += (missing.empty() ? "" : ", ") + m;
        return Status::error(StatusCode::Unsupported, "Device lacks required features: " + missing);
    }

    if (opt.scalarBlockLayout) { // see HeadlessHostOptions
        VkPhysicalDeviceVulkan12Features has12{};
        has12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 has{};
        has.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        has.pNext = &has12;
        vkGetPhysicalDeviceFeatures2(host->physicalDevice_, &has);
        if (has12.scalarBlockLayout != VK_TRUE) {
            return Status::error(StatusCode::Unsupported, "Device lacks required features: scalarBlockLayout");
        }
        req.features12.scalarBlockLayout = VK_TRUE;
    }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = host->queueFamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    void* featureChain = req.featureChain(nullptr);
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = featureChain;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    dci.ppEnabledExtensionNames = req.extensions.empty() ? nullptr : req.extensions.data();

    if (vkCreateDevice(host->physicalDevice_, &dci, nullptr, &host->device_) != VK_SUCCESS) {
        return Status::error(StatusCode::Unsupported, "vkCreateDevice failed");
    }

    // The pipelines of earlier runs, before the context that uses them (v0.4.1).
    if (!opt.pipelineCacheFile.empty()) {
        host->pipelineCacheFile_ = opt.pipelineCacheFile;
        host->pipelineCache_ = openPipelineCache(host->device_, host->pipelineCacheFile_);
    }

    ExternalVkContext ext = host->externalContext();
    auto ctxRes = VkContext::create(ext);
    if (!ctxRes.ok()) return ctxRes.status();
    host->ctx_ = std::make_unique<VkContext>(std::move(ctxRes.value()));

    const auto& tbl = host->ctx_->table();
    tbl.vkGetDeviceQueue(host->device_, host->queueFamily_, 0, &host->queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = host->queueFamily_;
    if (tbl.vkCreateCommandPool(host->device_, &cpci, nullptr, &host->cmdPool_) != VK_SUCCESS) {
        return Status::error(StatusCode::Unsupported, "vkCreateCommandPool failed");
    }

    if (opt.printDeviceSummary) {
        const auto& c = host->ctx_->capabilities();
        std::printf("[CyNNL-VK] Device: %s | subgroup=%u | FP16=%s | DP4a=%s | CoopMat=%s | CoopVec=%s | "
                    "AtomicF32=%s | PushDesc=%s | Validation=%s%s\n",
                    c.deviceName.c_str(), c.subgroupSize, c.supportsFp16 ? "YES" : "NO",
                    c.supportsDp4a ? "YES" : "NO",
                    c.canUseCoopMat16x16x16 ? "16x16x16" : (c.supportsCoopMat ? "other" : "NO"),
                    c.supportsCoopVec ? "YES" : "NO", c.supportsFloat32AtomicAdd ? "YES" : "NO",
                    c.supportsPushDescriptor ? "YES" : "NO", useValidation ? "ON" : "OFF",
                    (useValidation && opt.synchronizationValidation) ? "+sync" : "");
        std::fflush(stdout);
    }
    return host;
}

} // namespace cynnl::vk
