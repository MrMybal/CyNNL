// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Optional headless Vulkan host (target cynnl::vk_headless) for tests, tools, benchmarks and
// consumer CI. Unlike cynnl::vk (which NEVER creates instances/devices), this helper OWNS a
// VkInstance + VkDevice + compute queue and injects them into a non-owning VkContext, exactly as
// an engine would. It enables what queryDeviceRequirements() reports, can turn on the Khronos
// validation layer (+ synchronization validation) and counts validation errors.
//
// Environment (when HeadlessHostOptions::readEnvironment is true):
//   CYNNL_VK_VALIDATION=1        enable VK_LAYER_KHRONOS_validation + sync validation
//   CYNNL_VK_DEVICE=<substring>  pick the first device whose name contains the substring
//   CYNNL_VK_DISABLE=a,b,...     do not enable: coopmat, coopvec, dp4a, atomics, push, bda, sgsc
//   CYNNL_VK_PIPELINE_CACHE=<f>  HeadlessHostOptions::pipelineCacheFile ("off": none)
//   CYNNL_VK_SPIRV_DIR=<folder>  HeadlessHostOptions::spirvDirectory

#pragma once

#include "cynnl/vk/context.hpp"
#include "cynnl/vk/shader_source.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace cynnl::vk {

struct HeadlessHostOptions {
    bool enableValidation = false;
    bool synchronizationValidation = true; // only when validation is enabled
    bool readEnvironment = true;
    std::string deviceNameFilter;          // case-insensitive substring, empty = best device
    DeviceRequirementsRequest features{};
    bool printDeviceSummary = false;
    // v0.4.1: where the context takes CyNNL's programs (ExternalVkContext::shaderSource). Null: a
    // SpirvLibrary read from spirvDirectory when it is set, otherwise the SPIR-V embedded in
    // cynnl_vk. A build with CYNNL_EMBED_SPIRV=OFF must give one or the other. Must outlive the host.
    const IShaderBinarySource* shaderSource = nullptr;
    // v0.4.1: folder of <name>.spv files for every program of spirvPrograms(), read once into a
    // SpirvLibrary the host owns (all required). Ignored when shaderSource is set.
    std::filesystem::path spirvDirectory;
    // v0.4.1: file of a VkPipelineCache read when the host is created and written back when it is
    // destroyed (ExternalVkContext::pipelineCache). Empty: no cache, and every VkNetwork::create
    // compiles its pipelines again unless the driver keeps them (about 50 s for a small network on
    // an RTX 3090 whose driver cache is full). Data the driver refuses starts an empty cache.
    std::filesystem::path pipelineCacheFile;
    // Enables scalarBlockLayout too. CyNNL does not ask for it; programs of a library built on it that
    // are compiled with -fvk-use-scalar-layout may need it (CyNDL, CyNDO). Creation fails on a device
    // without it.
    bool scalarBlockLayout = false;
};

class HeadlessHost {
public:
    ~HeadlessHost();
    HeadlessHost(const HeadlessHost&) = delete;
    HeadlessHost& operator=(const HeadlessHost&) = delete;

    static Result<std::unique_ptr<HeadlessHost>> create(const HeadlessHostOptions& options = {});

    [[nodiscard]] const VkContext& ctx() const noexcept { return *ctx_; }
    [[nodiscard]] VkInstance instance() const noexcept { return instance_; }
    [[nodiscard]] VkPhysicalDevice physicalDevice() const noexcept { return physicalDevice_; }
    [[nodiscard]] VkDevice device() const noexcept { return device_; }
    [[nodiscard]] VkQueue queue() const noexcept { return queue_; }
    [[nodiscard]] uint32_t queueFamilyIndex() const noexcept { return queueFamily_; }
    [[nodiscard]] VkCommandPool commandPool() const noexcept { return cmdPool_; }
    // v0.4.1: the pipeline cache of HeadlessHostOptions::pipelineCacheFile (VK_NULL_HANDLE: none).
    [[nodiscard]] VkPipelineCache pipelineCache() const noexcept { return pipelineCache_; }
    // v0.4.1: the source the context takes its programs from (null: the embedded SPIR-V).
    [[nodiscard]] const IShaderBinarySource* shaderSource() const noexcept { return shaderSource_; }

    [[nodiscard]] bool validationEnabled() const noexcept;
    [[nodiscard]] uint32_t validationErrorCount() const noexcept;
    [[nodiscard]] uint32_t validationWarningCount() const noexcept;
    [[nodiscard]] std::string lastValidationError() const;
    void resetValidationCounters() noexcept;

    // The ExternalVkContext of this device (feature chain and extensions it was created with, and
    // since v0.4.1 its shader source and pipeline cache), valid while the host lives: to create
    // another VkContext on the same device (v0.4), e.g. with allocation callbacks, another shader
    // source or a cooperative path disabled.
    [[nodiscard]] ExternalVkContext externalContext() const;

    // Records with `fn` into a one-shot command buffer, submits and waits.
    Status submitAndWait(const std::function<void(VkCommandBuffer)>& fn) const;

    struct DebugState; // validation message counters (implementation detail)

private:
    HeadlessHost() = default;
    void destroy() noexcept;

    std::unique_ptr<DebugState> debug_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    std::unique_ptr<DeviceRequirements> req_;
    std::unique_ptr<VkContext> ctx_;
    std::unique_ptr<SpirvLibrary> ownedSpirv_;            // HeadlessHostOptions::spirvDirectory
    const IShaderBinarySource* shaderSource_ = nullptr;
    VkPipelineCache pipelineCache_ = VK_NULL_HANDLE;
    std::filesystem::path pipelineCacheFile_;
};

} // namespace cynnl::vk
