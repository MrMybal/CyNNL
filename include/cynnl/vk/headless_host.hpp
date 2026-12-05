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

#pragma once

#include "cynnl/vk/context.hpp"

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

    [[nodiscard]] bool validationEnabled() const noexcept;
    [[nodiscard]] uint32_t validationErrorCount() const noexcept;
    [[nodiscard]] uint32_t validationWarningCount() const noexcept;
    [[nodiscard]] std::string lastValidationError() const;
    void resetValidationCounters() noexcept;

    // The ExternalVkContext of this device (feature chain and extensions it was created with),
    // valid while the host lives: to create another VkContext on the same device (v0.4), e.g. with
    // allocation callbacks, a shader source or a cooperative path disabled.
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
};

} // namespace cynnl::vk
