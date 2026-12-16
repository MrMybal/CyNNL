// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/headless_host.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace cynnl::vk::test {

// ---- Test programs and files (test_programs.cpp) -------------------------------------------------
// The only place the suites learn where their SPIR-V and caches are. A host that builds the
// programs itself (an engine with its own shader build) replaces test_programs.cpp; the programs
// are listed in docs/BuildManifest.md ("Test programs") and in tests/vulkan/CMakeLists.txt.

// The SPIR-V of test program `name` (<name>.spv, read once and kept for the run). Empty, with the
// reason on stderr, when the file is missing or is not SPIR-V.
[[nodiscard]] std::span<const uint32_t> testSpirv(std::string_view name) noexcept;

// The folder of CyNNL's own programs (src/vk/programs.inc) as the build wrote them, for
// SpirvLibrary::loadDirectory; empty when unknown.
[[nodiscard]] std::filesystem::path librarySpirvDirectory();

// The file the test host keeps its pipelines in from one run to the next
// (HeadlessHostOptions::pipelineCacheFile); empty: none.
[[nodiscard]] std::filesystem::path testPipelineCacheFile();

// Host-side Vulkan 1.3 fixture: thin wrapper over cynnl::vk::HeadlessHost, which OWNS VkInstance &
// VkDevice and injects a non-owning ExternalVkContext (with the exact enabled feature chain) into
// cynnl::vk::VkContext. Honours CYNNL_VK_VALIDATION / CYNNL_VK_DEVICE / CYNNL_VK_DISABLE.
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
    [[nodiscard]] const VkContext& ctx() const noexcept { return host_->ctx(); }
    [[nodiscard]] VkQueue queue() const noexcept { return host_->queue(); }
    [[nodiscard]] VkCommandPool commandPool() const noexcept { return host_->commandPool(); }
    [[nodiscard]] const std::string& initError() const noexcept { return initError_; }
    [[nodiscard]] HeadlessHost* host() const noexcept { return host_.get(); }
    [[nodiscard]] uint32_t validationErrorCount() const noexcept {
        return host_ ? host_->validationErrorCount() : 0u;
    }

    // Helper: create host-visible storage buffer initialized with vector data
    template <typename T>
    GpuBuffer makeHostStorageBuffer(const std::vector<T>& data,
                                    VkBufferUsageFlags extraUsage = 0) const {
        const VkDeviceSize bytes = std::max<VkDeviceSize>(16, data.size() * sizeof(T));
        auto res = GpuBuffer::create(
            host_->ctx(), bytes,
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
            host_->ctx(), std::max<VkDeviceSize>(16, bytes),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        return res.ok() ? std::move(res.value()) : GpuBuffer{};
    }

private:
    bool initialized_ = false;
    std::string initError_;
    std::unique_ptr<HeadlessHost> host_;
};

} // namespace cynnl::vk::test
