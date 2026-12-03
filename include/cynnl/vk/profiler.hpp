// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <vector>

namespace cynnl::vk {

class VkTimestampProfiler {
public:
    VkTimestampProfiler() = default;
    ~VkTimestampProfiler();

    VkTimestampProfiler(const VkTimestampProfiler&) = delete;
    VkTimestampProfiler& operator=(const VkTimestampProfiler&) = delete;
    VkTimestampProfiler(VkTimestampProfiler&& other) noexcept;
    VkTimestampProfiler& operator=(VkTimestampProfiler&& other) noexcept;

    static Result<VkTimestampProfiler> create(const VkContext& ctx, uint32_t maxQueries = 64);

    void destroy() noexcept;
    void reset(VkCommandBuffer cmd, uint32_t count) const noexcept;
    void writeTimestamp(VkCommandBuffer cmd, uint32_t queryIndex,
                        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) const noexcept;

    [[nodiscard]] Result<std::vector<uint64_t>> readResults(uint32_t count) const;
    [[nodiscard]] double ticksToMs(uint64_t startTick, uint64_t endTick) const noexcept;

private:
    VkContext ctx_{};          // shared handle (v0.3): survives moves of the host VkContext
    VkQueryPool pool_ = VK_NULL_HANDLE;
    uint32_t maxQueries_ = 0;
    uint32_t validBits_ = 64;
};

} // namespace cynnl::vk
