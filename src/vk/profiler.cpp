// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/profiler.hpp"

#include <algorithm>

namespace cynnl::vk {

VkTimestampProfiler::~VkTimestampProfiler() {
    destroy();
}

VkTimestampProfiler::VkTimestampProfiler(VkTimestampProfiler&& other) noexcept
    : ctx_(std::move(other.ctx_)), pool_(other.pool_), maxQueries_(other.maxQueries_), validBits_(other.validBits_) {
    other.ctx_ = VkContext{};
    other.pool_ = VK_NULL_HANDLE;
    other.maxQueries_ = 0;
}

VkTimestampProfiler& VkTimestampProfiler::operator=(VkTimestampProfiler&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = std::move(other.ctx_);
        pool_ = other.pool_;
        maxQueries_ = other.maxQueries_;
        validBits_ = other.validBits_;
        other.ctx_ = VkContext{};
        other.pool_ = VK_NULL_HANDLE;
        other.maxQueries_ = 0;
    }
    return *this;
}

void VkTimestampProfiler::destroy() noexcept {
    if (ctx_.valid() && pool_ != VK_NULL_HANDLE) {
        ctx_.table().vkDestroyQueryPool(ctx_.device(), pool_, ctx_.allocationCallbacks());
    }
    ctx_ = VkContext{};
    pool_ = VK_NULL_HANDLE;
    maxQueries_ = 0;
}

Result<VkTimestampProfiler> VkTimestampProfiler::create(const VkContext& ctx, uint32_t maxQueries) {
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = maxQueries;

    VkTimestampProfiler prof;
    prof.ctx_ = ctx;
    prof.maxQueries_ = maxQueries;

    if (maxQueries == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkTimestampProfiler: maxQueries must be > 0");
    }
    {
        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice(), &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice(), &qfCount, qf.data());
        const uint32_t fam = ctx.computeQueueFamilyIndex();
        prof.validBits_ = (fam < qfCount) ? qf[fam].timestampValidBits : 64u;
        if (prof.validBits_ == 0u) {
            return Status::error(StatusCode::Unsupported, "Compute queue family does not support timestamps");
        }
    }
    if (const VkResult r = ctx.table().vkCreateQueryPool(ctx.device(), &qpci, ctx.allocationCallbacks(), &prof.pool_); r != VK_SUCCESS) {
        return Status::deviceError(r, "vkCreateQueryPool failed");
    }
    return prof;
}

void VkTimestampProfiler::reset(VkCommandBuffer cmd, uint32_t count) const noexcept {
    if (ctx_.valid() && pool_ != VK_NULL_HANDLE) {
        ctx_.table().vkCmdResetQueryPool(cmd, pool_, 0, std::min(count, maxQueries_));
    }
}

void VkTimestampProfiler::writeTimestamp(VkCommandBuffer cmd, uint32_t queryIndex,
                                         VkPipelineStageFlags2 stage) const noexcept {
    if (ctx_.valid() && pool_ != VK_NULL_HANDLE && queryIndex < maxQueries_) {
        ctx_.table().vkCmdWriteTimestamp2(cmd, stage, pool_, queryIndex);
    }
}

Result<std::vector<uint64_t>> VkTimestampProfiler::readResults(uint32_t count) const {
    if (!ctx_.valid() || pool_ == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "Profiler not initialized");
    }
    if (count > maxQueries_) {
        return Status::error(StatusCode::OutOfRange, "readResults: count exceeds the query pool size");
    }
    std::vector<uint64_t> ticks(count, 0ull);
    const VkResult r = ctx_.table().vkGetQueryPoolResults(
        ctx_.device(), pool_, 0, count, count * sizeof(uint64_t),
        ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) {
        return Status::deviceError(r, "vkGetQueryPoolResults failed");
    }
    // Only timestampValidBits of each value are meaningful.
    if (validBits_ > 0u && validBits_ < 64u) {
        const uint64_t mask = (uint64_t{1} << validBits_) - 1u;
        for (auto& t : ticks) t &= mask;
    }
    return ticks;
}

double VkTimestampProfiler::ticksToMs(uint64_t startTick, uint64_t endTick) const noexcept {
    if (!ctx_.valid()) {
        return 0.0;
    }
    uint64_t delta = 0;
    if (endTick >= startTick) {
        delta = endTick - startTick;
    } else if (validBits_ > 0u && validBits_ < 64u) {
        // Counter wrapped around within timestampValidBits.
        delta = ((uint64_t{1} << validBits_) - startTick) + endTick;
    } else {
        return 0.0;
    }
    const double ns = static_cast<double>(delta) *
                      static_cast<double>(ctx_.capabilities().timestampPeriodNs);
    return ns * 1e-6;
}

} // namespace cynnl::vk
