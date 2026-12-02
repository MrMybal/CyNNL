// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/profiler.hpp"

namespace cynnl::vk {

VkTimestampProfiler::~VkTimestampProfiler() {
    destroy();
}

VkTimestampProfiler::VkTimestampProfiler(VkTimestampProfiler&& other) noexcept
    : ctx_(other.ctx_), pool_(other.pool_), maxQueries_(other.maxQueries_) {
    other.ctx_ = nullptr;
    other.pool_ = VK_NULL_HANDLE;
    other.maxQueries_ = 0;
}

VkTimestampProfiler& VkTimestampProfiler::operator=(VkTimestampProfiler&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = other.ctx_;
        pool_ = other.pool_;
        maxQueries_ = other.maxQueries_;
        other.ctx_ = nullptr;
        other.pool_ = VK_NULL_HANDLE;
        other.maxQueries_ = 0;
    }
    return *this;
}

void VkTimestampProfiler::destroy() noexcept {
    if (ctx_ != nullptr && pool_ != VK_NULL_HANDLE) {
        ctx_->table().vkDestroyQueryPool(ctx_->device(), pool_, nullptr);
    }
    ctx_ = nullptr;
    pool_ = VK_NULL_HANDLE;
    maxQueries_ = 0;
}

Result<VkTimestampProfiler> VkTimestampProfiler::create(const VkContext& ctx, uint32_t maxQueries) {
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = maxQueries;

    VkTimestampProfiler prof;
    prof.ctx_ = &ctx;
    prof.maxQueries_ = maxQueries;

    if (ctx.table().vkCreateQueryPool(ctx.device(), &qpci, nullptr, &prof.pool_) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateQueryPool failed");
    }
    return prof;
}

void VkTimestampProfiler::reset(VkCommandBuffer cmd, uint32_t count) const noexcept {
    if (ctx_ != nullptr && pool_ != VK_NULL_HANDLE) {
        ctx_->table().vkCmdResetQueryPool(cmd, pool_, 0, count);
    }
}

void VkTimestampProfiler::writeTimestamp(VkCommandBuffer cmd, uint32_t queryIndex,
                                         VkPipelineStageFlags2 stage) const noexcept {
    if (ctx_ != nullptr && pool_ != VK_NULL_HANDLE) {
        ctx_->table().vkCmdWriteTimestamp2(cmd, stage, pool_, queryIndex);
    }
}

Result<std::vector<uint64_t>> VkTimestampProfiler::readResults(uint32_t count) const {
    if (ctx_ == nullptr || pool_ == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "Profiler not initialized");
    }
    std::vector<uint64_t> ticks(count, 0ull);
    const VkResult r = ctx_->table().vkGetQueryPoolResults(
        ctx_->device(), pool_, 0, count, count * sizeof(uint64_t),
        ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkGetQueryPoolResults failed");
    }
    return ticks;
}

double VkTimestampProfiler::ticksToMs(uint64_t startTick, uint64_t endTick) const noexcept {
    if (ctx_ == nullptr || endTick < startTick) {
        return 0.0;
    }
    const double ns = static_cast<double>(endTick - startTick) *
                      static_cast<double>(ctx_->capabilities().timestampPeriodNs);
    return ns * 1e-6;
}

} // namespace cynnl::vk
