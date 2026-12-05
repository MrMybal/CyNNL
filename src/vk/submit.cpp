// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "submit_state.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace cynnl::vk {

Status vkResultError(const char* what, VkResult r) {
    return Status::deviceError(static_cast<int32_t>(r),
                         std::string(what) + " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
}

// ---------------------------------------------------------------------------------------------
// SubmitContext::State
// ---------------------------------------------------------------------------------------------
bool SubmitContext::State::isComplete(uint64_t ticket) const noexcept {
    if (ticket == 0u || !alive) {
        return true;
    }
    if (ticket > lastTicket) {
        return false; // never issued
    }
    const Slot& slot = slots[slotIndex(ticket)];
    if (slot.ticket != ticket || !slot.pending) {
        return true; // the slot was reused (only after its fence signalled) or already observed
    }
    return ctx.table().vkGetFenceStatus(ctx.device(), slot.fence) == VK_SUCCESS;
}

uint64_t SubmitContext::State::completedValue() const noexcept {
    if (!alive) {
        return lastTicket;
    }
    // Every ticket older than the ring is complete (its slot was reused); the answer is just below
    // the oldest pending ticket whose fence has not signalled.
    uint64_t completed = lastTicket;
    for (const Slot& slot : slots) {
        if (slot.pending && slot.ticket != 0u && slot.ticket - 1u < completed &&
            ctx.table().vkGetFenceStatus(ctx.device(), slot.fence) != VK_SUCCESS) {
            completed = slot.ticket - 1u;
        }
    }
    return completed;
}

Status SubmitContext::State::wait(uint64_t ticket, uint64_t timeoutNs) {
    if (ticket == 0u || !alive) {
        return Status::success();
    }
    if (ticket > lastTicket) {
        return Status::error(StatusCode::InvalidArgument, "SubmitContext::wait: ticket was never issued");
    }
    Slot& slot = slots[slotIndex(ticket)];
    if (slot.ticket != ticket || !slot.pending) {
        return Status::success();
    }
    const VkResult r = ctx.table().vkWaitForFences(ctx.device(), 1, &slot.fence, VK_TRUE, timeoutNs);
    if (r == VK_SUCCESS) {
        slot.pending = false;
        return Status::success();
    }
    if (r == VK_TIMEOUT) {
        return Status::error(StatusCode::OutOfRange, "SubmitContext::wait timed out (VK_TIMEOUT)");
    }
    return vkResultError("vkWaitForFences", r);
}

Status SubmitContext::State::waitIdle() {
    if (!alive) {
        return Status::success();
    }
    std::vector<VkFence> fences;
    fences.reserve(slots.size());
    for (const Slot& slot : slots) {
        if (slot.pending) {
            fences.push_back(slot.fence);
        }
    }
    if (fences.empty()) {
        return Status::success();
    }
    const VkResult r = ctx.table().vkWaitForFences(ctx.device(), static_cast<uint32_t>(fences.size()),
                                                   fences.data(), VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) {
        return vkResultError("vkWaitForFences", r);
    }
    for (Slot& slot : slots) {
        slot.pending = false;
    }
    return Status::success();
}

void SubmitContext::State::destroy() noexcept {
    if (!alive) {
        return;
    }
    // Pending command buffers must not be freed. After VK_ERROR_DEVICE_LOST the wait fails but
    // every command is considered complete, so destruction proceeds in either case.
    (void)waitIdle();
    const auto& tbl = ctx.table();
    for (Slot& slot : slots) {
        if (slot.fence != VK_NULL_HANDLE) {
            tbl.vkDestroyFence(ctx.device(), slot.fence, ctx.allocationCallbacks());
        }
        if (slot.cmd != VK_NULL_HANDLE && !ownsPool) {
            tbl.vkFreeCommandBuffers(ctx.device(), pool, 1, &slot.cmd);
        }
        slot = Slot{};
    }
    if (ownsPool && pool != VK_NULL_HANDLE) {
        tbl.vkDestroyCommandPool(ctx.device(), pool, ctx.allocationCallbacks()); // frees its command buffers
    }
    pool = VK_NULL_HANDLE;
    alive = false;
    // `ctx` is kept: a StagingRing may still hold this state and query it (all tickets complete).
}

// ---------------------------------------------------------------------------------------------
// SubmitContext
// ---------------------------------------------------------------------------------------------
SubmitContext::~SubmitContext() {
    destroy();
}

SubmitContext& SubmitContext::operator=(SubmitContext&& other) noexcept {
    if (this != &other) {
        destroy();
        s_ = std::move(other.s_);
    }
    return *this;
}

void SubmitContext::destroy() noexcept {
    if (s_) {
        s_->destroy();
        s_.reset();
    }
}

Result<SubmitContext> SubmitContext::create(const VkContext& ctx, VkQueue queue, const SubmitContextDesc& desc) {
    if (!ctx.valid() || queue == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "SubmitContext::create: invalid context or queue");
    }
    if (desc.ringSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "SubmitContext::create: ringSize must be > 0");
    }

    auto state = std::make_shared<State>();
    state->ctx = ctx;
    state->queue = queue;
    state->pool = desc.commandPool;
    state->resetCommandBuffers = desc.poolAllowsCommandBufferReset;
    state->alive = true;
    state->slots.resize(desc.ringSize);

    SubmitContext sc;
    sc.s_ = state; // from here on, destroy() releases whatever was created

    const auto& tbl = ctx.table();
    if (state->pool == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = ctx.computeQueueFamilyIndex();
        if (const VkResult r = tbl.vkCreateCommandPool(ctx.device(), &cpci, ctx.allocationCallbacks(), &state->pool); r != VK_SUCCESS) {
            state->pool = VK_NULL_HANDLE;
            return vkResultError("vkCreateCommandPool", r);
        }
        state->ownsPool = true;
        state->resetCommandBuffers = true;
    }

    std::vector<VkCommandBuffer> cmds(desc.ringSize, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = state->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = desc.ringSize;
    if (const VkResult r = tbl.vkAllocateCommandBuffers(ctx.device(), &ai, cmds.data()); r != VK_SUCCESS) {
        return vkResultError("vkAllocateCommandBuffers", r);
    }
    for (uint32_t i = 0; i < desc.ringSize; ++i) {
        state->slots[i].cmd = cmds[i];
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    for (State::Slot& slot : state->slots) {
        if (const VkResult r = tbl.vkCreateFence(ctx.device(), &fci, ctx.allocationCallbacks(), &slot.fence); r != VK_SUCCESS) {
            slot.fence = VK_NULL_HANDLE;
            return vkResultError("vkCreateFence", r);
        }
    }
    return sc;
}

Result<SubmitTicket> SubmitContext::submitAsync(const std::function<void(VkCommandBuffer)>& recordFn) {
    if (!s_ || !s_->alive) {
        return Status::error(StatusCode::InvalidArgument, "SubmitContext not initialized");
    }
    if (!recordFn) {
        return Status::error(StatusCode::InvalidArgument, "SubmitContext::submitAsync: empty record function");
    }
    State& st = *s_;
    const auto& tbl = st.ctx.table();
    const VkDevice dev = st.ctx.device();
    const uint64_t ticket = st.lastTicket + 1u;
    State::Slot& slot = st.slots[st.slotIndex(ticket)];

    // Ring full: the slot is reused only after its previous submission signalled.
    if (slot.pending) {
        if (const VkResult r = tbl.vkWaitForFences(dev, 1, &slot.fence, VK_TRUE, UINT64_MAX); r != VK_SUCCESS) {
            return vkResultError("vkWaitForFences", r);
        }
        slot.pending = false;
    }

    if (st.resetCommandBuffers) {
        if (const VkResult r = tbl.vkResetCommandBuffer(slot.cmd, 0); r != VK_SUCCESS) {
            return vkResultError("vkResetCommandBuffer", r);
        }
    } else if (slot.ticket != 0u) {
        // Host pool without RESET_COMMAND_BUFFER: replace the (executable) command buffer.
        tbl.vkFreeCommandBuffers(dev, st.pool, 1, &slot.cmd);
        slot.cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = st.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (const VkResult r = tbl.vkAllocateCommandBuffers(dev, &ai, &slot.cmd); r != VK_SUCCESS) {
            slot.cmd = VK_NULL_HANDLE;
            return vkResultError("vkAllocateCommandBuffers", r);
        }
        slot.ticket = 0u; // the fresh command buffer is in the initial state
    }
    if (slot.cmd == VK_NULL_HANDLE) {
        return Status::error(StatusCode::DeviceError, "SubmitContext: slot has no command buffer (earlier allocation failed)");
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (const VkResult r = tbl.vkBeginCommandBuffer(slot.cmd, &bi); r != VK_SUCCESS) {
        return vkResultError("vkBeginCommandBuffer", r);
    }
    // The command buffer left the initial state: the next reuse of a non-resettable pool must
    // replace it whatever happens below. The slot's previous ticket already completed.
    slot.ticket = ticket;
    recordFn(slot.cmd);
    if (const VkResult r = tbl.vkEndCommandBuffer(slot.cmd); r != VK_SUCCESS) {
        return vkResultError("vkEndCommandBuffer", r);
    }

    if (const VkResult r = tbl.vkResetFences(dev, 1, &slot.fence); r != VK_SUCCESS) {
        return vkResultError("vkResetFences", r);
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &slot.cmd;
    if (const VkResult r = tbl.vkQueueSubmit(st.queue, 1, &si, slot.fence); r != VK_SUCCESS) {
        // Not issued: the ticket value is handed out again by the next successful submission.
        // slot.ticket (> lastTicket) with !pending keeps isComplete() right for every issued ticket.
        return vkResultError("vkQueueSubmit", r);
    }
    slot.pending = true;
    st.lastTicket = ticket;
    return SubmitTicket{ticket};
}

Status SubmitContext::wait(SubmitTicket ticket, uint64_t timeoutNs) {
    if (!s_) {
        return ticket.valid() ? Status::error(StatusCode::InvalidArgument, "SubmitContext not initialized")
                              : Status::success();
    }
    return s_->wait(ticket.value, timeoutNs);
}

bool SubmitContext::isComplete(SubmitTicket ticket) const noexcept {
    return !s_ || s_->isComplete(ticket.value);
}

Status SubmitContext::waitIdle() {
    return s_ ? s_->waitIdle() : Status::success();
}

SubmitTicket SubmitContext::lastSubmitted() const noexcept {
    return SubmitTicket{s_ ? s_->lastTicket : 0u};
}

uint64_t SubmitContext::completedValue() const noexcept {
    return s_ ? s_->completedValue() : 0u;
}

uint32_t SubmitContext::ringSize() const noexcept {
    return s_ ? static_cast<uint32_t>(s_->slots.size()) : 0u;
}

VkQueue SubmitContext::queue() const noexcept {
    return s_ ? s_->queue : VK_NULL_HANDLE;
}

VkCommandPool SubmitContext::commandPool() const noexcept {
    return s_ ? s_->pool : VK_NULL_HANDLE;
}

} // namespace cynnl::vk
