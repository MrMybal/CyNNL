// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Asynchronous submission utilities (v0.3, roadmap I16):
//   - SubmitContext: non-owning wrapper over a host VkQueue + VkCommandPool. Keeps a ring of
//     command buffers and fences; submitAsync() returns a SubmitTicket that can be polled
//     (isComplete) or waited on (wait). A ring slot is reused only after its fence signalled, so
//     submitAsync() blocks when every slot is still in flight.
//   - See cynnl/vk/staging.hpp for StagingRing (staging space reclaimed through SubmitTickets).
//
// SubmitContext never creates a VkInstance, VkDevice or VkQueue. It follows Vulkan's external
// synchronization rules: it is NOT thread-safe, and the host must not use the same queue or
// command pool from another thread while a SubmitContext call is running on it.

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <functional>
#include <memory>

namespace cynnl::vk {

// Monotonic submission id (1, 2, 3, ...). value == 0 is the "null" ticket: always complete.
struct SubmitTicket {
    uint64_t value = 0;

    [[nodiscard]] bool valid() const noexcept { return value != 0; }
    friend bool operator==(SubmitTicket a, SubmitTicket b) noexcept { return a.value == b.value; }
    friend bool operator!=(SubmitTicket a, SubmitTicket b) noexcept { return a.value != b.value; }
};

struct SubmitContextDesc {
    // Command buffers / fences in the ring = maximum submissions in flight.
    uint32_t ringSize = 3;
    // Host command pool. VK_NULL_HANDLE: SubmitContext creates (and destroys) its own pool on
    // ctx.computeQueueFamilyIndex() with VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT.
    VkCommandPool commandPool = VK_NULL_HANDLE;
    // Set when the host pool was created with VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT:
    // slots then reuse their command buffer (vkResetCommandBuffer). Otherwise a reused slot frees
    // its command buffer and allocates a new one from the pool. Ignored for an internal pool.
    bool poolAllowsCommandBufferReset = false;
};

class StagingRing;

class SubmitContext {
public:
    SubmitContext() = default;
    // Waits for every submission still in flight, then frees the command buffers and fences.
    ~SubmitContext();
    SubmitContext(const SubmitContext&) = delete;
    SubmitContext& operator=(const SubmitContext&) = delete;
    SubmitContext(SubmitContext&& other) noexcept = default;
    SubmitContext& operator=(SubmitContext&& other) noexcept;

    static Result<SubmitContext> create(const VkContext& ctx, VkQueue queue,
                                        const SubmitContextDesc& desc = {});

    [[nodiscard]] bool valid() const noexcept { return s_ != nullptr; }

    // Records `recordFn` into the next ring slot (begin/end are done here, ONE_TIME_SUBMIT) and
    // submits it with that slot's fence. Waits first if the slot's previous submission is still in
    // flight. Every VkResult failure is returned as an error Status (StatusCode::IoError).
    Result<SubmitTicket> submitAsync(const std::function<void(VkCommandBuffer)>& recordFn);

    // Blocks until `ticket` completed or `timeoutNs` elapsed. Returns StatusCode::OutOfRange on
    // timeout (the ticket is still pending), InvalidArgument for a ticket never issued, IoError for
    // any other VkResult (e.g. VK_ERROR_DEVICE_LOST).
    Status wait(SubmitTicket ticket, uint64_t timeoutNs = UINT64_MAX);
    // Non-blocking. The null ticket and tickets whose slot was already reused are complete.
    [[nodiscard]] bool isComplete(SubmitTicket ticket) const noexcept;
    // Waits for every submission in flight (only this context's submissions, not vkQueueWaitIdle).
    Status waitIdle();

    // Last ticket issued (null before the first submission).
    [[nodiscard]] SubmitTicket lastSubmitted() const noexcept;
    // Largest value V such that every ticket <= V completed (non-blocking). Suitable as the
    // `completedToken` of RetireQueue::collectGarbage when objects are retired with ticket values.
    [[nodiscard]] uint64_t completedValue() const noexcept;
    [[nodiscard]] uint32_t ringSize() const noexcept;
    [[nodiscard]] VkQueue queue() const noexcept;
    [[nodiscard]] VkCommandPool commandPool() const noexcept;

    void destroy() noexcept;

    struct State; // implementation detail (shared with StagingRing)

private:
    friend class StagingRing;
    std::shared_ptr<State> s_;
};

} // namespace cynnl::vk
