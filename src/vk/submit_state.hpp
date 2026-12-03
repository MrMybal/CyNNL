// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Private: shared state behind cynnl::vk::SubmitContext (also read by StagingRing).

#pragma once

#include "cynnl/vk/submit.hpp"

#include <string>
#include <vector>

namespace cynnl::vk {

struct SubmitContext::State {
    struct Slot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        uint64_t ticket = 0;   // last ticket submitted from this slot (0 = never used)
        bool pending = false;  // submitted and the fence was not observed signalled yet
    };

    VkContext ctx{};
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    bool ownsPool = false;
    bool resetCommandBuffers = false;
    bool alive = false;       // false once destroyed: every ticket then counts as complete
    uint64_t lastTicket = 0;  // last ticket issued
    std::vector<Slot> slots;

    [[nodiscard]] size_t slotIndex(uint64_t ticket) const noexcept {
        return static_cast<size_t>((ticket - 1u) % slots.size());
    }
    [[nodiscard]] bool isComplete(uint64_t ticket) const noexcept;
    [[nodiscard]] uint64_t completedValue() const noexcept;
    // Blocks on the slot holding `ticket` (if any). Updates the slot's pending flag.
    Status wait(uint64_t ticket, uint64_t timeoutNs);
    Status waitIdle();
    void destroy() noexcept;
};

// "what failed (VkResult N)" as an IoError Status.
[[nodiscard]] Status vkResultError(const char* what, VkResult r);

} // namespace cynnl::vk
