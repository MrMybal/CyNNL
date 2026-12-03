// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// RetireQueue (v0.3, roadmap V13): deferred destruction of GPU resources that command buffers
// still in flight may reference (GpuBuffer, VkNetwork, ComputeKernel, DescriptorArena, any movable
// object, or a callback).
//
//   RetireQueue retire;
//   retire.retire(std::move(oldWeights), frameIndex);       // or a SubmitTicket value / timeline value
//   ...
//   retire.collectGarbage(lastCompletedFrame);              // destroys everything with token <= it
//
// The token is any monotonic uint64 the host already tracks: a frame index whose fence was
// waited, a timeline semaphore value (vkGetSemaphoreCounterValue), or SubmitContext tickets
// (retire with ticket.value, collect with SubmitContext::completedValue()). CyNNL never waits here:
// the host states what completed. Objects are destroyed in retire order. The destructor destroys
// whatever is left, so it must only run once the GPU is done with those objects.
//
// Not thread-safe. Destructors of retired objects may retire more objects into the same queue
// (they are kept for a later collection); they must not call collectGarbage/clear re-entrantly.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace cynnl::vk {

class RetireQueue {
public:
    RetireQueue() = default;
    ~RetireQueue() { clear(); }

    RetireQueue(const RetireQueue&) = delete;
    RetireQueue& operator=(const RetireQueue&) = delete;
    RetireQueue(RetireQueue&& other) noexcept : entries_(std::move(other.entries_)) { other.entries_.clear(); }
    RetireQueue& operator=(RetireQueue&& other) noexcept {
        if (this != &other) {
            clear();
            entries_ = std::move(other.entries_);
            other.entries_.clear();
        }
        return *this;
    }

    // Takes ownership of `object` (must be an rvalue of a move-constructible type); it is destroyed
    // by the first collectGarbage(completed) with completed >= token.
    template <typename T>
        requires(!std::is_lvalue_reference_v<T> && std::is_move_constructible_v<std::remove_cvref_t<T>>)
    void retire(T&& object, uint64_t token) {
        entries_.push_back(Entry{token, std::make_unique<Holder<std::remove_cvref_t<T>>>(std::forward<T>(object))});
    }

    // Runs `fn()` (must not throw) instead of destroying an object, e.g. a raw vkDestroy* call.
    template <typename Fn>
        requires std::is_invocable_v<std::remove_cvref_t<Fn>&>
    void retireCallback(Fn&& fn, uint64_t token) {
        entries_.push_back(Entry{token, std::make_unique<CallbackHolder<std::remove_cvref_t<Fn>>>(std::forward<Fn>(fn))});
    }

    // Destroys, in retire order, every entry whose token <= completedToken. Returns how many.
    size_t collectGarbage(uint64_t completedToken) noexcept {
        const size_t initial = entries_.size();
        size_t kept = 0;
        size_t destroyed = 0;
        for (size_t i = 0; i < initial; ++i) {
            if (entries_[i].token <= completedToken) {
                std::unique_ptr<HolderBase> dying = std::move(entries_[i].holder);
                dying.reset(); // may push_back into entries_ (index-based access stays valid)
                ++destroyed;
            } else {
                if (kept != i) {
                    entries_[kept] = std::move(entries_[i]);
                }
                ++kept;
            }
        }
        // Entries retired by destructors during the loop follow the survivors, in order.
        for (size_t i = initial; i < entries_.size(); ++i) {
            entries_[kept++] = std::move(entries_[i]);
        }
        entries_.resize(kept);
        return destroyed;
    }

    // Destroys everything now, in retire order (including entries retired by those destructors).
    void clear() noexcept {
        while (!entries_.empty()) {
            (void)collectGarbage(UINT64_MAX);
        }
    }

    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

private:
    struct HolderBase {
        virtual ~HolderBase() = default;
    };
    template <typename T>
    struct Holder final : HolderBase {
        explicit Holder(T&& v) : value(std::move(v)) {}
        T value;
    };
    template <typename Fn>
    struct CallbackHolder final : HolderBase {
        explicit CallbackHolder(Fn&& f) : fn(std::move(f)) {}
        explicit CallbackHolder(const Fn& f) : fn(f) {}
        ~CallbackHolder() override { fn(); }
        Fn fn;
    };
    struct Entry {
        uint64_t token = 0;
        std::unique_ptr<HolderBase> holder;
    };

    std::vector<Entry> entries_;
};

} // namespace cynnl::vk
