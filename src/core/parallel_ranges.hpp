// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Element-wise loops over large arrays, split over the threads of parallelFor (private header).

#pragma once

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>

namespace cynnl::detail {

// Calls fn(begin, end) over ranges that cover [0, count) exactly once. fn must treat every element
// on its own and never throw: the result then depends neither on the ranges nor on the threads.
// Arrays below two grains run inline. When the threads cannot be started, everything runs on the
// calling thread.
template <typename Fn>
void forEachRange(size_t count, const Fn& fn) noexcept {
    constexpr size_t kBlock = 4096u;          // elements; ranges start on a block
    constexpr uint32_t kGrainInBlocks = 4u;   // 16384 elements per range at least
    const size_t blocks = (count + kBlock - 1u) / kBlock;
    if (blocks < 2u * kGrainInBlocks || blocks > UINT32_MAX) {
        fn(size_t{0}, count);
        return;
    }
    std::atomic<bool> started{false};
    try {
        parallelFor(static_cast<uint32_t>(blocks), [&](uint32_t begin, uint32_t end, uint32_t) {
            started.store(true, std::memory_order_relaxed);
            fn(begin * kBlock, std::min(count, end * kBlock));
        }, kGrainInBlocks);
    } catch (...) {
        if (started.load(std::memory_order_relaxed)) {
            std::terminate(); // a host executor that broke its contract: some elements are done, some not
        }
        fn(size_t{0}, count);
    }
}

inline void fillZero(std::span<float> values) noexcept {
    forEachRange(values.size(), [&](size_t begin, size_t end) {
        std::fill(values.data() + begin, values.data() + end, 0.0f);
    });
}

} // namespace cynnl::detail
