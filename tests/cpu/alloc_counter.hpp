// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Heap allocation counter of test_alloc_count.cpp (v0.4.1).
//
// CyNNL's own implementation, alloc_counter_new_delete.cpp, replaces the global operator new and
// operator delete of the test executable. A host that already replaces them (an engine that counts
// all its memory) leaves that file out and implements these two functions over its own counter.

#pragma once

#include <cstdint>

namespace cynnl::test {

struct AllocationCount {
    uint64_t all = 0;   // every allocation made while counting
    uint64_t large = 0; // the ones larger than 32 bytes
};

// Starts counting the allocations of every thread from zero.
void beginAllocationCount() noexcept;
// Stops counting and returns what was counted since beginAllocationCount().
AllocationCount endAllocationCount() noexcept;

} // namespace cynnl::test
