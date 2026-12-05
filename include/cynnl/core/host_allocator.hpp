// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Host (CPU) memory of CyNNL's long-lived objects (v0.4, handoff request 8).
//
// The parameters, EMA copies, FP16 copies and optimizer moments of a CpuNetwork, and the CPU side of
// a VkNetwork, live in cynnl::Vector<T> (std::vector with HostAllocator<T>) and in objects whose
// operator new goes through the same functions. A host routes them to its own allocator:
//
//     cynnl::HostAllocatorCallbacks cb{&myHeap, &MyHeap::alloc, &MyHeap::free};
//     cynnl::setHostAllocator(&cb);          // before creating CyNNL objects
//     ...
//     cynnl::hostMemoryStats().allocatedBytes // bytes CyNNL holds now (0 once everything is gone)
//
// Every block remembers the callbacks that allocated it and is freed through them, so changing the
// allocator while objects live is safe (the old callbacks must stay callable until their blocks are
// freed). Short-lived scratch memory of a single call (staging images, temporary vectors) still uses
// the global operator new and is released before the call returns.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace cynnl {

struct HostAllocatorCallbacks {
    void* userData = nullptr;
    // Returns `bytes` bytes aligned to `alignment` (a power of two), or nullptr.
    void* (*allocate)(void* userData, size_t bytes, size_t alignment) = nullptr;
    // Frees a block returned by allocate (same bytes and alignment).
    void (*free)(void* userData, void* memory, size_t bytes, size_t alignment) = nullptr;
};

// nullptr (or callbacks with a null function) restores the default (::operator new / delete).
// The callbacks are copied.
void setHostAllocator(const HostAllocatorCallbacks* callbacks) noexcept;

struct HostMemoryStats {
    uint64_t allocatedBytes = 0;   // bytes of the blocks alive now (as requested, without headers)
    uint64_t peakBytes = 0;        // highest allocatedBytes since the program started
    uint64_t allocationCount = 0;  // blocks alive now
    uint64_t totalAllocations = 0; // blocks ever allocated
};
[[nodiscard]] HostMemoryStats hostMemoryStats() noexcept;

// Throws std::bad_alloc when the allocator returns nullptr (like operator new).
[[nodiscard]] void* hostAllocate(size_t bytes, size_t alignment = alignof(std::max_align_t));
void hostFree(void* memory) noexcept;

template <typename T>
struct HostAllocator {
    using value_type = T;

    HostAllocator() noexcept = default;
    template <typename U>
    HostAllocator(const HostAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(hostAllocate(n * sizeof(T), alignof(T)));
    }
    void deallocate(T* p, size_t) noexcept { hostFree(p); }

    template <typename U>
    bool operator==(const HostAllocator<U>&) const noexcept { return true; }
};

template <typename T>
using Vector = std::vector<T, HostAllocator<T>>;

// Base class whose operator new / delete use the host allocator.
struct HostAllocated {
    static void* operator new(size_t bytes) { return hostAllocate(bytes); }
    static void* operator new(size_t bytes, std::align_val_t al) { return hostAllocate(bytes, static_cast<size_t>(al)); }
    static void operator delete(void* p) noexcept { hostFree(p); }
    static void operator delete(void* p, std::align_val_t) noexcept { hostFree(p); }
};

} // namespace cynnl
