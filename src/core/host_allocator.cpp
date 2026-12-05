// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/host_allocator.hpp"

#include <atomic>
#include <cstring>
#include <mutex>

namespace cynnl {

namespace {

// Header in front of every block: who allocated it, and how to give it back.
struct BlockHeader {
    HostAllocatorCallbacks callbacks; // copy of the allocator at allocation time ({} = default)
    void* base;                       // what the allocator returned
    size_t totalBytes;                // what was requested from the allocator
    size_t alignment;                 // alignment requested from the allocator
    size_t userBytes;                 // what the caller asked for (statistics)
};

std::mutex g_mutex;
HostAllocatorCallbacks g_callbacks{};

std::atomic<uint64_t> g_allocated{0};
std::atomic<uint64_t> g_peak{0};
std::atomic<uint64_t> g_count{0};
std::atomic<uint64_t> g_total{0};

HostAllocatorCallbacks current() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_callbacks;
}

size_t roundUp(size_t v, size_t a) noexcept { return (v + a - 1u) & ~(a - 1u); }

} // namespace

void setHostAllocator(const HostAllocatorCallbacks* callbacks) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (callbacks != nullptr && callbacks->allocate != nullptr && callbacks->free != nullptr) {
        g_callbacks = *callbacks;
    } else {
        g_callbacks = HostAllocatorCallbacks{};
    }
}

HostMemoryStats hostMemoryStats() noexcept {
    HostMemoryStats s;
    s.allocatedBytes = g_allocated.load(std::memory_order_relaxed);
    s.peakBytes = g_peak.load(std::memory_order_relaxed);
    s.allocationCount = g_count.load(std::memory_order_relaxed);
    s.totalAllocations = g_total.load(std::memory_order_relaxed);
    return s;
}

void* hostAllocate(size_t bytes, size_t alignment) {
    if (alignment < alignof(BlockHeader)) {
        alignment = alignof(BlockHeader);
    }
    if ((alignment & (alignment - 1u)) != 0u) {
        throw std::bad_alloc();
    }
    // [padding][BlockHeader][user block aligned to `alignment`]
    const size_t headerSpace = roundUp(sizeof(BlockHeader), alignment);
    const size_t total = headerSpace + (bytes == 0u ? 1u : bytes);
    const HostAllocatorCallbacks cb = current();
    void* base = nullptr;
    if (cb.allocate != nullptr) {
        base = cb.allocate(cb.userData, total, alignment);
    } else {
        base = ::operator new(total, std::align_val_t(alignment), std::nothrow);
    }
    if (base == nullptr) {
        throw std::bad_alloc();
    }
    auto* user = static_cast<std::byte*>(base) + headerSpace;
    BlockHeader h{cb, base, total, alignment, bytes};
    std::memcpy(user - sizeof(BlockHeader), &h, sizeof(BlockHeader));

    const uint64_t now = g_allocated.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    uint64_t peak = g_peak.load(std::memory_order_relaxed);
    while (now > peak && !g_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
    g_count.fetch_add(1u, std::memory_order_relaxed);
    g_total.fetch_add(1u, std::memory_order_relaxed);
    return user;
}

void hostFree(void* memory) noexcept {
    if (memory == nullptr) {
        return;
    }
    BlockHeader h{};
    std::memcpy(&h, static_cast<std::byte*>(memory) - sizeof(BlockHeader), sizeof(BlockHeader));
    g_allocated.fetch_sub(h.userBytes, std::memory_order_relaxed);
    g_count.fetch_sub(1u, std::memory_order_relaxed);
    if (h.callbacks.free != nullptr) {
        h.callbacks.free(h.callbacks.userData, h.base, h.totalBytes, h.alignment);
    } else {
        ::operator delete(h.base, std::align_val_t(h.alignment));
    }
}

} // namespace cynnl
