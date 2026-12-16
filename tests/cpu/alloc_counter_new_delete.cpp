// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// alloc_counter.hpp over replaced global allocation functions, for the whole test executable.
// Allocations are only COUNTED between beginAllocationCount() and endAllocationCount(), so the
// other tests are unaffected. A host that replaces operator new itself leaves this file out
// (docs/BuildManifest.md).

#include "alloc_counter.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {

std::atomic<bool> g_countAllocations{false};
std::atomic<uint64_t> g_allocationCount{0};
std::atomic<uint64_t> g_largeAllocationCount{0}; // > 32 bytes

void countAllocation(std::size_t size) noexcept {
    if (g_countAllocations.load(std::memory_order_relaxed)) {
        g_allocationCount.fetch_add(1u, std::memory_order_relaxed);
        if (size > 32u) {
            g_largeAllocationCount.fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

void* countedAlloc(std::size_t size) {
    countAllocation(size);
    return std::malloc(size == 0 ? 1 : size);
}

void* countedAlignedAlloc(std::size_t size, std::align_val_t align) {
    countAllocation(size);
#if defined(_MSC_VER)
    return _aligned_malloc(size == 0 ? 1 : size, static_cast<std::size_t>(align));
#else
    const std::size_t a = static_cast<std::size_t>(align);
    const std::size_t rounded = ((size == 0 ? 1 : size) + a - 1) / a * a;
#if defined(__ANDROID__) && __ANDROID_API__ < 28
    // Bionic has aligned_alloc from API 28 only.
    void* block = nullptr;
    return posix_memalign(&block, a < sizeof(void*) ? sizeof(void*) : a, rounded) == 0 ? block : nullptr;
#else
    return std::aligned_alloc(a, rounded);
#endif
#endif
}

void countedAlignedFree(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

namespace cynnl::test {

void beginAllocationCount() noexcept {
    g_allocationCount.store(0);
    g_largeAllocationCount.store(0);
    g_countAllocations.store(true);
}

AllocationCount endAllocationCount() noexcept {
    g_countAllocations.store(false);
    return {g_allocationCount.load(), g_largeAllocationCount.load()};
}

} // namespace cynnl::test

void* operator new(std::size_t size) {
    if (void* p = countedAlloc(size)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    if (void* p = countedAlloc(size)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return countedAlloc(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return countedAlloc(size); }
void* operator new(std::size_t size, std::align_val_t a) {
    if (void* p = countedAlignedAlloc(size, a)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t a) {
    if (void* p = countedAlignedAlloc(size, a)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t size, std::align_val_t a, const std::nothrow_t&) noexcept {
    return countedAlignedAlloc(size, a);
}
void* operator new[](std::size_t size, std::align_val_t a, const std::nothrow_t&) noexcept {
    return countedAlignedAlloc(size, a);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { countedAlignedFree(p); }
void operator delete[](void* p, std::align_val_t) noexcept { countedAlignedFree(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { countedAlignedFree(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { countedAlignedFree(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { countedAlignedFree(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { countedAlignedFree(p); }
