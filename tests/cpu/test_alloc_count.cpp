// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Replaces the global allocation functions for the whole test executable. Allocations are
// only COUNTED while g_countAllocations is set, so the other tests are unaffected.

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#include <vector>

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
    return std::aligned_alloc(a, ((size == 0 ? 1 : size) + a - 1) / a * a);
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

using namespace cynnl;

TEST_CASE("CpuInferWorkspace inference performs zero heap allocations") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(9, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 10)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeComposite(3, {
            {0, EncodingConfig::makeFrequency(2, 3, true)},
            {2, EncodingConfig::makeOneBlob(1, 8)}}, false)}}, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.networkCount = 3;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    const auto& net = netRes.value();

    constexpr uint32_t kMaxBatch = 1500;
    constexpr uint32_t N = 5000; // > maxBatch: exercises chunking
    auto wsRes = CpuInferWorkspace::create(net, kMaxBatch);
    REQUIRE(wsRes.ok());
    auto& ws = wsRes.value();

    std::vector<float> in(N * 9), out(N * 3), ref(N * 3);
    std::vector<uint32_t> ids(N);
    Rng rng(1);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& id : ids) id = rng.nextU32() % 3u;

    const CpuPrecisionMode modes[] = {CpuPrecisionMode::Fp32, CpuPrecisionMode::Fp16Emulated,
                                      CpuPrecisionMode::Int8Dp4aEmulated};
    uint64_t allocations = 0;
    bool allOk = true;
    g_allocationCount.store(0);
    g_largeAllocationCount.store(0);
    g_countAllocations.store(true);
    for (auto mode : modes) {
        allOk = allOk && net.infer(in, out, N, ws, true, 2, mode).ok();
        allOk = allOk && net.inferMultiNetwork(in, ids, out, N, ws, false, mode).ok();
    }
    g_countAllocations.store(false);
    allocations = g_allocationCount.load();

    CHECK(allOk);
#if defined(_MSC_VER) && defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL > 0
    // MSVC debug iterators allocate a 16-byte container proxy for every std::string (Status
    // carries one). Those are an artifact of the Debug STL: only larger allocations count.
    INFO("allocations including debug proxies: " << allocations);
    CHECK(g_largeAllocationCount.load() == 0u);
#else
    CHECK(allocations == 0u);
#endif

    // Sanity: the counter does see allocations
    g_allocationCount.store(0);
    g_countAllocations.store(true);
    net.infer(in, ref, N, true, CpuPrecisionMode::Fp32, 2); // workspace-free path allocates
    g_countAllocations.store(false);
    CHECK(g_allocationCount.load() > 0u);
}
