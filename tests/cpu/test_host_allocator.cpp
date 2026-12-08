// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// v0.4: host allocator for CyNNL's long-lived CPU memory (host_allocator.hpp, handoff request 8).
// A CpuNetwork's containers go through the installed callbacks, the statistics return to their
// starting point once the network is destroyed, every block is freed through the callbacks that
// allocated it (even after the allocator changed), and a network trains to the same bits whatever
// the allocator.

#include <doctest/doctest.h>

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

using namespace cynnl;

namespace {

struct CountingHeap {
    std::mutex mutex;
    uint64_t liveBytes = 0;
    uint64_t liveBlocks = 0;
    uint64_t allocations = 0;
    uint64_t badFrees = 0;

    static void* allocate(void* user, size_t bytes, size_t alignment) {
        auto* heap = static_cast<CountingHeap*>(user);
        void* p = ::operator new(bytes, std::align_val_t(alignment), std::nothrow);
        if (p != nullptr) {
            std::lock_guard<std::mutex> lock(heap->mutex);
            heap->liveBytes += bytes;
            ++heap->liveBlocks;
            ++heap->allocations;
        }
        return p;
    }
    static void free(void* user, void* memory, size_t bytes, size_t alignment) {
        auto* heap = static_cast<CountingHeap*>(user);
        {
            std::lock_guard<std::mutex> lock(heap->mutex);
            if (heap->liveBlocks == 0u || heap->liveBytes < bytes) {
                ++heap->badFrees;
            } else {
                heap->liveBytes -= bytes;
                --heap->liveBlocks;
            }
        }
        ::operator delete(memory, std::align_val_t(alignment));
    }
    HostAllocatorCallbacks callbacks() { return HostAllocatorCallbacks{this, &allocate, &free}; }
};

// Restores the default allocator even when a check fails.
struct AllocatorScope {
    explicit AllocatorScope(const HostAllocatorCallbacks* cb) { setHostAllocator(cb); }
    ~AllocatorScope() { setHostAllocator(nullptr); }
    AllocatorScope(const AllocatorScope&) = delete;
    AllocatorScope& operator=(const AllocatorScope&) = delete;
};

NetworkConfig smallConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
        {3, EncodingConfig::makeFrequency(2, 2)},
    }, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 1;
    cfg.mlp.outputDim = 2;
    cfg.networkCount = 1;
    cfg.seed = 31;
    return cfg;
}

std::vector<float> trainAndRead(const NetworkConfig& cfg) {
    auto net = CpuNetwork::create(cfg);
    REQUIRE(net.ok());
    constexpr uint32_t n = 64;
    std::vector<float> in(n * 5u), target(n * 2u);
    Rng rng(5);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& y : target) y = rng.nextUniform(0.0f, 1.0f);
    for (int step = 0; step < 3; ++step) {
        (void)net.value().trainStep(in, target, n);
    }
    return {net.value().mlpMasterParams().begin(), net.value().mlpMasterParams().end()};
}

} // namespace

TEST_CASE("v0.4 host allocator: a CpuNetwork's memory goes through the callbacks and comes back") {
    CountingHeap heap;
    const HostMemoryStats before = hostMemoryStats();
    {
        const HostAllocatorCallbacks cb = heap.callbacks();
        AllocatorScope scope(&cb);
        {
            auto net = CpuNetwork::create(smallConfig());
            REQUIRE(net.ok());
            const HostMemoryStats during = hostMemoryStats();
            CHECK(during.allocatedBytes > before.allocatedBytes);
            CHECK(during.allocationCount > before.allocationCount);
            CHECK(heap.liveBlocks > 0u);
            // At least the MLP master parameters live in host-allocated memory.
            CHECK(heap.liveBytes >= net.value().mlpMasterParams().size() * sizeof(float));
        }
        CHECK(heap.liveBlocks == 0u);
        CHECK(heap.liveBytes == 0u);
    }
    const HostMemoryStats after = hostMemoryStats();
    CHECK(after.allocatedBytes == before.allocatedBytes);
    CHECK(after.allocationCount == before.allocationCount);
    CHECK(after.peakBytes >= after.allocatedBytes);
    CHECK(heap.allocations > 0u);
    CHECK(heap.badFrees == 0u);
}

TEST_CASE("v0.4 host allocator: blocks are freed by the allocator that made them") {
    CountingHeap first, second;
    const HostAllocatorCallbacks cbFirst = first.callbacks();
    const HostAllocatorCallbacks cbSecond = second.callbacks();
    {
        AllocatorScope scope(&cbFirst);
        {
            Vector<float> a(1000, 1.0f);       // from `first`
            setHostAllocator(&cbSecond);
            Vector<float> b(500, 2.0f);        // from `second`
            const uint64_t firstBytes = first.liveBytes;
            CHECK(firstBytes >= 1000u * sizeof(float));
            CHECK(second.liveBytes >= 500u * sizeof(float));
            a = Vector<float>();              // back to `first`, although `second` is installed
            CHECK(first.liveBytes < firstBytes);
            setHostAllocator(nullptr);
            const uint64_t secondBytes = second.liveBytes;
            b.clear();
            b.shrink_to_fit();                 // back to `second`, although the default is installed
            CHECK(second.liveBytes < secondBytes);
            // A Debug STL can retain allocator-owned iterator proxies in empty vectors.
            // Destruction must return those blocks through their original callbacks too.
        }
        CHECK(first.liveBlocks == 0u);
        CHECK(first.liveBytes == 0u);
        CHECK(second.liveBlocks == 0u);
        CHECK(second.liveBytes == 0u);
    }
    CHECK(first.badFrees == 0u);
    CHECK(second.badFrees == 0u);
}

TEST_CASE("v0.4 host allocator: alignment and statistics of raw blocks") {
    const HostMemoryStats before = hostMemoryStats();
    void* p = hostAllocate(100, 256);
    REQUIRE(p != nullptr);
    CHECK((reinterpret_cast<uintptr_t>(p) % 256u) == 0u);
    std::memset(p, 0xAB, 100);
    CHECK(hostMemoryStats().allocatedBytes == before.allocatedBytes + 100u);
    CHECK(hostMemoryStats().totalAllocations == before.totalAllocations + 1u);
    hostFree(p);
    hostFree(nullptr);
    CHECK(hostMemoryStats().allocatedBytes == before.allocatedBytes);
}

TEST_CASE("v0.4 host allocator: training gives the same bits with any allocator") {
    const NetworkConfig cfg = smallConfig();
    const std::vector<float> reference = trainAndRead(cfg);
    CountingHeap heap;
    const HostAllocatorCallbacks cb = heap.callbacks();
    std::vector<float> routed;
    {
        AllocatorScope scope(&cb);
        routed = trainAndRead(cfg);
    }
    REQUIRE(routed.size() == reference.size());
    CHECK(std::memcmp(routed.data(), reference.data(), reference.size() * sizeof(float)) == 0);
    CHECK(heap.liveBlocks == 0u);
}
