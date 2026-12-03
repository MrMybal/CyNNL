// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/thread_pool.hpp"
#include "cynnl/core/types.hpp"

#include <atomic>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace cynnl;

namespace {

struct ThreadCountScope {
    explicit ThreadCountScope(uint32_t n) { setThreadCount(n); }
    ~ThreadCountScope() { setThreadCount(0); }
};

} // namespace

TEST_CASE("Thread pool: static partitioning identical to CyNNL 0.2") {
    ThreadCountScope scope(4);
    REQUIRE(threadCount() == 4u);

    CHECK(parallelWorkerCount(0) == 0u);
    CHECK(parallelWorkerCount(1023) == 1u);       // < 2 * minGrain
    CHECK(parallelWorkerCount(1024) == 2u);
    CHECK(parallelWorkerCount(10000) == 4u);
    CHECK(parallelWorkerCount(10000, 4000) == 3u);

    for (uint32_t count : {1u, 511u, 1024u, 1500u, 2049u, 10000u, 65537u}) {
        std::vector<std::atomic<uint32_t>> hits(count);
        std::vector<std::pair<uint32_t, uint32_t>> ranges(8, {0u, 0u});
        const uint32_t used = parallelFor(count, [&](uint32_t b, uint32_t e, uint32_t w) {
            ranges[w] = {b, e};
            for (uint32_t i = b; i < e; ++i) hits[i].fetch_add(1u);
        });
        CHECK(used == parallelWorkerCount(count));
        for (uint32_t i = 0; i < count; ++i) {
            REQUIRE(hits[i].load() == 1u);
        }
        // 0.2 formula: workers = min(hw, ceil(count / 512)), chunk = ceil(count / workers)
        if (used > 1u) {
            const uint32_t workers = std::min(4u, (count + 511u) / 512u);
            const uint32_t chunk = (count + workers - 1u) / workers;
            for (uint32_t w = 0; w < used; ++w) {
                CHECK(ranges[w].first == w * chunk);
                CHECK(ranges[w].second == std::min(count, (w + 1u) * chunk));
            }
        }
    }
}

TEST_CASE("Thread pool: nested calls run inline, exceptions propagate, reduce is deterministic") {
    ThreadCountScope scope(4);

    std::atomic<uint32_t> nestedInline{0};
    parallelFor(4096, [&](uint32_t, uint32_t, uint32_t) {
        CHECK(detail::inParallelRegion());
        uint32_t calls = 0;
        const uint32_t used = parallelFor(4096, [&](uint32_t b, uint32_t e, uint32_t w) {
            ++calls;
            CHECK(b == 0u);
            CHECK(e == 4096u);
            CHECK(w == 0u);
        });
        if (used == 1u && calls == 1u) nestedInline.fetch_add(1u);
    });
    CHECK(nestedInline.load() == 4u);
    CHECK_FALSE(detail::inParallelRegion());

    // The exception of the lowest failing chunk is rethrown after all chunks finished.
    std::atomic<uint32_t> finished{0};
    std::string caught;
    try {
        parallelFor(4096, [&](uint32_t, uint32_t, uint32_t w) {
            if (w == 3u || w == 1u) throw std::runtime_error("chunk " + std::to_string(w));
            finished.fetch_add(1u);
        });
    } catch (const std::runtime_error& e) {
        caught = e.what();
    }
    CHECK(caught == "chunk 1");
    CHECK(finished.load() == 2u);

    // The pool is still usable after an exception
    std::atomic<uint32_t> total{0};
    parallelFor(8192, [&](uint32_t b, uint32_t e, uint32_t) { total.fetch_add(e - b); });
    CHECK(total.load() == 8192u);

    // parallelReduce: chunk-ordered float sum, identical across runs and equal to the manual fold
    std::vector<float> values(100000);
    Rng rng(3);
    for (auto& v : values) v = rng.nextUniform(-1.0f, 1.0f);
    auto sumChunk = [&](uint32_t b, uint32_t e) {
        float s = 0.0f;
        for (uint32_t i = b; i < e; ++i) s += values[i];
        return s;
    };
    const float r0 = parallelReduce(static_cast<uint32_t>(values.size()), 0.0f, sumChunk,
                                    [](float a, float b) { return a + b; });
    for (int run = 0; run < 20; ++run) {
        const float r = parallelReduce(static_cast<uint32_t>(values.size()), 0.0f, sumChunk,
                                       [](float a, float b) { return a + b; });
        CHECK(r == r0);
    }
    const uint32_t used = parallelWorkerCount(static_cast<uint32_t>(values.size()));
    const uint32_t chunk = (static_cast<uint32_t>(values.size()) + used - 1u) / used;
    float manual = 0.0f;
    for (uint32_t w = 0; w < used; ++w) {
        manual += sumChunk(w * chunk, std::min<uint32_t>(static_cast<uint32_t>(values.size()), (w + 1) * chunk));
    }
    CHECK(r0 == manual);
}

TEST_CASE("Thread pool: concurrent external callers and resizing") {
    {
        ThreadCountScope scope(3);
        std::vector<std::thread> callers;
        std::atomic<uint64_t> grand{0};
        for (int t = 0; t < 6; ++t) {
            callers.emplace_back([&] {
                for (int rep = 0; rep < 50; ++rep) {
                    std::atomic<uint32_t> local{0};
                    parallelFor(5000, [&](uint32_t b, uint32_t e, uint32_t) { local.fetch_add(e - b); });
                    grand.fetch_add(local.load());
                }
            });
        }
        for (auto& c : callers) c.join();
        CHECK(grand.load() == 6ull * 50ull * 5000ull);
    }
    {
        ThreadCountScope scope(1);
        CHECK(threadCount() == 1u);
        CHECK(parallelWorkerCount(1u << 20) == 1u);
        uint32_t calls = 0;
        parallelFor(1u << 20, [&](uint32_t, uint32_t, uint32_t) { ++calls; });
        CHECK(calls == 1u);
    }
    CHECK(threadCount() >= 1u);
}
