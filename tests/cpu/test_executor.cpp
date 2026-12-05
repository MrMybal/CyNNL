// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// v0.4: host-provided parallel executor (executor.hpp). With an executor installed, CyNNL creates
// no thread, runs every chunk on the host's threads, and gives the same bits as its own pool.

#include <doctest/doctest.h>

#include "cynnl/core/executor.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <atomic>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace cynnl;

namespace {

// A minimal host task system: two worker threads plus the caller, tasks handed out by an atomic.
class TestExecutor final : public IParallelExecutor {
public:
    explicit TestExecutor(uint32_t concurrency) : concurrency_(concurrency) {}

    void run(uint32_t taskCount, TaskFn task, void* context) override {
        runs.fetch_add(1u);
        tasks.fetch_add(taskCount);
        std::atomic<uint32_t> next{0u};
        auto work = [&] {
            {
                std::lock_guard<std::mutex> lock(mutex);
                threadIds.insert(std::this_thread::get_id());
            }
            for (uint32_t t = next.fetch_add(1u); t < taskCount; t = next.fetch_add(1u)) {
                task(context, t);
            }
        };
        std::thread a(work);
        std::thread b(work);
        work();
        a.join();
        b.join();
    }

    [[nodiscard]] uint32_t concurrency() const noexcept override { return concurrency_; }

    std::atomic<uint32_t> runs{0u};
    std::atomic<uint32_t> tasks{0u};
    std::mutex mutex;
    std::set<std::thread::id> threadIds;

private:
    uint32_t concurrency_;
};

struct ExecutorScope {
    explicit ExecutorScope(IParallelExecutor* e) { setParallelExecutor(e); }
    ~ExecutorScope() { setParallelExecutor(nullptr); }
};

struct ThreadCountScope {
    explicit ThreadCountScope(uint32_t n) { setThreadCount(n); }
    ~ThreadCountScope() { setThreadCount(0); }
};

bool sameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Trains a small network for a few steps and returns its master parameters.
std::vector<float> trainSmallNetwork() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeHashGrid3D(6, 2, 4, 1.8f, 12);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.seed = 7;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    CpuNetwork net = std::move(netRes).value();

    constexpr uint32_t kN = 4096;
    std::vector<float> in(static_cast<size_t>(kN) * 3u);
    std::vector<float> target(static_cast<size_t>(kN) * 3u);
    Rng rng(11);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& x : target) x = rng.nextUniform(0.0f, 1.0f);
    for (int step = 0; step < 3; ++step) {
        REQUIRE(net.tryTrainStep(in, target, kN).ok());
    }
    return std::vector<float>(net.mlpMasterParams().begin(), net.mlpMasterParams().end());
}

} // namespace

TEST_CASE("Executor: no CyNNL thread, every chunk on the host's threads, exceptions propagate") {
    shutdownThreadPool();
    REQUIRE_FALSE(threadPoolRunning());

    TestExecutor executor(4);
    ExecutorScope scope(&executor);
    CHECK(parallelExecutor() == &executor);
    CHECK(threadCount() == 4u); // concurrency() when setThreadCount() fixed nothing

    std::vector<std::atomic<uint32_t>> hits(10000);
    const uint32_t used = parallelFor(10000u, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) hits[i].fetch_add(1u);
    });
    CHECK(used == 4u);
    for (auto& h : hits) {
        REQUIRE(h.load() == 1u);
    }
    CHECK(executor.runs.load() == 1u);
    CHECK(executor.tasks.load() == 4u);
    CHECK_FALSE(threadPoolRunning());

    // Nested calls run inline (no second run()), and the lowest failing chunk's exception wins.
    executor.runs = 0u;
    bool caught = false;
    try {
        parallelFor(10000u, [&](uint32_t b, uint32_t, uint32_t w) {
            parallelFor(4096u, [](uint32_t, uint32_t, uint32_t) {});
            if (w >= 1u) {
                throw std::runtime_error("chunk " + std::to_string(w) + " at " + std::to_string(b));
            }
        });
    } catch (const std::runtime_error& e) {
        caught = true;
        CHECK(std::string(e.what()).rfind("chunk 1 ", 0) == 0);
    }
    CHECK(caught);
    CHECK(executor.runs.load() == 1u);

    // Warming the pool up does nothing while an executor is installed.
    detail::warmUpThreadPool();
    CHECK_FALSE(threadPoolRunning());
}

TEST_CASE("Executor: CPU training gives the same bits as CyNNL's own pool for the same chunk count") {
    ThreadCountScope fixed(4);
    shutdownThreadPool();
    const std::vector<float> withPool = trainSmallNetwork();
    CHECK(threadPoolRunning());

    TestExecutor executor(16); // concurrency ignored: setThreadCount(4) fixes the chunks
    std::vector<float> withExecutor;
    {
        ExecutorScope scope(&executor);
        CHECK_FALSE(threadPoolRunning()); // installing an executor stops CyNNL's pool
        withExecutor = trainSmallNetwork();
        CHECK_FALSE(threadPoolRunning());
    }
    CHECK(executor.runs.load() > 0u);
    CHECK(executor.threadIds.size() > 1u);
    CHECK(sameBits(withPool, withExecutor));
}

TEST_CASE("Thread pool: shutdownThreadPool frees the pool, the next call starts it again") {
    ThreadCountScope fixed(4);
    parallelFor(10000u, [](uint32_t, uint32_t, uint32_t) {});
    CHECK(threadPoolRunning());
    shutdownThreadPool();
    CHECK_FALSE(threadPoolRunning());
    shutdownThreadPool(); // no pool: nothing to do
    setThreadCount(3);    // resizing never starts the pool
    CHECK_FALSE(threadPoolRunning());
    std::atomic<uint32_t> sum{0u};
    parallelFor(10000u, [&](uint32_t b, uint32_t e, uint32_t) { sum.fetch_add(e - b); });
    CHECK(sum.load() == 10000u);
    CHECK(threadPoolRunning());
    shutdownThreadPool();
}
