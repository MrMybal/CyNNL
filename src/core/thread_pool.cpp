// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/thread_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>

namespace cynnl {

namespace {

constexpr uint32_t kMaxThreads = 256u;

thread_local bool t_inParallelRegion = false;

std::atomic<uint32_t> g_requestedThreads{0u}; // 0 = automatic

uint32_t automaticThreadCount() noexcept {
    static const uint32_t value = []() noexcept {
        uint32_t n = 0u;
#if defined(_MSC_VER)
        char* env = nullptr;
        size_t len = 0;
        if (_dupenv_s(&env, &len, "CYNNL_THREADS") == 0 && env != nullptr) {
            n = static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
            std::free(env);
        }
#else
        if (const char* env = std::getenv("CYNNL_THREADS")) {
            n = static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
        }
#endif
        if (n == 0u) {
            n = std::thread::hardware_concurrency();
        }
        return std::clamp(n, 1u, kMaxThreads);
    }();
    return value;
}

struct RegionGuard {
    bool previous;
    RegionGuard() noexcept : previous(t_inParallelRegion) { t_inParallelRegion = true; }
    ~RegionGuard() { t_inParallelRegion = previous; }
};

class ThreadPool {
public:
    // Runs a job; numTasks >= 1. Task t is executed by participant (t % participants).
    void run(uint32_t numTasks, detail::ParallelTaskFn fn, void* ctx) {
        std::unique_lock<std::mutex> dispatch(dispatchMutex_);
        ensureStarted();

        const uint32_t participants = static_cast<uint32_t>(threads_.size()) + 1u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            fn_ = fn;
            ctx_ = ctx;
            numTasks_ = numTasks;
            participants_ = participants;
            pending_ = numTasks;
            errorIndex_ = UINT32_MAX;
            error_ = nullptr;
            ++generation_;
        }
        if (participants > 1u && numTasks > 1u) {
            workCv_.notify_all();
        }

        {
            RegionGuard guard;
            runShare(0u, fn, ctx, numTasks, participants);
        }

        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(mutex_);
            doneCv_.wait(lk, [&] { return pending_ == 0u; });
            err = error_;
            error_ = nullptr;
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }

    void resize() {
        std::lock_guard<std::mutex> dispatch(dispatchMutex_);
        stopWorkers();
    }

    void warmUp() {
        std::lock_guard<std::mutex> dispatch(dispatchMutex_);
        ensureStarted();
    }

private:
    // Requires dispatchMutex_.
    void ensureStarted() {
        const uint32_t wanted = threadCount();
        if (started_ && threads_.size() + 1u == wanted) {
            return;
        }
        stopWorkers();
        uint64_t startGeneration = 0;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_ = false;
            startGeneration = generation_;
        }
        threads_.reserve(wanted - 1u);
        for (uint32_t w = 1; w < wanted; ++w) {
            threads_.emplace_back([this, w, startGeneration] { workerLoop(w, startGeneration); });
        }
        started_ = true;
    }

    // Requires dispatchMutex_.
    void stopWorkers() {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_ = true;
        }
        workCv_.notify_all();
        for (auto& t : threads_) {
            t.join();
        }
        threads_.clear();
        started_ = false;
    }

    void runShare(uint32_t participant, detail::ParallelTaskFn fn, void* ctx,
                  uint32_t numTasks, uint32_t participants) {
        for (uint32_t t = participant; t < numTasks; t += participants) {
            try {
                fn(ctx, t);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mutex_);
                if (t < errorIndex_) {
                    errorIndex_ = t;
                    error_ = std::current_exception();
                }
            }
            std::lock_guard<std::mutex> lk(mutex_);
            if (--pending_ == 0u) {
                doneCv_.notify_one();
            }
        }
    }

    void workerLoop(uint32_t participant, uint64_t seen) {
        t_inParallelRegion = true;
        for (;;) {
            detail::ParallelTaskFn fn = nullptr;
            void* ctx = nullptr;
            uint32_t numTasks = 0;
            uint32_t participants = 1;
            {
                std::unique_lock<std::mutex> lk(mutex_);
                workCv_.wait(lk, [&] { return stop_ || generation_ != seen; });
                if (stop_) {
                    return;
                }
                // A job cannot complete without this participant's tasks, so a skipped
                // generation never contained work for it: always take the current job.
                seen = generation_;
                fn = fn_;
                ctx = ctx_;
                numTasks = numTasks_;
                participants = participants_;
            }
            runShare(participant, fn, ctx, numTasks, participants);
        }
    }

    std::mutex dispatchMutex_; // serializes jobs and pool (re)starts
    std::mutex mutex_;         // protects the job state below
    std::condition_variable workCv_;
    std::condition_variable doneCv_;
    std::vector<std::thread> threads_;
    bool started_ = false;
    bool stop_ = false;
    uint64_t generation_ = 0;
    detail::ParallelTaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
    uint32_t numTasks_ = 0;
    uint32_t participants_ = 1;
    uint32_t pending_ = 0;
    uint32_t errorIndex_ = UINT32_MAX;
    std::exception_ptr error_;
};

ThreadPool& pool() {
    // Intentionally leaked: worker threads must never be joined during static destruction.
    static ThreadPool* instance = new ThreadPool();
    return *instance;
}

} // namespace

void setThreadCount(uint32_t count) {
    if (t_inParallelRegion) {
        return;
    }
    g_requestedThreads.store(std::min(count, kMaxThreads), std::memory_order_relaxed);
    pool().resize();
}

uint32_t threadCount() noexcept {
    const uint32_t requested = g_requestedThreads.load(std::memory_order_relaxed);
    return requested != 0u ? requested : automaticThreadCount();
}

namespace detail {

void runParallelTasks(uint32_t numTasks, ParallelTaskFn fn, void* context) {
    if (numTasks == 0u) {
        return;
    }
    if (numTasks == 1u || t_inParallelRegion) {
        RegionGuard guard;
        for (uint32_t t = 0; t < numTasks; ++t) {
            fn(context, t);
        }
        return;
    }
    pool().run(numTasks, fn, context);
}

bool inParallelRegion() noexcept {
    return t_inParallelRegion;
}

void warmUpThreadPool() {
    if (!t_inParallelRegion) {
        pool().warmUp();
    }
}

} // namespace detail

} // namespace cynnl
