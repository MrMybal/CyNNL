// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/thread_pool.hpp"

#include "cynnl/core/executor.hpp"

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
std::atomic<IParallelExecutor*> g_executor{nullptr};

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

// CyNNL's own pool: created on the first parallel call without an executor, freed by
// shutdownThreadPool() or by installing an executor. A process that ends without either keeps it:
// worker threads must never be joined during static destruction (DLL loader lock, destroyed
// globals), so the pool is intentionally not destroyed then.
std::mutex g_poolMutex;
std::atomic<ThreadPool*> g_pool{nullptr};

ThreadPool& pool() {
    if (ThreadPool* p = g_pool.load(std::memory_order_acquire)) {
        return *p;
    }
    std::lock_guard<std::mutex> lock(g_poolMutex);
    ThreadPool* p = g_pool.load(std::memory_order_relaxed);
    if (p == nullptr) {
        p = new ThreadPool();
        g_pool.store(p, std::memory_order_release);
    }
    return *p;
}

void destroyPool() {
    std::lock_guard<std::mutex> lock(g_poolMutex);
    ThreadPool* p = g_pool.exchange(nullptr, std::memory_order_acq_rel);
    if (p != nullptr) {
        p->resize(); // joins the workers
        delete p;
    }
}

// One parallel call on the host's executor: tasks never throw; the exception of the lowest failing
// task is kept and rethrown by the caller.
struct ExecutorJob {
    detail::ParallelTaskFn fn = nullptr;
    void* context = nullptr;
    std::mutex mutex;
    uint32_t errorIndex = UINT32_MAX;
    std::exception_ptr error;
};

void executorTask(void* job, uint32_t taskIndex) noexcept {
    auto& j = *static_cast<ExecutorJob*>(job);
    RegionGuard guard;
    try {
        j.fn(j.context, taskIndex);
    } catch (...) {
        std::lock_guard<std::mutex> lk(j.mutex);
        if (taskIndex < j.errorIndex) {
            j.errorIndex = taskIndex;
            j.error = std::current_exception();
        }
    }
}

} // namespace

void setThreadCount(uint32_t count) {
    if (t_inParallelRegion) {
        return;
    }
    g_requestedThreads.store(std::min(count, kMaxThreads), std::memory_order_relaxed);
    if (ThreadPool* p = g_pool.load(std::memory_order_acquire)) {
        p->resize(); // restarted lazily with the new size
    }
}

uint32_t threadCount() noexcept {
    const uint32_t requested = g_requestedThreads.load(std::memory_order_relaxed);
    if (requested != 0u) {
        return requested;
    }
    if (const IParallelExecutor* executor = g_executor.load(std::memory_order_acquire)) {
        return std::clamp(executor->concurrency(), 1u, kMaxThreads);
    }
    return automaticThreadCount();
}

void setParallelExecutor(IParallelExecutor* executor) {
    g_executor.store(executor, std::memory_order_release);
    if (executor != nullptr) {
        destroyPool();
    }
}

IParallelExecutor* parallelExecutor() noexcept {
    return g_executor.load(std::memory_order_acquire);
}

void shutdownThreadPool() {
    if (!t_inParallelRegion) {
        destroyPool();
    }
}

bool threadPoolRunning() noexcept {
    return g_pool.load(std::memory_order_acquire) != nullptr;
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
    if (IParallelExecutor* executor = g_executor.load(std::memory_order_acquire)) {
        ExecutorJob job;
        job.fn = fn;
        job.context = context;
        executor->run(numTasks, &executorTask, &job);
        if (job.error) {
            std::rethrow_exception(job.error);
        }
        return;
    }
    pool().run(numTasks, fn, context);
}

bool inParallelRegion() noexcept {
    return t_inParallelRegion;
}

void warmUpThreadPool() {
    if (!t_inParallelRegion && g_executor.load(std::memory_order_acquire) == nullptr) {
        pool().warmUp();
    }
}

} // namespace detail

} // namespace cynnl
