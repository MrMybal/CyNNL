// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Host-provided parallel executor (v0.4).
//
// CyNNL's CPU reference (encodings, MLP, training, gradient checks) splits its work into chunks
// and runs them through cynnl::parallelFor. By default the chunks run on CyNNL's own thread pool
// (thread_pool.hpp). A host that owns the threads of the process (an engine and its task system)
// installs an executor instead: CyNNL then creates no thread at all, and every chunk runs on the
// host's threads.
//
//     class EngineExecutor final : public cynnl::IParallelExecutor { ... };
//     EngineExecutor executor;
//     cynnl::setParallelExecutor(&executor);   // before the first CyNNL call that may run in parallel
//     ...
//     cynnl::setParallelExecutor(nullptr);     // after the last one, before the executor dies
//
// The GPU path (cynnl::vk) never creates threads and never uses the executor.

#pragma once

#include <cstdint>

namespace cynnl {

class IParallelExecutor {
public:
    // A task never throws: CyNNL catches what the work throws and rethrows it on the thread that
    // started the parallel call, once every task has returned.
    using TaskFn = void (*)(void* context, uint32_t taskIndex) noexcept;

    virtual ~IParallelExecutor() = default;

    // Calls task(context, t) exactly once for every t in [0, taskCount), on any threads (the
    // calling thread included), and returns once every call has returned. taskCount >= 2.
    // Tasks of one call are independent of each other: running them one after the other on the
    // calling thread is correct. Several host threads may call run() at the same time; a task may
    // itself call into CyNNL, which then runs inline (no nested run()).
    virtual void run(uint32_t taskCount, TaskFn task, void* context) = 0;

    // Number of tasks that can run at the same time (>= 1). CyNNL splits a parallel call into at
    // most this many chunks, unless setThreadCount() fixed the number (see thread_pool.hpp).
    [[nodiscard]] virtual uint32_t concurrency() const noexcept = 0;
};

// Installs the executor of the process, or removes it (nullptr: CyNNL's own pool, started on the
// next parallel call). Installing one stops and frees CyNNL's pool if it was running. Call it while
// no CyNNL parallel call is running; the executor must outlive every call that may use it.
void setParallelExecutor(IParallelExecutor* executor);

// The installed executor, or nullptr.
[[nodiscard]] IParallelExecutor* parallelExecutor() noexcept;

// Stops CyNNL's own thread pool and frees everything it holds (threads, job state). The next
// parallel call without an executor starts it again. Call it while no CyNNL parallel call is
// running, for example before the end of main(): a process that ends without it keeps the pool
// (intentionally never joined during static destruction). Does nothing when no pool runs.
void shutdownThreadPool();

// True while CyNNL's own pool exists (it holds threads and memory).
[[nodiscard]] bool threadPoolRunning() noexcept;

} // namespace cynnl
