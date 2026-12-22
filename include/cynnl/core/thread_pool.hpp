// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// CPU parallelism behind cynnl::parallelFor / cynnl::parallelReduce.
//
// Contract:
//  * With a host executor installed (executor.hpp, setParallelExecutor), every chunk runs on the
//    host's threads and CyNNL creates no thread.
//  * Otherwise CyNNL's own pool is started on the first parallel call. It lives until
//    shutdownThreadPool() or until an executor is installed; a process that ends without either
//    keeps it (never joined during static destruction, so it is safe from static destructors and
//    from a DLL). Its size is threadCount() participants: the calling thread plus
//    threadCount() - 1 worker threads.
//  * threadCount(): value set by setThreadCount(n) if n > 0; otherwise the executor's
//    concurrency() when one is installed; otherwise the environment variable CYNNL_THREADS (if a
//    valid integer >= 1), otherwise std::thread::hardware_concurrency(). Clamped to [1, 256].
//    CPU training gradients are summed from one partial per chunk, in chunk order (the levels of a
//    trainable grid too large for that, in sample order): a given threadCount() gives the same
//    bits in every run, whatever the size of the grids, on every machine and with or without an
//    executor. Fix it with setThreadCount() when training must be reproducible across machines.
//    Inference and encodings do not depend on it.
//  * Partitioning is static and deterministic: for a given threadCount() the chunk
//    boundaries are exactly those of CyNNL 0.2 (see parallelWorkerCount). The workerIndex
//    passed to the callback is the chunk index, so per-worker buffers indexed by it are
//    never shared by two concurrent chunks.
//  * Concurrent parallel calls from different external threads are serialized (each one
//    gets the whole pool), so results do not depend on concurrency.
//  * A parallelFor issued from inside a parallel callback runs inline on the calling thread
//    as a single chunk (no deadlock).
//  * Exceptions thrown by callbacks are captured; once every chunk has finished, the
//    exception of the lowest failing chunk is rethrown on the calling thread.
//  * Dispatching a parallel call performs no heap allocation once the pool is started.

#pragma once

#include "cynnl/core/executor.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace cynnl {

// Sets the number of participants (calling thread included). 0 restores the automatic value
// (executor concurrency, CYNNL_THREADS or hardware_concurrency). Waits for any running parallel
// call, then restarts the pool lazily (never starts it). Ignored inside a parallel callback.
void setThreadCount(uint32_t count);

// Effective number of participants used by the next parallel call.
[[nodiscard]] uint32_t threadCount() noexcept;

namespace detail {

using ParallelTaskFn = void (*)(void* context, uint32_t taskIndex);

// Runs fn(context, t) for every t in [0, numTasks) on the pool (the caller participates) and
// returns once all tasks have finished. Rethrows the exception of the lowest failing task.
void runParallelTasks(uint32_t numTasks, ParallelTaskFn fn, void* context);

// True on pool worker threads, and on the calling thread while it executes a parallel call.
[[nodiscard]] bool inParallelRegion() noexcept;

// Starts the worker threads now (otherwise done on the first parallel call).
void warmUpThreadPool();

} // namespace detail

// Number of chunks parallelFor(count, fn, minGrain) uses: 1 when count < 2 * minGrain, when
// threadCount() == 1 or inside a parallel callback; otherwise
//     w = min(threadCount(), ceil(count / minGrain)), chunk = ceil(count / w),
//     result = ceil(count / chunk).
[[nodiscard]] inline uint32_t parallelWorkerCount(uint32_t count, uint32_t minGrain = 512u) noexcept {
    if (count == 0u) {
        return 0u;
    }
    const uint64_t grain = std::max<uint32_t>(1u, minGrain);
    const uint32_t hw = threadCount();
    if (hw <= 1u || static_cast<uint64_t>(count) < grain * 2u || detail::inParallelRegion()) {
        return 1u;
    }
    const uint32_t workers = static_cast<uint32_t>(
        std::min<uint64_t>(hw, (static_cast<uint64_t>(count) + grain - 1u) / grain));
    const uint32_t chunk = (count + workers - 1u) / workers;
    return (count + chunk - 1u) / chunk;
}

// Runs fn(begin, end, workerIndex) over `workers` static chunks of [0, count):
// chunk = ceil(count / workers), chunk w covers [w * chunk, min(count, (w + 1) * chunk)).
// Returns the number of chunks actually used (<= workers; 1 when run inline).
template <typename Fn>
uint32_t parallelForWorkers(uint32_t count, uint32_t workers, Fn&& fn) {
    if (count == 0u) {
        return 0u;
    }
    workers = std::clamp(workers, 1u, count);
    if (workers == 1u || detail::inParallelRegion()) {
        fn(0u, count, 0u);
        return 1u;
    }
    const uint32_t chunk = (count + workers - 1u) / workers;
    const uint32_t used = (count + chunk - 1u) / chunk;

    struct Context {
        std::remove_reference_t<Fn>* fn;
        uint32_t count;
        uint32_t chunk;
    } ctx{&fn, count, chunk};

    detail::runParallelTasks(used, [](void* c, uint32_t t) {
        auto& x = *static_cast<Context*>(c);
        const uint32_t begin = t * x.chunk;
        const uint32_t end = std::min(x.count, begin + x.chunk);
        (*x.fn)(begin, end, t);
    }, &ctx);
    return used;
}

// Deterministic parallel-for: fn(begin, end, workerIndex). Returns the number of chunks used
// (workerIndex < return value). Same signature and partitioning as CyNNL 0.2 (which returned void).
template <typename Fn>
uint32_t parallelFor(uint32_t count, Fn&& fn, uint32_t minGrain = 512u) {
    return parallelForWorkers(count, parallelWorkerCount(count, minGrain), std::forward<Fn>(fn));
}

// Deterministic parallel reduction: each chunk computes map(begin, end) -> T, then the chunk
// results are folded in chunk order: combine(...combine(combine(identity, r0), r1)..., rN).
// Allocates one T per chunk.
template <typename T, typename MapFn, typename CombineFn>
T parallelReduce(uint32_t count, T identity, MapFn&& map, CombineFn&& combine, uint32_t minGrain = 512u) {
    if (count == 0u) {
        return identity;
    }
    const uint32_t workers = parallelWorkerCount(count, minGrain);
    std::vector<T> partial(workers, identity);
    const uint32_t used = parallelForWorkers(count, workers, [&](uint32_t b, uint32_t e, uint32_t w) {
        partial[w] = map(b, e);
    });
    T acc = identity;
    for (uint32_t w = 0; w < used; ++w) {
        acc = combine(acc, partial[w]);
    }
    return acc;
}

} // namespace cynnl
