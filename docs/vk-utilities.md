# Vulkan submission and memory utilities (0.3)

<sub>[English](vk-utilities.md) · [Français](vk-utilities.fr.md)</sub>

CyNNL 0.3 exposes four small utilities that it uses itself and that host code can adopt. None of them creates a `VkInstance`, `VkDevice` or `VkQueue`: they work on the queue, command pool and device your engine already owns, through `cynnl::vk::VkContext`. Errors are returned as `Status` / `Result<T>`; no exception crosses the API.

| Header | Class | Purpose |
|---|---|---|
| `cynnl/vk/submit.hpp` | `SubmitContext` | Asynchronous submissions with tickets (ring of command buffers and fences). |
| `cynnl/vk/staging.hpp` | `StagingRing` | One persistently mapped host-visible buffer used as a ring of staging space. |
| `cynnl/vk/allocator.hpp` | `DeviceAllocator` | Block sub-allocator for `VkDeviceMemory`, used by `GpuBuffer::createSuballocated`. |
| `cynnl/vk/retire.hpp` | `RetireQueue` | Deferred destruction of resources still referenced by work in flight. |

`SubmitContext` and `StagingRing` are not thread-safe: Vulkan requires external synchronization of the queue and the command pool. `DeviceAllocator` is thread-safe.

## SubmitContext

```cpp
#include "cynnl/vk/submit.hpp"

cynnl::vk::SubmitContextDesc desc;
desc.ringSize = 3;                         // submissions in flight
desc.commandPool = hostPool;               // VK_NULL_HANDLE: CyNNL creates its own pool
desc.poolAllowsCommandBufferReset = true;  // hostPool has RESET_COMMAND_BUFFER_BIT

auto sc = cynnl::vk::SubmitContext::create(ctx, hostQueue, desc);
if (!sc.ok()) return sc.status();
cynnl::vk::SubmitContext submit = std::move(sc.value());

auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
    ctx.barrierAllComputeTransfer(cmd);
    network.recordInfer(cmd, in.slice(), out.slice(), count);
    ctx.barrierToHost(cmd);
});
if (!ticket.ok()) return ticket.status();

// ... CPU work ...
if (!submit.isComplete(ticket.value())) {
    cynnl::Status st = submit.wait(ticket.value());   // or wait(ticket, timeoutNs)
}
```

- `submitAsync` records the callback between `vkBeginCommandBuffer` / `vkEndCommandBuffer` (one-time submit) and submits it with the slot's fence. Tickets are monotonic: 1, 2, 3...; the null ticket (`value == 0`) is always complete.
- A ring slot is reused only after its fence signalled, so `submitAsync` waits when `ringSize` submissions are still in flight.
- `wait(ticket, timeoutNs)` returns `StatusCode::OutOfRange` on timeout, `InvalidArgument` for a ticket never issued and `DeviceError` (with `Status::vkResult`) for any other `VkResult` (for example `VK_ERROR_DEVICE_LOST`).
- `completedValue()` is the largest value V such that every ticket ≤ V completed; it is a ready-made token for `RetireQueue::collectGarbage`.
- With a host pool created without `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`, leave `poolAllowsCommandBufferReset = false`: a reused slot then frees its command buffer and allocates a new one.
- The destructor waits for this context's submissions, then frees its command buffers and fences. `submitOneShot()` is unchanged.

## StagingRing

```cpp
#include "cynnl/vk/staging.hpp"

cynnl::vk::StagingRingDesc rd;
rd.capacity = 16ull << 20;
auto ringRes = cynnl::vk::StagingRing::create(ctx, submit, rd);
cynnl::vk::StagingRing ring = std::move(ringRes.value());

auto alloc = ring.allocate(bytes, 16);          // {buffer, offset, size, mapped}
std::memcpy(alloc.value().mapped, src, bytes);
auto t = submit.submitAsync([&](VkCommandBuffer cmd) {
    (void)ring.recordUpload(cmd, alloc.value(), deviceBuffer.slice(0, bytes)); // flushes, then copies
    ctx.barrierTransferToCompute(cmd);
});
ring.retire(t.value());   // everything allocated since the last retire() is freed when t completes
```

- The buffer is mapped once at creation. Memory is `HOST_VISIBLE`, preferring `StagingRingDesc::preferredMemory` (`HOST_COHERENT` by default; `HOST_CACHED` suits readback, `DEVICE_LOCAL` suits resizable BAR).
- When the ring is full, `allocate` reclaims completed space, then waits for the oldest retired ticket (`waitIfFull = false` returns `OutOfRange` instead). Space held by allocations that were never retired cannot be reclaimed; `allocate` then fails with `OutOfRange`.
- On non-coherent memory, `flush` / `invalidate` round the range to `nonCoherentAtomSize`. `recordUpload` flushes for you. For readback: `recordDownload`, `ctx.barrierToHost(cmd)`, wait for the ticket, `invalidate(alloc)`, then read `alloc.mapped`.
- The ring shares the `SubmitContext` state, so the `SubmitContext` may be moved afterwards. Once it is destroyed, every retired ticket counts as complete.

## DeviceAllocator and GpuBuffer::createSuballocated

Each `vkAllocateMemory` counts against `maxMemoryAllocationCount`. The specification only guarantees 4096, and Windows drivers often report exactly that. `GpuBuffer::create` still makes one dedicated allocation per buffer. `DeviceAllocator` carves many buffers out of large blocks instead.

```cpp
#include "cynnl/vk/allocator.hpp"

cynnl::vk::DeviceAllocatorDesc ad;
ad.blockSize = 64ull << 20;        // default
ad.freeEmptyBlocks = true;         // default; false keeps empty blocks until releaseEmptyBlocks()
auto allocator = cynnl::vk::DeviceAllocator::create(ctx, ad);

auto buf = cynnl::vk::GpuBuffer::createSuballocated(
    ctx, allocator.value(), 4096,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
// buf.value().memory() is the shared block, buf.value().memoryOffset() the range start.
```

- There is one block list per memory type. When `bufferImageGranularity > 1`, there is also one per tiling class (`AllocationTiling::Linear` / `Optimal`), so buffers and optimal images never share a granularity page.
- Blocks use first fit in an offset-sorted free list, and freed ranges coalesce with their neighbours. Offsets honour `VkMemoryRequirements::alignment`. On host-visible non-coherent memory, offsets are also aligned and padded to `nonCoherentAtomSize`.
- Requests above `dedicatedThreshold` (default `blockSize / 2`) get their own `VkDeviceMemory`. Blocks are clamped to `maxMemoryAllocationSize`, and their size is halved when the driver reports out-of-memory.
- Host-visible blocks are mapped persistently. `GpuBuffer::uploadHost` / `downloadHost` use that mapping at the sub-allocation offset. The raw API (`allocate` / `free` / `flush` / `invalidate`) is available for other resources, such as images.
- `destroy()` or move-assignment of the `GpuBuffer` returns its range. The buffer holds a reference to the allocator state, so destroying the `DeviceAllocator` object first is safe.
- `stats()` reports blocks, live allocations and reserved/used bytes.

## RetireQueue

```cpp
#include "cynnl/vk/retire.hpp"

cynnl::vk::RetireQueue retire;

// Hot swap: the old network may still be used by command buffers in flight.
retire.retire(std::move(oldNetwork), ticket.value().value);   // or frame index, timeline value
retire.retireCallback([dev, tbl, view]() { tbl->vkDestroyImageView(dev, view, nullptr); }, frame);

// Once per frame:
retire.collectGarbage(submit.completedValue());   // destroys every entry with token <= completed
```

- The queue accepts any movable object (`GpuBuffer`, `VkNetwork`, `ComputeKernel`, `DescriptorArena`, ...) or a callback, tagged with a `uint64_t` token. CyNNL never waits here: the host says what completed (fence of a frame index, `vkGetSemaphoreCounterValue`, `SubmitContext::completedValue()`).
- Entries are destroyed in retire order. The destructor destroys the remaining entries, so destroy the queue only once the GPU is idle for those resources.
- The queue is not thread-safe. A destructor may retire further objects into the same queue; they are kept for a later collection.

## Pipelines and their cost (0.4.1)

A compute pipeline is compiled by the driver when it is created, unless a `VkPipelineCache` (or the driver's own disk cache) already holds it: from a fraction of a second for a small kernel to seconds for the training and fused kernels, and minutes for an unspecialized CoopVec kernel. Cyngine measured 51 s for one `VkNetwork::create` of 0.4.0 with nothing cached (RTX 3090, a driver cache that was full and kept nothing), all of it on the calling thread.

**What a host does**: give `ExternalVkContext::pipelineCache` (every CyNNL object of the context uses it; `VkNetworkCreateInfo::pipelineCache` overrides it for one network), fill it from a file at start-up (`VkPipelineCacheCreateInfo::pInitialData`) and write it back at shut-down (`vkGetPipelineCacheData`); create networks while loading, not in a frame. The cache is the host's: CyNNL never creates, writes or destroys it. Identical pipelines of several networks of one context (same program, same specialization constants) are then compiled once: the second network finds them in the cache. The `VkPipeline` objects themselves are not shared between networks; each network destroys its own.

**What `VkNetwork::create` builds** since 0.4.1: only the pipelines of the network's own path.

| Built by `create` | When |
|---|---|
| the kernel that decides the inference backend: CoopVec or CoopMat unfused kernel and the weight sync, or the DP4a unfused kernel | that backend was resolved (if it does not build, the next backend is tried, as in 0.4.0) |
| the fused kernel of the backend (FP16 fused when the backend has none or it does not build) | `enableFusedInference` |
| the encoder and the FP16 unfused kernel | `enableFusedInference == false` |
| the INT8 quantization and, on a cooperative device, the CoopMat/CoopVec weight sync | always: every upload refreshes the weights the inline evaluators read |
| the encoder, its backward pass (trainable encodings), the training kernels of the training backend, the optimizer, the non-finite scan and the step kernel; QAT and ordered reductions when enabled | `enableTraining` |
| the image conversions | `imageInference` |

Everything else is built at its **first use**, on the thread that records it: the indirect dispatch builder (`recordInferIndirect`, `record…Indirect`), `recordEncode` and `recordInferMlpOnly` of a fused network, the FP16 fused fallback. A kernel built at first use gives the same bits as one built at creation; when it does not build, that call returns the error. 0.4.0 built every kernel the device supported: a network with the frequency encoding, width 32 and the FP16 backend held 12 pipelines for inference only and 25 with training on an RTX 3090; it now holds 3 and 10. `VkNetwork::builtPipelineCount()` gives the number at any time.

**Test host**: `HeadlessHostOptions::pipelineCacheFile` (environment `CYNNL_VK_PIPELINE_CACHE`, `off` for none) keeps the test host's pipelines in a file, read when the host is created and written when it is destroyed; `cynnl-tests-vulkan` uses one in the temporary directory. `HeadlessHostOptions::shaderSource` / `spirvDirectory` (`CYNNL_VK_SPIRV_DIR`) give the host CyNNL's programs when `cynnl_vk` embeds none (`CYNNL_EMBED_SPIRV=OFF`).
