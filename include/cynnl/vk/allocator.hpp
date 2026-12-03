// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// DeviceAllocator (v0.3, roadmap I16): block sub-allocator for VkDeviceMemory.
//
// Why: every vkAllocateMemory counts against VkPhysicalDeviceLimits::maxMemoryAllocationCount
// (DeviceLimits::maxMemoryAllocationCount; the spec only guarantees 4096 and Windows drivers often
// report exactly that), and each allocation is slow and padded to a large page. Allocating many
// small buffers through GpuBuffer::create (one dedicated VkDeviceMemory each) can exhaust that
// budget. DeviceAllocator carves sub-allocations out of large blocks (default 64 MiB) instead,
// so thousands of buffers use only a handful of VkDeviceMemory objects.
//
// Behaviour:
//   - one block list per (memory type, tiling class); first-fit in an offset-sorted free list,
//     freed ranges are coalesced with their neighbours;
//   - offsets honour VkMemoryRequirements::alignment; host-visible non-coherent memory is also
//     aligned and padded to nonCoherentAtomSize so flushes never touch a neighbour's range;
//   - bufferImageGranularity: when the device reports a value > 1, linear resources (buffers,
//     linear images) and optimal-tiling images never share a block, so they can never share a
//     granularity page;
//   - requests above `dedicatedThreshold` get their own VkDeviceMemory (released on free);
//   - blocks of host-visible types are mapped once, persistently (DeviceAllocation::mapped);
//   - when supportsBufferDeviceAddress, blocks are allocated with
//     VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
//   - block size is clamped to maxMemoryAllocationSize and halved (down to the request) when
//     vkAllocateMemory reports out-of-memory.
//
// Thread-safe (internal mutex). The allocator state is reference-counted: GpuBuffers created with
// GpuBuffer::createSuballocated keep it alive, so destroying the DeviceAllocator object before
// those buffers is safe; the blocks are freed when the last user goes away.

#pragma once

#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <memory>

namespace cynnl::vk {

class GpuBuffer;

enum class AllocationTiling : uint8_t {
    Linear = 0,  // buffers and VK_IMAGE_TILING_LINEAR images
    Optimal = 1  // VK_IMAGE_TILING_OPTIMAL images
};

struct DeviceAllocatorDesc {
    VkDeviceSize blockSize = 64ull << 20;  // bytes per block (clamped to maxMemoryAllocationSize)
    // Release a block as soon as its last sub-allocation is freed. false keeps empty blocks for
    // reuse until releaseEmptyBlocks() (avoids allocate/free churn).
    bool freeEmptyBlocks = true;
    // Requests larger than this get a dedicated VkDeviceMemory. 0 = blockSize / 2.
    VkDeviceSize dedicatedThreshold = 0;
};

struct DeviceAllocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;  // shared block memory (bind with `offset`)
    VkDeviceSize offset = 0;                 // offset of the sub-allocation inside `memory`
    VkDeviceSize size = 0;                   // requested size (VkMemoryRequirements::size)
    uint32_t memoryTypeIndex = 0;
    void* mapped = nullptr;                  // host pointer to `offset` (host-visible types), else null
    bool hostCoherent = true;
    bool dedicated = false;

    // Internal bookkeeping used by DeviceAllocator::free (do not modify).
    const void* block = nullptr;
    VkDeviceSize reservedSize = 0;

    [[nodiscard]] bool valid() const noexcept { return memory != VK_NULL_HANDLE; }
};

struct DeviceAllocatorStats {
    uint32_t blockCount = 0;          // VkDeviceMemory objects held (dedicated included)
    uint32_t dedicatedBlockCount = 0;
    uint32_t emptyBlockCount = 0;
    uint64_t allocationCount = 0;     // live sub-allocations
    VkDeviceSize reservedBytes = 0;   // sum of block sizes
    VkDeviceSize usedBytes = 0;       // bytes held by live sub-allocations (alignment padding excluded)
    VkDeviceSize bufferImageGranularity = 1;
};

class DeviceAllocator {
public:
    DeviceAllocator() = default;
    ~DeviceAllocator() = default;
    DeviceAllocator(const DeviceAllocator&) = delete;
    DeviceAllocator& operator=(const DeviceAllocator&) = delete;
    DeviceAllocator(DeviceAllocator&&) noexcept = default;
    DeviceAllocator& operator=(DeviceAllocator&&) noexcept = default;

    static Result<DeviceAllocator> create(const VkContext& ctx, const DeviceAllocatorDesc& desc = {});

    [[nodiscard]] bool valid() const noexcept { return impl_ != nullptr; }

    // Sub-allocates memory matching `req` from a type with `required` flags (preferring
    // `preferred`). Bind it with vkBind*Memory(memory, offset).
    Result<DeviceAllocation> allocate(const VkMemoryRequirements& req,
                                      VkMemoryPropertyFlags required,
                                      VkMemoryPropertyFlags preferred = 0,
                                      AllocationTiling tiling = AllocationTiling::Linear);
    // Returns the range to its block (coalescing with free neighbours). The resource bound to it
    // must already be destroyed and no longer used by the GPU. Unknown/double frees are ignored.
    void free(const DeviceAllocation& allocation) noexcept;

    // Host writes -> device for non-coherent memory (no-op on coherent memory). The range is
    // relative to the allocation and rounded to nonCoherentAtomSize.
    Status flush(const DeviceAllocation& allocation, VkDeviceSize offset = 0,
                 VkDeviceSize size = VK_WHOLE_SIZE) const;
    Status invalidate(const DeviceAllocation& allocation, VkDeviceSize offset = 0,
                      VkDeviceSize size = VK_WHOLE_SIZE) const;

    // Frees every block that holds no sub-allocation (useful with freeEmptyBlocks = false).
    void releaseEmptyBlocks() noexcept;
    [[nodiscard]] DeviceAllocatorStats stats() const;
    [[nodiscard]] const DeviceAllocatorDesc& desc() const noexcept;

    struct Impl; // implementation detail

private:
    friend class GpuBuffer;
    // Allocates and wraps the allocation in a token whose destruction frees it (and that keeps
    // the allocator state alive). Used by GpuBuffer::createSuballocated. Fails when `ctx` uses
    // another VkDevice than the allocator.
    Result<DeviceAllocation> allocateLeased(const VkContext& ctx, const VkMemoryRequirements& req,
                                            VkMemoryPropertyFlags required,
                                            VkMemoryPropertyFlags preferred, std::shared_ptr<void>& lease);

    std::shared_ptr<Impl> impl_;
};

} // namespace cynnl::vk
