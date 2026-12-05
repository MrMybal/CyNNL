// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.3 submission & memory utilities (I16, V13): SubmitContext tickets and ring wrap-around,
// StagingRing reuse, DeviceAllocator sub-allocation, RetireQueue ordering.

#include <doctest/doctest.h>

#include "cynnl/vk/allocator.hpp"
#include "cynnl/vk/retire.hpp"
#include "cynnl/vk/staging.hpp"
#include "cynnl/vk/submit.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

std::vector<uint32_t> readU32(const GpuBuffer& buf, size_t count, VkDeviceSize offset = 0) {
    std::vector<uint32_t> out(count);
    REQUIRE(buf.downloadHost(out.data(), count * sizeof(uint32_t), offset).ok());
    return out;
}

bool allEqual(const std::vector<uint32_t>& v, uint32_t value) {
    for (uint32_t x : v) {
        if (x != value) return false;
    }
    return true;
}

} // namespace

TEST_CASE("Vulkan v0.3: SubmitContext async submits return tickets") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();

    // Internal pool, host pool with reset, host pool without reset (free + reallocate path).
    for (int mode = 0; mode < 3; ++mode) {
        CAPTURE(mode);
        SubmitContextDesc desc;
        desc.ringSize = 3;
        desc.commandPool = (mode == 0) ? VK_NULL_HANDLE : h.commandPool();
        desc.poolAllowsCommandBufferReset = (mode == 1);
        auto scRes = SubmitContext::create(ctx, h.queue(), desc);
        REQUIRE(scRes.ok());
        SubmitContext sc = std::move(scRes.value());
        CHECK(sc.valid());
        CHECK(sc.ringSize() == 3u);
        CHECK(sc.isComplete(SubmitTicket{}));
        CHECK(sc.lastSubmitted().value == 0u);

        GpuBuffer buf = h.makeEmptyHostStorageBuffer(4096);
        REQUIRE(buf.valid());

        auto t = sc.submitAsync([&](VkCommandBuffer cmd) {
            ctx.barrierAllComputeTransfer(cmd); // order after earlier submissions (syncval)
            ctx.table().vkCmdFillBuffer(cmd, buf.handle(), 0, 4096, 0xA5A5A5A5u);
            ctx.barrierToHost(cmd);
        });
        REQUIRE(t.ok());
        CHECK(t.value().value == 1u);
        CHECK(sc.lastSubmitted() == t.value());
        REQUIRE(sc.wait(t.value()).ok());
        CHECK(sc.isComplete(t.value()));
        CHECK(sc.completedValue() == 1u);
        CHECK(allEqual(readU32(buf, 1024), 0xA5A5A5A5u));

        // A ticket never issued is rejected (and is not complete).
        CHECK_FALSE(sc.isComplete(SubmitTicket{99}));
        CHECK(sc.wait(SubmitTicket{99}).code == StatusCode::InvalidArgument);
        CHECK(sc.wait(SubmitTicket{}).ok());

        // Ring wrap-around: 3 slots, 10 submissions, each fills its own 256-byte region.
        std::vector<SubmitTicket> tickets;
        for (uint32_t i = 0; i < 10; ++i) {
            auto ti = sc.submitAsync([&, i](VkCommandBuffer cmd) {
                ctx.barrierAllComputeTransfer(cmd); // order after earlier submissions (syncval)
                ctx.table().vkCmdFillBuffer(cmd, buf.handle(), i * 256u, 256u, 0x1000u + i);
                ctx.barrierToHost(cmd);
            });
            REQUIRE(ti.ok());
            CHECK(ti.value().value == 2u + i);
            tickets.push_back(ti.value());
        }
        // Slots of the first 7 submissions were reused, so those tickets are complete.
        for (size_t i = 0; i + 3 < tickets.size(); ++i) {
            CHECK(sc.isComplete(tickets[i]));
        }
        REQUIRE(sc.waitIdle().ok());
        CHECK(sc.completedValue() == tickets.back().value);
        for (const SubmitTicket& ti : tickets) {
            CHECK(sc.isComplete(ti));
            CHECK(sc.wait(ti, 0).ok());
        }
        for (uint32_t i = 0; i < 10; ++i) {
            CHECK(allEqual(readU32(buf, 64, i * 256u), 0x1000u + i));
        }
        CHECK(allEqual(readU32(buf, 64, 10 * 256u), 0xA5A5A5A5u));
    }
    CHECK(h.validationErrorCount() == 0u);
}

TEST_CASE("Vulkan v0.3: SubmitContext argument validation and move") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    SubmitContextDesc bad;
    bad.ringSize = 0;
    CHECK(SubmitContext::create(h.ctx(), h.queue(), bad).status().code == StatusCode::InvalidArgument);
    CHECK(SubmitContext::create(h.ctx(), VK_NULL_HANDLE).status().code == StatusCode::InvalidArgument);

    SubmitContext empty;
    CHECK_FALSE(empty.valid());
    CHECK(empty.submitAsync([](VkCommandBuffer) {}).status().code == StatusCode::InvalidArgument);
    CHECK(empty.waitIdle().ok());

    auto scRes = SubmitContext::create(h.ctx(), h.queue());
    REQUIRE(scRes.ok());
    SubmitContext a = std::move(scRes.value());
    CHECK(a.submitAsync(std::function<void(VkCommandBuffer)>{}).status().code == StatusCode::InvalidArgument);
    auto t = a.submitAsync([](VkCommandBuffer) {});
    REQUIRE(t.ok());
    SubmitContext b = std::move(a);
    CHECK_FALSE(a.valid());
    REQUIRE(b.wait(t.value()).ok());
    b = SubmitContext{};
    CHECK_FALSE(b.valid());
    CHECK(h.validationErrorCount() == 0u);
}

TEST_CASE("Vulkan v0.3: StagingRing streams more data than its capacity") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();

    auto scRes = SubmitContext::create(ctx, h.queue());
    REQUIRE(scRes.ok());
    SubmitContext sc = std::move(scRes.value());

    StagingRingDesc rd;
    rd.capacity = 64u << 10;
    rd.alwaysFlush = true; // exercise the nonCoherentAtomSize-rounded flush/invalidate path
    auto ringRes = StagingRing::create(ctx, sc, rd);
    REQUIRE(ringRes.ok());
    StagingRing ring = std::move(ringRes.value());
    CHECK(ring.valid());
    CHECK(ring.capacity() == rd.capacity);
    CHECK(ring.usedBytes() == 0u);

    // Moving the SubmitContext after the ring was created is allowed.
    SubmitContext submit = std::move(sc);

    constexpr VkDeviceSize kTotal = 1u << 20; // 16x the ring
    auto dstRes = GpuBuffer::create(ctx, kTotal, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(dstRes.ok());
    GpuBuffer dst = std::move(dstRes.value());

    std::vector<uint32_t> expected(static_cast<size_t>(kTotal / 4));
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<uint32_t>(i * 2654435761u) ^ 0x5bd1e995u;
    }

    // Uploads: odd chunk sizes force wrap-around padding; alignments vary.
    const VkDeviceSize chunkSizes[] = {20000, 12, 4096, 30004, 256, 9000};
    const VkDeviceSize alignments[] = {16, 4, 256, 64, 4, 1024};
    std::vector<VkDeviceSize> offsetsSeen;
    VkDeviceSize written = 0;
    uint32_t submits = 0;
    while (written < kTotal) {
        const VkDeviceSize bytes = std::min(chunkSizes[submits % 6], kTotal - written);
        const VkDeviceSize align = alignments[submits % 6];
        auto a = ring.allocate(bytes, align);
        REQUIRE(a.ok());
        const StagingAllocation alloc = a.value();
        CHECK(alloc.offset % align == 0u);
        CHECK(alloc.offset + alloc.size <= ring.capacity());
        CHECK(ring.usedBytes() <= ring.capacity());
        offsetsSeen.push_back(alloc.offset);
        std::memcpy(alloc.mapped, reinterpret_cast<const char*>(expected.data()) + written, static_cast<size_t>(bytes));
        Status rec;
        auto t = submit.submitAsync([&](VkCommandBuffer cmd) {
            ctx.barrierAllComputeTransfer(cmd); // order after earlier submissions (syncval)
            rec = ring.recordUpload(cmd, alloc, dst.slice(written, bytes));
        });
        REQUIRE(rec.ok());
        REQUIRE(t.ok());
        ring.retire(t.value());
        written += bytes;
        ++submits;
    }
    CHECK(submits > 40u);
    REQUIRE(submit.waitIdle().ok());
    ring.reclaim();
    CHECK(ring.usedBytes() == 0u);

    // Readback through the same ring, 48 KiB at a time (blocks while the ring is busy).
    std::vector<uint32_t> got(expected.size(), 0u);
    constexpr VkDeviceSize kChunk = 48u << 10;
    for (VkDeviceSize off = 0; off < kTotal; off += kChunk) {
        const VkDeviceSize bytes = std::min(kChunk, kTotal - off);
        auto a = ring.allocate(bytes, 4);
        REQUIRE(a.ok());
        const StagingAllocation alloc = a.value();
        Status rec;
        auto t = submit.submitAsync([&](VkCommandBuffer cmd) {
            ctx.barrierAllComputeTransfer(cmd); // order after earlier submissions (syncval)
            rec = ring.recordDownload(cmd, dst.slice(off, bytes), alloc);
            ctx.barrierToHost(cmd);
        });
        REQUIRE(rec.ok());
        REQUIRE(t.ok());
        ring.retire(t.value());
        REQUIRE(submit.wait(t.value()).ok());
        REQUIRE(ring.invalidate(alloc).ok());
        std::memcpy(reinterpret_cast<char*>(got.data()) + off, alloc.mapped, static_cast<size_t>(bytes));
    }
    CHECK(got == expected);
    CHECK(h.validationErrorCount() == 0u);
}

TEST_CASE("Vulkan v0.3: StagingRing errors and retire bookkeeping") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();

    auto scRes = SubmitContext::create(ctx, h.queue());
    REQUIRE(scRes.ok());
    SubmitContext sc = std::move(scRes.value());

    StagingRingDesc rd;
    rd.capacity = 4096;
    CHECK(StagingRing::create(ctx, SubmitContext{}, rd).status().code == StatusCode::InvalidArgument);
    StagingRingDesc zero;
    zero.capacity = 0;
    CHECK(StagingRing::create(ctx, sc, zero).status().code == StatusCode::InvalidArgument);

    auto ringRes = StagingRing::create(ctx, sc, rd);
    REQUIRE(ringRes.ok());
    StagingRing ring = std::move(ringRes.value());

    CHECK(ring.allocate(0).status().code == StatusCode::InvalidArgument);
    CHECK(ring.allocate(4097).status().code == StatusCode::OutOfRange);

    // Not retired yet: the ring cannot reclaim anything and reports exhaustion instead of waiting.
    auto a = ring.allocate(3000);
    REQUIRE(a.ok());
    CHECK(ring.allocate(2000).status().code == StatusCode::OutOfRange);

    // Retired with the null ticket (already complete): space comes back immediately.
    ring.retire(SubmitTicket{});
    auto b = ring.allocate(4096);
    REQUIRE(b.ok());
    CHECK(b.value().offset == 0u);
    CHECK(ring.usedBytes() == 4096u);

    // Retired with a real ticket: reclaimed once the submission completed.
    auto t = sc.submitAsync([](VkCommandBuffer) {});
    REQUIRE(t.ok());
    ring.retire(t.value());
    auto c = ring.allocate(1024); // waits for the ticket
    REQUIRE(c.ok());
    CHECK(sc.isComplete(t.value()));
    CHECK(ring.usedBytes() == 1024u);

    // A foreign allocation is rejected by recordUpload/flush.
    GpuBuffer other = h.makeEmptyHostStorageBuffer(4096);
    StagingAllocation foreign = c.value();
    foreign.buffer = other.handle();
    CHECK(ring.flush(foreign).code == StatusCode::InvalidArgument);

    // Destroying the SubmitContext first is safe: retired tickets then count as complete.
    ring.retire(SubmitTicket{});
    sc.destroy();
    CHECK(ring.allocate(4096).ok());
    CHECK(h.validationErrorCount() == 0u);
}

namespace {

VkMemoryRequirements bufferRequirements(const VkContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer b = VK_NULL_HANDLE;
    VkMemoryRequirements req{};
    if (ctx.table().vkCreateBuffer(ctx.device(), &bci, nullptr, &b) == VK_SUCCESS) {
        ctx.table().vkGetBufferMemoryRequirements(ctx.device(), b, &req);
        ctx.table().vkDestroyBuffer(ctx.device(), b, nullptr);
    }
    return req;
}

constexpr VkBufferUsageFlags kUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkMemoryPropertyFlags kHostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

} // namespace

TEST_CASE("Vulkan v0.3: DeviceAllocator packs many buffers into one block") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();

    DeviceAllocatorDesc desc;
    desc.blockSize = 4u << 20;
    auto allocRes = DeviceAllocator::create(ctx, desc);
    REQUIRE(allocRes.ok());
    DeviceAllocator allocator = std::move(allocRes.value());

    // 200 host-visible + 200 device-local small buffers.
    constexpr uint32_t kCount = 200;
    constexpr VkDeviceSize kBytes = 1000;
    std::vector<GpuBuffer> host;
    std::vector<GpuBuffer> dev;
    for (uint32_t i = 0; i < kCount; ++i) {
        auto hb = GpuBuffer::createSuballocated(ctx, allocator, kBytes, kUsage, kHostMem);
        REQUIRE(hb.ok());
        host.push_back(std::move(hb.value()));
        auto db = GpuBuffer::createSuballocated(ctx, allocator, kBytes, kUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        REQUIRE(db.ok());
        dev.push_back(std::move(db.value()));
    }
    DeviceAllocatorStats st = allocator.stats();
    CHECK(st.allocationCount == 2u * kCount);
    CHECK(st.usedBytes >= 2u * kCount * kBytes);
    // One block per memory type (host-visible and device-local types may coincide on UMA).
    CHECK(st.blockCount <= 2u);
    CHECK(st.dedicatedBlockCount == 0u);

    // Alignment and non-overlap inside the shared block.
    const VkMemoryRequirements req = bufferRequirements(ctx, kBytes, kUsage);
    for (const std::vector<GpuBuffer>* set : {&host, &dev}) {
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> ranges;
        for (const GpuBuffer& b : *set) {
            CHECK(b.isSuballocated());
            CHECK(b.memory() == set->front().memory());
            CHECK(b.memoryOffset() % req.alignment == 0u);
            CHECK(b.memoryOffset() % ctx.limits().minStorageBufferOffsetAlignment == 0u);
            ranges.emplace_back(b.memoryOffset(), b.size());
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) {
            CHECK(ranges[i - 1].first + ranges[i - 1].second <= ranges[i].first);
        }
    }

    // Host data correctness through the persistent mapping (each buffer at its own offset).
    for (uint32_t i = 0; i < kCount; ++i) {
        std::vector<uint32_t> data(kBytes / 4, 0x10000u * i + 7u);
        REQUIRE(host[i].uploadHost(data.data(), kBytes).ok());
    }
    for (uint32_t i = 0; i < kCount; ++i) {
        CHECK(allEqual(readU32(host[i], kBytes / 4), 0x10000u * i + 7u));
    }

    // GPU correctness: host -> device copy, device fill of the tail, device -> host copy back.
    auto scRes = SubmitContext::create(ctx, h.queue());
    REQUIRE(scRes.ok());
    SubmitContext sc = std::move(scRes.value());
    auto t = sc.submitAsync([&](VkCommandBuffer cmd) {
        ctx.barrierAllComputeTransfer(cmd); // order after earlier submissions (syncval)
        for (uint32_t i = 0; i < kCount; ++i) {
            VkBufferCopy region{0, 0, kBytes};
            ctx.table().vkCmdCopyBuffer(cmd, host[i].handle(), dev[i].handle(), 1, &region);
        }
        ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        for (uint32_t i = 0; i < kCount; ++i) {
            ctx.table().vkCmdFillBuffer(cmd, dev[i].handle(), 500, 500, 0xD0000000u + i);
        }
        ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        for (uint32_t i = 0; i < kCount; ++i) {
            VkBufferCopy region{0, 0, kBytes};
            ctx.table().vkCmdCopyBuffer(cmd, dev[i].handle(), host[i].handle(), 1, &region);
        }
        ctx.barrierToHost(cmd);
    });
    REQUIRE(t.ok());
    REQUIRE(sc.wait(t.value()).ok());
    for (uint32_t i = 0; i < kCount; ++i) {
        const auto v = readU32(host[i], kBytes / 4);
        bool ok = true;
        for (size_t w = 0; w < v.size(); ++w) {
            const uint32_t want = (w < 125) ? 0x10000u * i + 7u : 0xD0000000u + i;
            ok = ok && (v[w] == want);
        }
        CHECK_MESSAGE(ok, "buffer " << i);
    }

    // Move keeps the sub-allocation; destruction returns it.
    GpuBuffer moved = std::move(host[0]);
    CHECK_FALSE(host[0].valid());
    CHECK(moved.isSuballocated());
    CHECK(allocator.stats().allocationCount == 2u * kCount);
    moved.destroy();
    CHECK(allocator.stats().allocationCount == 2u * kCount - 1u);

    host.clear();
    dev.clear();
    st = allocator.stats();
    CHECK(st.allocationCount == 0u);
    CHECK(st.blockCount == 0u); // freeEmptyBlocks = true
    CHECK(st.usedBytes == 0u);
    CHECK(h.validationErrorCount() == 0u);
}

TEST_CASE("Vulkan v0.3: DeviceAllocator alignment, free-list coalescing and dedicated blocks") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();

    DeviceAllocatorDesc desc;
    desc.blockSize = 64u << 10;
    desc.freeEmptyBlocks = false;
    auto allocRes = DeviceAllocator::create(ctx, desc);
    REQUIRE(allocRes.ok());
    DeviceAllocator allocator = std::move(allocRes.value());
    CHECK(allocator.desc().dedicatedThreshold == 32u << 10);

    VkMemoryRequirements req = bufferRequirements(ctx, 4096, kUsage);
    REQUIRE(req.memoryTypeBits != 0u);
    req.size = 4096;
    req.alignment = 256;

    auto a = allocator.allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto b = allocator.allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto c = allocator.allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(a.ok());
    REQUIRE(b.ok());
    REQUIRE(c.ok());
    CHECK(a.value().memory == b.value().memory);
    CHECK(b.value().offset == a.value().offset + 4096u);
    CHECK(c.value().offset == b.value().offset + 4096u);

    // Odd sizes with large alignments.
    VkMemoryRequirements odd = req;
    odd.size = 1000;
    odd.alignment = 4096;
    auto d = allocator.allocate(odd, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(d.ok());
    CHECK(d.value().offset % 4096u == 0u);
    CHECK(d.value().offset >= c.value().offset + 4096u);
    odd.alignment = 1024;
    auto e = allocator.allocate(odd, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(e.ok());
    CHECK(e.value().offset % 1024u == 0u);
    CHECK(e.value().offset >= d.value().offset + 1000u);

    // Free b then a: the two ranges coalesce, so an 8 KiB request fits exactly at a's offset.
    allocator.free(b.value());
    allocator.free(b.value()); // double free is ignored
    allocator.free(a.value());
    VkMemoryRequirements big = req;
    big.size = 8192;
    auto f = allocator.allocate(big, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(f.ok());
    CHECK(f.value().memory == c.value().memory);
    CHECK(f.value().offset == a.value().offset);
    CHECK(allocator.stats().blockCount == 1u);

    // Dedicated allocation above the threshold, released on free.
    VkMemoryRequirements huge = req;
    huge.size = 100u << 10;
    auto g = allocator.allocate(huge, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(g.ok());
    CHECK(g.value().dedicated);
    CHECK(g.value().offset == 0u);
    CHECK(allocator.stats().dedicatedBlockCount == 1u);
    allocator.free(g.value());
    CHECK(allocator.stats().dedicatedBlockCount == 0u);

    // Linear vs optimal resources: separate blocks only when bufferImageGranularity > 1.
    auto opt = allocator.allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, AllocationTiling::Optimal);
    REQUIRE(opt.ok());
    const DeviceAllocatorStats st = allocator.stats();
    if (st.bufferImageGranularity > 1u) {
        CHECK(opt.value().memory != c.value().memory);
        CHECK(st.blockCount == 2u);
    } else {
        CHECK(opt.value().memory == c.value().memory);
    }
    allocator.free(opt.value());

    // Everything freed: the block coalesces back to one free range and stays cached.
    allocator.free(c.value());
    allocator.free(d.value());
    allocator.free(e.value());
    allocator.free(f.value());
    DeviceAllocatorStats empty = allocator.stats();
    CHECK(empty.allocationCount == 0u);
    CHECK(empty.blockCount == empty.emptyBlockCount);
    CHECK(empty.blockCount >= 1u);
    VkMemoryRequirements whole = req;
    whole.size = 32u << 10; // == threshold: still sub-allocated, must fit at offset 0 after coalescing
    auto w = allocator.allocate(whole, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(w.ok());
    CHECK_FALSE(w.value().dedicated);
    CHECK(w.value().offset == 0u);
    allocator.free(w.value());
    allocator.releaseEmptyBlocks();
    CHECK(allocator.stats().blockCount == 0u);

    // Errors.
    VkMemoryRequirements zero = req;
    zero.size = 0;
    CHECK(allocator.allocate(zero, 0).status().code == StatusCode::InvalidArgument);
    DeviceAllocator none;
    CHECK(none.allocate(req, 0).status().code == StatusCode::InvalidArgument);
    CHECK(GpuBuffer::createSuballocated(ctx, none, 64, kUsage, kHostMem).status().code == StatusCode::InvalidArgument);
    DeviceAllocatorDesc badDesc;
    badDesc.blockSize = 0;
    CHECK(DeviceAllocator::create(ctx, badDesc).status().code == StatusCode::InvalidArgument);
}

TEST_CASE("Vulkan v0.3: sub-allocated buffers outlive their DeviceAllocator object") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();

    GpuBuffer buf;
    {
        auto allocRes = DeviceAllocator::create(ctx);
        REQUIRE(allocRes.ok());
        DeviceAllocator allocator = std::move(allocRes.value());
        auto b = GpuBuffer::createSuballocated(ctx, allocator, 256, kUsage, kHostMem);
        REQUIRE(b.ok());
        buf = std::move(b.value());
    }
    std::vector<uint32_t> data(64);
    for (uint32_t i = 0; i < 64; ++i) data[i] = i * 3u;
    REQUIRE(buf.uploadHost(data.data(), 256).ok());
    CHECK(readU32(buf, 64) == data);
    CHECK(buf.uploadHost(data.data(), 256, 4).code == StatusCode::OutOfRange);
    buf.destroy();
    CHECK_FALSE(buf.valid());
}

namespace {

// Move-only object recording its destruction (moved-from instances record nothing).
struct Tracked {
    Tracked(int id, std::vector<int>* log) : id_(id), log_(log) {}
    Tracked(Tracked&& o) noexcept : id_(o.id_), log_(std::exchange(o.log_, nullptr)) {}
    Tracked& operator=(Tracked&&) = delete;
    Tracked(const Tracked&) = delete;
    ~Tracked() {
        if (log_ != nullptr) log_->push_back(id_);
    }
    int id_;
    std::vector<int>* log_;
};

// Retires another object into the same queue from its destructor.
struct Chained {
    Chained(RetireQueue* q, std::vector<int>* log) : q_(q), log_(log) {}
    Chained(Chained&& o) noexcept : q_(std::exchange(o.q_, nullptr)), log_(o.log_) {}
    Chained& operator=(Chained&&) = delete;
    Chained(const Chained&) = delete;
    ~Chained() {
        if (q_ != nullptr) {
            log_->push_back(100);
            q_->retire(Tracked{101, log_}, 50);
        }
    }
    RetireQueue* q_;
    std::vector<int>* log_;
};

} // namespace

TEST_CASE("Vulkan v0.3: RetireQueue destroys by token in retire order") {
    std::vector<int> log;
    {
        RetireQueue q;
        CHECK(q.empty());
        q.retire(Tracked{1, &log}, 1);
        q.retire(Tracked{2, &log}, 3);
        q.retire(Tracked{3, &log}, 2);
        q.retire(Tracked{4, &log}, 1);
        q.retireCallback([&log]() { log.push_back(5); }, 2);
        CHECK(q.size() == 5u);
        CHECK(log.empty());

        CHECK(q.collectGarbage(0) == 0u);
        CHECK(log.empty());
        CHECK(q.collectGarbage(1) == 2u);
        CHECK(log == std::vector<int>{1, 4});
        CHECK(q.collectGarbage(2) == 2u);
        CHECK(log == std::vector<int>{1, 4, 3, 5});
        CHECK(q.size() == 1u);

        // Re-entrant retire from a destructor: kept for a later collection.
        q.retire(Chained{&q, &log}, 3);
        CHECK(q.collectGarbage(3) == 2u);
        CHECK(log == std::vector<int>{1, 4, 3, 5, 2, 100});
        CHECK(q.size() == 1u);

        // Move transfers ownership; the destination's destructor destroys the rest.
        RetireQueue moved = std::move(q);
        CHECK(q.empty());
        CHECK(moved.size() == 1u);
        q.retire(Tracked{6, &log}, 99);
        q.clear();
        CHECK(log.back() == 6);
        moved.retire(Tracked{7, &log}, 10);
    }
    CHECK(log == std::vector<int>{1, 4, 3, 5, 2, 100, 6, 101, 7});
}

TEST_CASE("Vulkan v0.3: RetireQueue with SubmitContext tickets and GPU buffers") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const VkContext& ctx = h.ctx();

    auto scRes = SubmitContext::create(ctx, h.queue());
    REQUIRE(scRes.ok());
    SubmitContext sc = std::move(scRes.value());
    auto allocRes = DeviceAllocator::create(ctx);
    REQUIRE(allocRes.ok());
    DeviceAllocator allocator = std::move(allocRes.value());

    RetireQueue retire;
    for (uint32_t i = 0; i < 8; ++i) {
        auto b = GpuBuffer::createSuballocated(ctx, allocator, 1u << 16, kUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        REQUIRE(b.ok());
        GpuBuffer buf = std::move(b.value());
        auto t = sc.submitAsync([&](VkCommandBuffer cmd) {
            ctx.barrierAllComputeTransfer(cmd); // order after earlier submissions (syncval)
            ctx.table().vkCmdFillBuffer(cmd, buf.handle(), 0, VK_WHOLE_SIZE, i);
        });
        REQUIRE(t.ok());
        // The buffer may still be in use: hand it to the queue with the ticket value.
        retire.retire(std::move(buf), t.value().value);
        (void)retire.collectGarbage(sc.completedValue());
        CHECK(retire.size() <= sc.ringSize());
    }
    CHECK(allocator.stats().allocationCount == retire.size());
    REQUIRE(sc.waitIdle().ok());
    CHECK(sc.completedValue() == sc.lastSubmitted().value);
    (void)retire.collectGarbage(sc.completedValue());
    CHECK(retire.empty());
    CHECK(allocator.stats().allocationCount == 0u);
    CHECK(h.validationErrorCount() == 0u);
}
