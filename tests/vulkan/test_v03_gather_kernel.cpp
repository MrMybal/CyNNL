// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.3 GPU reservoir gather (roadmap I13): GatherKernel rows == pool[cynnl::gatherIndex(...)] for
// several seeds and pool counts, direct and GPU (indirect) counts, sequentialIfFits both ways, then
// the gathered batch feeds VkNetwork::recordTrainStepIndirect.

#include "cynnl/core/gather.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/vk/gather_kernel.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

constexpr uint32_t kInDim = 5;
constexpr uint32_t kTgtDim = 3;
constexpr uint32_t kPoolCapacity = 5000;
constexpr uint32_t kMaxBatch = 777; // not a multiple of 64

// Row r of the pool holds values that identify r exactly (floats < 2^24).
float poolInValue(uint32_t r, uint32_t d) { return static_cast<float>(r * 16u + d); }
float poolTgtValue(uint32_t r, uint32_t d) { return -static_cast<float>(r * 8u + d) - 0.5f; }

struct GatherCase {
    uint64_t seed;
    uint32_t poolCount;   // the real pool count (direct, or written to the GPU count buffer)
    uint32_t maxPool;     // clamp for the GPU count
    uint32_t batchSize;
    bool sequentialIfFits;
    bool indirect;
};

// Expected (CPU) batch: the rule of CpuNetwork::trainStepGather.
std::vector<uint32_t> expectedRows(const GatherCase& c) {
    const uint32_t count = c.indirect ? std::min(c.poolCount, c.maxPool) : c.poolCount;
    std::vector<uint32_t> rows;
    if (count == 0u || c.batchSize == 0u) return rows;
    if (c.sequentialIfFits && count <= c.batchSize) {
        for (uint32_t i = 0; i < count; ++i) rows.push_back(i);
        return rows;
    }
    for (uint32_t i = 0; i < c.batchSize; ++i) rows.push_back(gatherIndex(c.seed, i, count));
    return rows;
}

} // namespace

TEST_CASE("Vulkan v0.3 I13: GPU gather == CPU gatherIndex") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    auto gRes = GatherKernel::create(h.ctx());
    REQUIRE(gRes.ok());
    GatherKernel& gather = gRes.value();

    std::vector<float> poolIn(kPoolCapacity * kInDim), poolTgt(kPoolCapacity * kTgtDim);
    for (uint32_t r = 0; r < kPoolCapacity; ++r) {
        for (uint32_t d = 0; d < kInDim; ++d) poolIn[r * kInDim + d] = poolInValue(r, d);
        for (uint32_t d = 0; d < kTgtDim; ++d) poolTgt[r * kTgtDim + d] = poolTgtValue(r, d);
    }
    auto poolInBuf = h.makeHostStorageBuffer(poolIn);
    auto poolTgtBuf = h.makeHostStorageBuffer(poolTgt);
    // Count words at byte offsets 0 and 12 (the second exercises an unaligned 4-byte offset).
    auto poolCountBuf = h.makeEmptyHostStorageBuffer(64);
    auto outCountBuf = h.makeEmptyHostStorageBuffer(64);
    auto outInBuf = h.makeEmptyHostStorageBuffer(kMaxBatch * kInDim * sizeof(float));
    auto outTgtBuf = h.makeEmptyHostStorageBuffer(kMaxBatch * kTgtDim * sizeof(float));

    std::vector<GatherCase> cases;
    const uint64_t seeds[] = {0ull, 1ull, 42ull, 0x123456789ABCDEF0ull, ~0ull};
    const uint32_t pools[] = {1u, 97u, 777u, 1000u, 5000u};
    for (const uint64_t seed : seeds) {
        for (const uint32_t pool : pools) {
            for (const bool seq : {false, true}) {
                cases.push_back({seed, pool, kPoolCapacity, 512u, seq, false});
                cases.push_back({seed, pool, kPoolCapacity, kMaxBatch, seq, true});
            }
        }
    }
    // GPU count above maxPool is clamped; empty pool / empty batch give a batch of 0.
    cases.push_back({7ull, 4000u, 300u, 256u, false, true});
    cases.push_back({7ull, 4000u, 300u, 512u, true, true}); // clamped count 300 fits: sequential
    cases.push_back({9ull, 0u, kPoolCapacity, 256u, false, false});
    cases.push_back({9ull, 0u, kPoolCapacity, 256u, true, true});
    cases.push_back({9ull, 100u, kPoolCapacity, 0u, false, false});

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const GatherCase& c = cases[ci];
        CAPTURE(ci);
        CAPTURE(c.seed);
        CAPTURE(c.poolCount);
        CAPTURE(c.batchSize);
        CAPTURE(c.sequentialIfFits);
        CAPTURE(c.indirect);

        const uint32_t countWordOffset = (ci % 2u == 0u) ? 0u : 3u;
        std::vector<uint32_t> countWords(16, 0xDEADBEEFu);
        countWords[countWordOffset] = c.poolCount;
        REQUIRE(poolCountBuf.uploadHost(countWords.data(), countWords.size() * sizeof(uint32_t)).ok());
        const std::vector<uint32_t> sentinel(16, 0xFFFFFFFFu);
        REQUIRE(outCountBuf.uploadHost(sentinel.data(), sentinel.size() * sizeof(uint32_t)).ok());

        GatherRecordInfo info{};
        info.poolInputs = poolInBuf.slice();
        info.poolTargets = poolTgtBuf.slice();
        if (c.indirect) {
            info.poolCountSlice = poolCountBuf.slice(countWordOffset * 4u, 4u);
            info.maxPool = c.maxPool;
        } else {
            info.poolCount = c.poolCount;
        }
        info.batchSize = c.batchSize;
        info.seed = c.seed;
        info.sequentialIfFits = c.sequentialIfFits;
        info.inputDim = kInDim;
        info.targetDim = kTgtDim;
        info.outInputs = outInBuf.slice();
        info.outTargets = outTgtBuf.slice();
        info.outCount = outCountBuf.slice(countWordOffset * 4u, 4u);

        Status recSt = Status::success();
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            recSt = gather.record(cmd, info);
            h.ctx().barrierToHost(cmd);
        }).ok());
        REQUIRE(recSt.ok());

        const std::vector<uint32_t> rows = expectedRows(c);
        std::vector<uint32_t> outCount(16);
        REQUIRE(outCountBuf.downloadHost(outCount.data(), outCount.size() * sizeof(uint32_t)).ok());
        CHECK(outCount[countWordOffset] == rows.size());

        std::vector<float> outIn(kMaxBatch * kInDim), outTgt(kMaxBatch * kTgtDim);
        REQUIRE(outInBuf.downloadHost(outIn.data(), outIn.size() * sizeof(float)).ok());
        REQUIRE(outTgtBuf.downloadHost(outTgt.data(), outTgt.size() * sizeof(float)).ok());
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < rows.size(); ++i) {
            for (uint32_t d = 0; d < kInDim; ++d) {
                if (outIn[i * kInDim + d] != poolInValue(rows[i], d)) ++mismatches;
            }
            for (uint32_t d = 0; d < kTgtDim; ++d) {
                if (outTgt[i * kTgtDim + d] != poolTgtValue(rows[i], d)) ++mismatches;
            }
        }
        CHECK(mismatches == 0u);
    }

    // Positional overload, no count output, then argument validation.
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        CHECK(gather.record(cmd, poolInBuf.slice(), poolTgtBuf.slice(), BufferSlice{}, 1000u, 0u, 64u, 5ull,
                            false, kInDim, kTgtDim, outInBuf.slice(), outTgtBuf.slice(), BufferSlice{}).ok());
        GatherRecordInfo bad{};
        bad.poolInputs = poolInBuf.slice();
        bad.poolTargets = poolTgtBuf.slice();
        bad.poolCount = 10u;
        bad.batchSize = 64u;
        bad.inputDim = kInDim;
        bad.targetDim = kTgtDim;
        bad.outInputs = outInBuf.slice();
        bad.outTargets = outTgtBuf.slice();
        GatherRecordInfo b1 = bad;
        b1.inputDim = 0u;
        CHECK_FALSE(gather.record(cmd, b1).ok());
        GatherRecordInfo b2 = bad;
        b2.poolCount = kPoolCapacity + 1u; // pool buffers too small
        CHECK_FALSE(gather.record(cmd, b2).ok());
        GatherRecordInfo b3 = bad;
        b3.batchSize = kMaxBatch + 1u; // output buffers too small
        CHECK_FALSE(gather.record(cmd, b3).ok());
        GatherRecordInfo b4 = bad;
        b4.poolCountSlice = poolCountBuf.slice(0, 4);
        b4.maxPool = 0u; // required with a GPU count
        CHECK_FALSE(gather.record(cmd, b4).ok());
        GatherRecordInfo b5 = bad;
        b5.outCount = outCountBuf.slice(2, 4); // not 4-byte aligned
        CHECK_FALSE(gather.record(cmd, b5).ok());
    }).ok());
    std::vector<float> outIn(64 * kInDim);
    REQUIRE(outInBuf.downloadHost(outIn.data(), outIn.size() * sizeof(float)).ok());
    for (uint32_t i = 0; i < 64; ++i) {
        CHECK(outIn[i * kInDim] == poolInValue(gatherIndex(5ull, i, 1000u), 0));
    }
}

TEST_CASE("Vulkan v0.3 I13: gathered batch drives recordTrainStepIndirect") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeFrequency(kInDim, 4, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = kTgtDim;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 1e-3f;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());

    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxBatchSize = 1024;
    auto netRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(netRes.ok());
    VkNetwork& net = netRes.value();
    REQUIRE(net.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value()).ok());

    auto gRes = GatherKernel::create(h.ctx());
    REQUIRE(gRes.ok());

    constexpr uint32_t kPool = 3000;
    constexpr uint32_t kBatch = 512;
    Rng rng(777);
    std::vector<float> poolIn(kPool * kInDim), poolTgt(kPool * kTgtDim);
    for (auto& x : poolIn) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& y : poolTgt) y = rng.nextUniform(0.0f, 1.0f);
    auto poolInBuf = h.makeHostStorageBuffer(poolIn);
    auto poolTgtBuf = h.makeHostStorageBuffer(poolTgt);
    auto poolCountBuf = h.makeEmptyHostStorageBuffer(16);
    auto batchCountBuf = h.makeEmptyHostStorageBuffer(16);
    auto outInBuf = h.makeEmptyHostStorageBuffer(kBatch * kInDim * sizeof(float));
    auto outTgtBuf = h.makeEmptyHostStorageBuffer(kBatch * kTgtDim * sizeof(float));

    // Pool count 3000 > batch: 512 gathered samples; then 200 <= batch with sequentialIfFits: 200.
    const std::pair<uint32_t, uint32_t> runs[] = {{kPool, kBatch}, {200u, 200u}};
    uint64_t expectedSteps = 0;
    for (const auto& [count, expectedBatch] : runs) {
        CAPTURE(count);
        const uint32_t countWord = count;
        REQUIRE(poolCountBuf.uploadHost(&countWord, sizeof(countWord)).ok());
        Status gatherSt = Status::success(), trainSt = Status::success();
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            gatherSt = gRes.value().record(cmd, poolInBuf.slice(), poolTgtBuf.slice(), poolCountBuf.slice(0, 4),
                                           0u, kPool, kBatch, 1234ull + count, true, kInDim, kTgtDim,
                                           outInBuf.slice(), outTgtBuf.slice(), batchCountBuf.slice(0, 4));
            trainSt = net.recordTrainStepIndirect(cmd, outInBuf.slice(), outTgtBuf.slice(),
                                                  batchCountBuf.slice(0, 4), kBatch, 0);
        }).ok());
        REQUIRE(gatherSt.ok());
        REQUIRE(trainSt.ok());
        ++expectedSteps;

        auto stRes = net.readTrainState(h.queue(), h.commandPool(), 0);
        REQUIRE(stRes.ok());
        CHECK(stRes.value().lastSampleCount == expectedBatch);
        CHECK(stRes.value().lastStepApplied);
        CHECK(stRes.value().mlpStep == expectedSteps);
        CHECK(std::isfinite(stRes.value().loss));
    }
}
