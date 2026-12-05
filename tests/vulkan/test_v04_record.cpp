// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.4 record* forms of the synchronous transfers (handoff request 1) and determinism (request 12):
// every record* form gives the bits of its synchronous form; frozen weights do not move; a recorded
// reset followed by the same steps reproduces the same network bit for bit.

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/vk/allocator.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

NetworkConfig makeConfig(bool gridEncoding) {
    NetworkConfig cfg;
    cfg.encoding = gridEncoding ? EncodingConfig::makeGrid2D(4, 2, 8, 1.6f) : EncodingConfig::makeFrequency(2, 6, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.loss = LossType::L2;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 1e-2f;
    cfg.optimizer.encodingLearningRate = 2e-2f;
    cfg.optimizer.lossScale = 64.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.9f;
    cfg.networkCount = 2;
    cfg.seed = 17;
    return cfg;
}

struct Data {
    std::vector<float> in, tgt;
};

Data makeData(uint32_t n, uint32_t outDim) {
    Data d;
    d.in.resize(static_cast<size_t>(n) * 2);
    d.tgt.resize(static_cast<size_t>(n) * outDim);
    Rng rng(5);
    for (auto& x : d.in) x = rng.nextUniform(0.02f, 0.98f);
    for (auto& y : d.tgt) y = rng.nextUniform(0.1f, 0.9f);
    return d;
}

// Host-owned staging range (what an engine would sub-allocate from its upload ring).
struct HostStaging {
    std::unique_ptr<DeviceAllocator> allocator; // sub-allocated buffers stay mapped
    GpuBuffer buffer;
    void* mapped = nullptr;

    static HostStaging create(const VkContext& ctx, VkDeviceSize bytes) {
        HostStaging s;
        auto alloc = DeviceAllocator::create(ctx);
        REQUIRE(alloc.ok());
        s.allocator = std::make_unique<DeviceAllocator>(std::move(alloc.value()));
        auto res = GpuBuffer::createSuballocated(ctx, *s.allocator, std::max<VkDeviceSize>(bytes + 64u, 16u),
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        REQUIRE(res.ok());
        s.buffer = std::move(res.value());
        s.mapped = s.buffer.mappedData();
        REQUIRE(s.mapped != nullptr);
        return s;
    }
    // A range that does not start at 0, as a ring allocation would.
    [[nodiscard]] StagingRange range(VkDeviceSize bytes) const {
        return StagingRange{buffer.slice(64, bytes), static_cast<std::byte*>(mapped) + 64};
    }
};

std::vector<float> infer(VkTestHarness& h, VkNetwork& net, const std::vector<float>& in, uint32_t n,
                         uint32_t networkId) {
    auto inBuf = h.makeHostStorageBuffer(in);
    auto outBuf = h.makeEmptyHostStorageBuffer(static_cast<VkDeviceSize>(n) * net.outputDim() * sizeof(float));
    Status st = Status::success();
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        st = net.recordInfer(cmd, inBuf.slice(), outBuf.slice(), n, true, networkId);
    }).ok());
    REQUIRE(st.ok());
    std::vector<float> out(static_cast<size_t>(n) * net.outputDim());
    REQUIRE(outBuf.downloadHost(out.data(), out.size() * sizeof(float)).ok());
    return out;
}

void train(VkTestHarness& h, VkNetwork& net, const Data& d, uint32_t n, uint32_t steps) {
    auto inBuf = h.makeHostStorageBuffer(d.in);
    auto tgtBuf = h.makeHostStorageBuffer(d.tgt);
    Status st = Status::success();
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        for (uint32_t s = 0; s < steps && st.ok(); ++s) {
            for (uint32_t id = 0; id < net.config().networkCount && st.ok(); ++id) {
                st = net.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), n, id);
            }
        }
    }).ok());
    REQUIRE(st.ok());
}

bool sameBits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

VkNetwork makeNet(VkTestHarness& h, const NetworkConfig& cfg, bool deterministic = false) {
    VkNetworkCreateInfo ci{cfg, 256, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    ci.deterministicReductions = deterministic;
    auto res = VkNetwork::create(h.ctx(), ci);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    return std::move(res.value());
}

} // namespace

TEST_CASE("v0.4: recordUploadFromCpu / recordDownloadToCpu match the synchronous forms") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const NetworkConfig cfg = makeConfig(true);
    auto cpu = CpuNetwork::create(cfg);
    REQUIRE(cpu.ok());
    constexpr uint32_t N = 128;
    const Data d = makeData(N, 3);

    VkNetwork a = makeNet(h, cfg);
    VkNetwork b = makeNet(h, cfg);
    REQUIRE(a.uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());

    HostStaging stg = HostStaging::create(h.ctx(), std::max(b.uploadStagingBytes(), b.downloadStagingBytes()));
    CHECK_FALSE(b.recordUploadFromCpu(VK_NULL_HANDLE, cpu.value(), stg.range(b.uploadStagingBytes() - 16)).ok());
    Status st = Status::success();
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        st = b.recordUploadFromCpu(cmd, cpu.value(), stg.range(b.uploadStagingBytes()));
    }).ok());
    REQUIRE_MESSAGE(st.ok(), st.message);

    CHECK(sameBits(infer(h, a, d.in, N, 1), infer(h, b, d.in, N, 1)));
    train(h, a, d, N, 3);
    train(h, b, d, N, 3);

    // Synchronous download vs recorded download + apply, of the same network.
    auto cpuA = CpuNetwork::create(cfg);
    auto cpuB = CpuNetwork::create(cfg);
    REQUIRE(cpuA.ok());
    REQUIRE(cpuB.ok());
    REQUIRE(b.downloadToCpu(h.queue(), h.commandPool(), cpuA.value()).ok());
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        st = b.recordDownloadToCpu(cmd, stg.range(b.downloadStagingBytes()).buffer);
    }).ok());
    REQUIRE(st.ok());
    REQUIRE(b.applyDownloadToCpu(static_cast<std::byte*>(stg.mapped) + 64, b.downloadStagingBytes(), cpuB.value()).ok());
    CHECK(sameBits(cpuA.value().mlpMasterParams(), cpuB.value().mlpMasterParams()));
    CHECK(sameBits(cpuA.value().mlpEmaParams(), cpuB.value().mlpEmaParams()));
    CHECK(sameBits(cpuA.value().encMasterParams(), cpuB.value().encMasterParams()));
    CHECK(sameBits(cpuA.value().mlpOptimStates()[1].m, cpuB.value().mlpOptimStates()[1].m));
    CHECK(cpuB.value().mlpOptimStates()[0].step == 3u);
    CHECK(cpuB.value().mlpOptimStates()[1].step == 3u);
    CHECK(cpuB.value().encOptimStates()[1].step == 3u);
    // The CPU copy downloaded from b, uploaded into a, gives b's outputs.
    REQUIRE(a.uploadFromCpu(h.queue(), h.commandPool(), cpuB.value()).ok());
    CHECK(sameBits(infer(h, a, d.in, N, 1), infer(h, b, d.in, N, 1)));
}

TEST_CASE("v0.4: train state, layer upload and reset in record form") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const NetworkConfig cfg = makeConfig(false);
    constexpr uint32_t N = 96;
    const Data d = makeData(N, 3);
    VkNetwork net = makeNet(h, cfg);
    HostStaging stg = HostStaging::create(h.ctx(), net.uploadStagingBytes());
    Status st = Status::success();

    // Reset recorded = reset synchronous.
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        st = net.recordReinitialize(cmd, stg.range(net.uploadStagingBytes()), 99);
    }).ok());
    REQUIRE(st.ok());
    const auto afterRecordedReset = infer(h, net, d.in, N, 0);
    REQUIRE(net.reinitialize(h.queue(), h.commandPool(), 99).ok());
    CHECK(sameBits(afterRecordedReset, infer(h, net, d.in, N, 0)));

    train(h, net, d, N, 2);
    auto sync = net.readTrainState(h.queue(), h.commandPool(), 1);
    REQUIRE(sync.ok());
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        st = net.recordTrainStateReadback(cmd, stg.range(VkNetwork::kTrainStateBytes).buffer, 1);
    }).ok());
    REQUIRE(st.ok());
    auto rec = VkNetwork::decodeTrainState(static_cast<std::byte*>(stg.mapped) + 64, VkNetwork::kTrainStateBytes);
    REQUIRE(rec.ok());
    CHECK(rec.value().mlpStep == 2u);
    CHECK(rec.value().mlpStep == sync.value().mlpStep);
    CHECK(rec.value().loss == sync.value().loss);
    CHECK(rec.value().lossScale == sync.value().lossScale);
    CHECK(net.lastTrainedNetwork() == 1u);
    CHECK_FALSE(VkNetwork::decodeTrainState(stg.mapped, 16).ok());

    // Layer upload: recorded and synchronous forms give the same network.
    std::vector<float> w(32u * 32u), bias(32u);
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.01f * static_cast<float>((i * 7u) % 23u) - 0.1f;
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = 0.02f * static_cast<float>(i % 5u);
    const uint64_t layerBytes = net.mlpLayerStagingBytes(1);
    CHECK(layerBytes > 0u);
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        st = net.recordUploadMlpLayer(cmd, stg.range(layerBytes), 0, 1, w, bias);
    }).ok());
    REQUIRE_MESSAGE(st.ok(), st.message);
    const auto recorded = infer(h, net, d.in, N, 0);
    REQUIRE(net.uploadMlpLayer(h.queue(), h.commandPool(), 0, 1, w, bias).ok());
    CHECK(sameBits(recorded, infer(h, net, d.in, N, 0)));
}

TEST_CASE("v0.4: frozen weights and reproducible reset (determinism)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const NetworkConfig cfg = makeConfig(false); // no trainable encoding: fully ordered reductions
    constexpr uint32_t N = 200;
    const Data d = makeData(N, 3);
    VkNetwork net = makeNet(h, cfg, /*deterministic=*/true);
    REQUIRE(net.trainingEnabled());
    REQUIRE(net.reinitialize(h.queue(), h.commandPool(), 5).ok());
    train(h, net, d, N, 2);
    const auto before = infer(h, net, d.in, N, 0);
    auto stepBefore = net.readStepCount(h.queue(), h.commandPool(), 0);
    REQUIRE(stepBefore.ok());

    net.setWeightsFrozen(true);
    CHECK(net.weightsFrozen());
    train(h, net, d, N, 4);
    CHECK(sameBits(before, infer(h, net, d.in, N, 0)));
    auto stepFrozen = net.readStepCount(h.queue(), h.commandPool(), 0);
    REQUIRE(stepFrozen.ok());
    CHECK(stepFrozen.value() == stepBefore.value());

    net.setWeightsFrozen(false);
    train(h, net, d, N, 1);
    auto stepAfter = net.readStepCount(h.queue(), h.commandPool(), 0);
    REQUIRE(stepAfter.ok());
    CHECK(stepAfter.value() == stepBefore.value() + 1u);

    // Known state + same steps = same bits, twice.
    HostStaging stg = HostStaging::create(h.ctx(), net.uploadStagingBytes());
    std::vector<float> runs[2];
    for (auto& run : runs) {
        Status st = Status::success();
        REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
            st = net.recordReinitialize(cmd, stg.range(net.uploadStagingBytes()), 5);
        }).ok());
        REQUIRE(st.ok());
        train(h, net, d, N, 3);
        run = infer(h, net, d.in, N, 1);
    }
    CHECK(sameBits(runs[0], runs[1]));
}
