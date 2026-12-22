// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// GPU side of the audit corrections of 0.4.2.

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

TEST_CASE("B5: a huge finite gradient skips the GPU step, like on the CPU") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeGrid2D(2, 2, 8, 2.0f);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 1;
    cfg.loss = LossType::L2;
    cfg.optimizer.dynamicLossScale = true;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpu = cpuRes.value();
    constexpr uint32_t N = 16;
    auto vkRes = VkNetwork::create(h.ctx(), {cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16});
    REQUIRE(vkRes.ok());
    auto& gpu = vkRes.value();
    REQUIRE(gpu.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());

    Rng rng(5);
    std::vector<float> in(N * 2), normal(N, 0.5f);
    for (auto& x : in) x = rng.nextUniform(0.05f, 0.95f);
    auto absurd = normal;
    absurd[3] = 1e25f;
    auto inBuf = h.makeHostStorageBuffer(in);
    auto normalBuf = h.makeHostStorageBuffer(normal);
    auto absurdBuf = h.makeHostStorageBuffer(absurd);
    const auto step = [&](const GpuBuffer& targets, const std::vector<float>& cpuTargets) {
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            gpu.recordTrainStep(cmd, inBuf.slice(), targets.slice(), N);
        }).ok());
        (void)cpu.trainStep(in, cpuTargets, N);
        auto snapshot = CpuNetwork::create(cfg);
        REQUIRE(snapshot.ok());
        REQUIRE(gpu.downloadToCpu(h.queue(), h.commandPool(), snapshot.value()).ok());
        return std::move(snapshot.value());
    };

    const CpuNetwork first = step(normalBuf, normal);
    const CpuNetwork skipped = step(absurdBuf, absurd);
    CHECK(skipped.mlpMasterParams() == first.mlpMasterParams());
    CHECK(skipped.encMasterParams() == first.encMasterParams());
    for (const auto* states : {&skipped.mlpOptimStates(), &skipped.encOptimStates()}) {
        CHECK((*states)[0].step == 1u);
        CHECK(std::all_of((*states)[0].v.begin(), (*states)[0].v.end(), [](float v) { return std::isfinite(v); }));
    }
    auto state = gpu.readTrainState(h.queue(), h.commandPool());
    REQUIRE(state.ok());
    CHECK(state.value().skippedSteps == 1u);
    CHECK(state.value().lossScale == cpu.mlpOptimStates()[0].currentLossScale);
    CHECK(state.value().mlpStep == cpu.mlpOptimStates()[0].step);

    const CpuNetwork next = step(normalBuf, normal);
    CHECK(next.mlpOptimStates()[0].step == 2u);
    CHECK(next.mlpMasterParams() != first.mlpMasterParams());
}
