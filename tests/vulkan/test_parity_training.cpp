// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <cmath>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

TEST_CASE("GPU vs CPU Training Parity 2D: MultiResGrid2D + MLP + L2 + Adam + EMA") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeGrid2D(4, 2, 4, 1.8f);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.loss = LossType::L2;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 2e-2f;
    cfg.optimizer.encodingLearningRate = 3e-2f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.optimizer.lossScale = 128.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.95f;
    cfg.seed = 42;

    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpuNet = cpuRes.value();

    constexpr uint32_t N = 256;
    VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

    std::vector<float> inputs(N * 2);
    std::vector<float> targets(N * 3);
    Rng rng(1001);
    for (uint32_t i = 0; i < N; ++i) {
        const float u = rng.nextUniform(0.02f, 0.98f);
        const float v = rng.nextUniform(0.02f, 0.98f);
        inputs[i * 2 + 0] = u;
        inputs[i * 2 + 1] = v;
        targets[i * 3 + 0] = 0.5f + 0.4f * std::sin(6.283185f * u) * std::cos(3.141592f * v);
        targets[i * 3 + 1] = 0.3f + 0.5f * u * v;
        targets[i * 3 + 2] = 0.5f + 0.35f * std::cos(6.283185f * (u - v));
    }

    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);

    // 1. Strict step-for-step parity over 10 steps
    float cpuLoss = 0.0f;
    float gpuLoss = 0.0f;
    for (int step = 0; step < 10; ++step) {
        cpuLoss = cpuNet.trainStep(inputs, targets, N);
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N);
        }).ok());
        auto glRes = vkNet.readLastLoss(h.queue(), h.commandPool());
        REQUIRE(glRes.ok());
        gpuLoss = glRes.value();
    }
    INFO("2D 10-step parity: cpuLoss=" << cpuLoss << " gpuLoss=" << gpuLoss);
    CHECK(std::fabs(cpuLoss - gpuLoss) < 2e-3f);

    // Check downloaded master & EMA weight parity
    auto gpuSnapRes = CpuNetwork::create(cfg);
    REQUIRE(gpuSnapRes.ok());
    auto& gpuSnap = gpuSnapRes.value();
    REQUIRE(vkNet.downloadToCpu(h.queue(), h.commandPool(), gpuSnap).ok());

    float maxMlpDiff = 0.0f;
    for (size_t i = 0; i < cpuNet.mlpMasterParams().size(); ++i) {
        maxMlpDiff = std::max(maxMlpDiff, std::fabs(cpuNet.mlpMasterParams()[i] - gpuSnap.mlpMasterParams()[i]));
    }
    float maxEmaDiff = 0.0f;
    for (size_t i = 0; i < cpuNet.mlpEmaParams().size(); ++i) {
        maxEmaDiff = std::max(maxEmaDiff, std::fabs(cpuNet.mlpEmaParams()[i] - gpuSnap.mlpEmaParams()[i]));
    }
    INFO("2D 10-step weight parity: maxMlpDiff=" << maxMlpDiff << " maxEmaDiff=" << maxEmaDiff);
    CHECK(maxMlpDiff < 1e-2f);
    CHECK(maxEmaDiff < 1e-2f);

    // 2. Continue training purely on GPU for 100 steps (batched in one command buffer!)
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int s = 0; s < 100; ++s) {
            vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N);
        }
    }).ok());
    auto finalGpuLoss = vkNet.readLastLoss(h.queue(), h.commandPool());
    REQUIRE(finalGpuLoss.ok());
    INFO("2D GPU 110-step finalLoss=" << finalGpuLoss.value());
    CHECK(finalGpuLoss.value() < 0.008f);
}

TEST_CASE("GPU vs CPU Training Parity 3D HDR (NRC): HashGrid3D + SH + OneBlob + RelativeL2 + Indirect + EMA") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(6, 2, 4, 1.5f, 10)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.mlp.safeExpMaxLog = 8.0f;
    cfg.loss = LossType::RelativeL2;
    cfg.lossEpsilon = 1e-2f;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 1.5e-2f;
    cfg.optimizer.encodingLearningRate = 2.5e-2f;
    cfg.optimizer.epsilon = 1e-12f;
    cfg.optimizer.lossScale = 128.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.95f;
    cfg.seed = 2026;

    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpuNet = cpuRes.value();

    constexpr uint32_t kMaxN = 320;
    constexpr uint32_t N = 256;
    VkNetworkCreateInfo vci{cfg, kMaxN, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

    std::vector<float> inputs(kMaxN * 7, 0.5f);
    std::vector<float> targets(kMaxN * 3, 1.0f);
    Rng rng(2002);
    for (uint32_t i = 0; i < N; ++i) {
        const float px = rng.nextUniform(0.05f, 0.95f);
        const float py = rng.nextUniform(0.05f, 0.95f);
        const float pz = rng.nextUniform(0.05f, 0.95f);
        const float dx = rng.nextUniform(-1.0f, 1.0f);
        const float dy = rng.nextUniform(-1.0f, 1.0f);
        const float dz = rng.nextUniform(-1.0f, 1.0f) + 0.25f;
        const float invLen = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
        const float rough = rng.nextUniform(0.05f, 0.95f);

        inputs[i * 7 + 0] = px;
        inputs[i * 7 + 1] = py;
        inputs[i * 7 + 2] = pz;
        inputs[i * 7 + 3] = dx * invLen;
        inputs[i * 7 + 4] = dy * invLen;
        inputs[i * 7 + 5] = dz * invLen;
        inputs[i * 7 + 6] = rough;

        const float spec = std::pow(std::max(0.0f, dz * invLen), 4.0f) * (1.0f - rough);
        targets[i * 3 + 0] = 0.08f + 15.0f * px * px + 20.0f * spec;
        targets[i * 3 + 1] = 0.10f + 8.0f * py + 12.0f * spec;
        targets[i * 3 + 2] = 0.05f + 5.0f * (1.0f - pz) + 8.0f * spec;
    }

    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);
    std::vector<uint32_t> countVec = {N, 0, 0, 0};
    auto countBuf = h.makeHostStorageBuffer(countVec);

    // 1. Parity over 8 indirect training steps vs CPU
    float cpuLoss0 = 0.0f, cpuLoss = 0.0f, gpuLoss0 = 0.0f, gpuLoss = 0.0f;
    for (int step = 0; step < 8; ++step) {
        cpuLoss = cpuNet.trainStep(inputs, targets, N);
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            vkNet.recordTrainStepIndirect(cmd, inBuf.slice(), tgtBuf.slice(), countBuf.slice(), kMaxN);
        }).ok());
        auto gl = vkNet.readLastLoss(h.queue(), h.commandPool());
        REQUIRE(gl.ok());
        gpuLoss = gl.value();
        if (step == 0) {
            cpuLoss0 = cpuLoss;
            gpuLoss0 = gpuLoss;
        }
    }

    INFO("3D HDR NRC step0: cpu=" << cpuLoss0 << " gpu=" << gpuLoss0
         << " | step7: cpu=" << cpuLoss << " gpu=" << gpuLoss);
    CHECK(std::fabs(cpuLoss0 - gpuLoss0) < 1e-3f);
    CHECK(std::fabs(cpuLoss - gpuLoss) < 5e-2f);

    // 2. Run 120 indirect training steps on GPU and verify strong HDR convergence
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        for (int s = 0; s < 120; ++s) {
            vkNet.recordTrainStepIndirect(cmd, inBuf.slice(), tgtBuf.slice(), countBuf.slice(), kMaxN);
        }
    }).ok());
    auto finalLoss = vkNet.readLastLoss(h.queue(), h.commandPool());
    REQUIRE(finalLoss.ok());
    INFO("3D HDR NRC GPU 128-step finalLoss=" << finalLoss.value());
    CHECK(finalLoss.value() < gpuLoss0 * 0.05f);
    CHECK(finalLoss.value() < 0.08f);

    // 3. GPU EMA temporal stability under noisy online targets
    auto outRawBuf = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
    auto outEmaBuf = h.makeEmptyHostStorageBuffer(N * 3 * sizeof(float));
    std::vector<float> prevRaw(N * 3), curRaw(N * 3), prevEma(N * 3), curEma(N * 3);

    auto readInfer = [&](std::vector<float>& rawDst, std::vector<float>& emaDst) {
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            vkNet.recordInfer(cmd, inBuf.slice(), outRawBuf.slice(), N, false);
            h.ctx().barrierComputeToCompute(cmd);
            vkNet.recordInfer(cmd, inBuf.slice(), outEmaBuf.slice(), N, true);
        }).ok());
        REQUIRE(outRawBuf.downloadHost(rawDst.data(), rawDst.size() * sizeof(float)).ok());
        REQUIRE(outEmaBuf.downloadHost(emaDst.data(), emaDst.size() * sizeof(float)).ok());
    };

    readInfer(prevRaw, prevEma);
    double rawJitter = 0.0;
    double emaJitter = 0.0;
    std::vector<float> noisyTargets = targets;

    for (int f = 0; f < 16; ++f) {
        for (size_t i = 0; i < N * 3; ++i) {
            noisyTargets[i] = std::max(0.02f, targets[i] * rng.nextUniform(0.5f, 1.8f));
        }
        REQUIRE(tgtBuf.uploadHost(noisyTargets.data(), noisyTargets.size() * sizeof(float)).ok());
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N);
        }).ok());
        readInfer(curRaw, curEma);

        for (size_t i = 0; i < N * 3; ++i) {
            rawJitter += std::fabs(curRaw[i] - prevRaw[i]);
            emaJitter += std::fabs(curEma[i] - prevEma[i]);
        }
        prevRaw = curRaw;
        prevEma = curEma;
    }

    INFO("GPU EMA stability: rawJitter=" << rawJitter << " emaJitter=" << emaJitter);
    CHECK(emaJitter < rawJitter * 0.5);
}
