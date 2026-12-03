// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"

#include <cmath>
#include <iostream>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

TEST_CASE("GPU vs CPU parity: GpuCoopMat & GpuCoopVec Inference (Direct + Indirect, 16..128)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const auto& caps = h.ctx().capabilities();

    // Case 4: width 64 with a 72-wide encoding (padded to 80) runs the 128-wide kernel variants with
    // padded groupshared rows (see sharedRowStride in mlp_coopmat.slang).
    const uint32_t widths[] = {16u, 32u, 64u, 128u, 64u};
    const Activation acts[] = {Activation::ReLU, Activation::SiLU, Activation::HardSwish, Activation::LeakyReLU,
                               Activation::ReLU};

    for (size_t idx = 0; idx < 5; ++idx) {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, (idx == 4) ? 48u : 8u)}
        }, true);
        cfg.mlp.hiddenWidth = widths[idx];
        cfg.mlp.hiddenLayers = static_cast<uint32_t>(1 + (idx % 4));
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = acts[idx];
        cfg.mlp.outputActivation = (idx == 2) ? Activation::SafeExp : Activation::None;
        cfg.mlp.safeExpMaxLog = 6.0f;
        cfg.mlp.useBias = (idx % 2 == 0);
        cfg.networkCount = 2;
        cfg.seed = 600 + idx;

        auto cpuRes = CpuNetwork::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpuNet = cpuRes.value();

        constexpr uint32_t kMaxN = 256;
        constexpr uint32_t kN = 179; // Non-multiple of 32 & 64
        Rng rng(9100 + idx);
        std::vector<float> inputs(kMaxN * 7);
        for (auto& x : inputs) x = rng.nextUniform(0.05f, 0.95f);

        std::vector<float> cpuOut(kN * 3);
        cpuNet.infer(inputs, cpuOut, kN, true, CpuPrecisionMode::Fp16Emulated, 1);

        auto inBuf = h.makeHostStorageBuffer(inputs);
        auto outDirectBuf = h.makeEmptyHostStorageBuffer(kMaxN * 3 * sizeof(float));
        auto outIndirectBuf = h.makeEmptyHostStorageBuffer(kMaxN * 3 * sizeof(float));
        std::vector<uint32_t> countVec = {kN, 0, 0, 0};
        auto countBuf = h.makeHostStorageBuffer(countVec);

        // 1. GpuCoopMat (VK_KHR_cooperative_matrix)
        if (caps.canUseCoopMat16x16x16) {
            VkNetworkCreateInfo vci{cfg, kMaxN, ExecutionBackend::GpuCoopMat, ExecutionBackend::GpuCoopMat, false};
            auto vkRes = VkNetwork::create(h.ctx(), vci);
            REQUIRE(vkRes.ok());
            auto& vkNet = vkRes.value();
            REQUIRE(vkNet.activeInferBackend() == ExecutionBackend::GpuCoopMat);
            REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                vkNet.recordInfer(cmd, inBuf.slice(), outDirectBuf.slice(), kN, true, 1);
                h.ctx().barrierComputeToCompute(cmd);
                vkNet.recordInferIndirect(cmd, inBuf.slice(), outIndirectBuf.slice(),
                                          countBuf.slice(), kMaxN, true, 1);
            }).ok());

            std::vector<float> gpuD(kN * 3), gpuI(kN * 3);
            REQUIRE(outDirectBuf.downloadHost(gpuD.data(), gpuD.size() * sizeof(float)).ok());
            REQUIRE(outIndirectBuf.downloadHost(gpuI.data(), gpuI.size() * sizeof(float)).ok());

            float maxDiff = 0.0f, maxIndir = 0.0f;
            for (size_t i = 0; i < cpuOut.size(); ++i) {
                maxDiff = std::max(maxDiff, std::fabs(cpuOut[i] - gpuD[i]));
                maxIndir = std::max(maxIndir, std::fabs(gpuD[i] - gpuI[i]));
            }
            INFO("GpuCoopMat w=" << widths[idx] << " maxDiffCpu=" << maxDiff << " directVsIndir=" << maxIndir);
            CHECK(maxDiff < 5e-2f);
            CHECK(maxIndir < 1e-6f);
        }

        // 2. GpuCoopVec (VK_NV_cooperative_vector + InferencingOptimal layout conversion)
        if (caps.supportsCoopVec) {
            VkNetworkCreateInfo vci{cfg, kMaxN, ExecutionBackend::GpuCoopVec, ExecutionBackend::GpuCoopMat, false};
            auto vkRes = VkNetwork::create(h.ctx(), vci);
            REQUIRE(vkRes.ok());
            auto& vkNet = vkRes.value();
            REQUIRE(vkNet.activeInferBackend() == ExecutionBackend::GpuCoopVec);
            if (idx == 0) {
                std::cout << "[CyNNL-VK] CoopVec InferencingOptimal layout active: "
                          << (vkNet.isCoopVecOptimalLayoutActive() ? "YES" : "NO (RowMajor fallback)")
                          << std::endl;
            }
            REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                vkNet.recordInfer(cmd, inBuf.slice(), outDirectBuf.slice(), kN, true, 1);
                h.ctx().barrierComputeToCompute(cmd);
                vkNet.recordInferIndirect(cmd, inBuf.slice(), outIndirectBuf.slice(),
                                          countBuf.slice(), kMaxN, true, 1);
            }).ok());

            std::vector<float> gpuD(kN * 3), gpuI(kN * 3);
            REQUIRE(outDirectBuf.downloadHost(gpuD.data(), gpuD.size() * sizeof(float)).ok());
            REQUIRE(outIndirectBuf.downloadHost(gpuI.data(), gpuI.size() * sizeof(float)).ok());

            float maxDiff = 0.0f, maxIndir = 0.0f;
            for (size_t i = 0; i < cpuOut.size(); ++i) {
                maxDiff = std::max(maxDiff, std::fabs(cpuOut[i] - gpuD[i]));
                maxIndir = std::max(maxIndir, std::fabs(gpuD[i] - gpuI[i]));
            }
            INFO("GpuCoopVec w=" << widths[idx] << " maxDiffCpu=" << maxDiff << " directVsIndir=" << maxIndir);
            CHECK(maxDiff < 5e-2f);
            CHECK(maxIndir < 1e-6f);
        }
    }
}

TEST_CASE("GPU vs CPU Training Parity: GpuCoopMat Tensor Core Forward + Backward (2D Grid2D & 3D HDR NRC)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const auto& caps = h.ctx().capabilities();

    if (!caps.canUseCoopMat16x16x16 || !caps.coopMatSupportsFp32Accum) {
        return;
    }

    // 1. 2D MultiResGrid2D + MLP 2x32 + L2 + Adam + EMA (CoopMat Training)
    {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeGrid2D(4, 2, 4, 1.8f);
        cfg.mlp.hiddenWidth = 32;
        cfg.mlp.hiddenLayers = 2;
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = Activation::ReLU;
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
        VkNetworkCreateInfo vci{cfg, N, ExecutionBackend::GpuCoopMat, ExecutionBackend::GpuCoopMat, true};
        auto vkRes = VkNetwork::create(h.ctx(), vci);
        REQUIRE(vkRes.ok());
        auto& vkNet = vkRes.value();
        REQUIRE(vkNet.activeTrainBackend() == ExecutionBackend::GpuCoopMat);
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

        float cpuLoss = 0.0f, gpuLoss = 0.0f;
        for (int s = 0; s < 10; ++s) {
            cpuLoss = cpuNet.trainStep(inputs, targets, N);
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N);
            }).ok());
            auto gl = vkNet.readLastLoss(h.queue(), h.commandPool());
            REQUIRE(gl.ok());
            gpuLoss = gl.value();
        }
        INFO("CoopMat 2D 10-step parity: cpuLoss=" << cpuLoss << " gpuLoss=" << gpuLoss);
        CHECK(std::fabs(cpuLoss - gpuLoss) < 1.5e-2f);

        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            for (int s = 0; s < 100; ++s) {
                vkNet.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N);
            }
        }).ok());
        auto finalLoss = vkNet.readLastLoss(h.queue(), h.commandPool());
        REQUIRE(finalLoss.ok());
        INFO("CoopMat 2D 110-step finalLoss=" << finalLoss.value());
        CHECK(finalLoss.value() < 0.01f);
    }

    // 2. 3D HDR NRC: Composite(HashGrid3D + SH + OneBlob) + MLP 4x64 + SafeExp + RelativeL2 + CoopMat Train
    {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeHashGrid3D(8, 2, 4, 1.5f, 11)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, 8)}
        }, true);
        cfg.mlp.hiddenWidth = 64;
        cfg.mlp.hiddenLayers = 4;
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = Activation::ReLU;
        cfg.mlp.outputActivation = Activation::SafeExp;
        cfg.mlp.safeExpMaxLog = 8.0f;
        cfg.loss = LossType::RelativeL2;
        cfg.lossEpsilon = 1e-2f;
        cfg.optimizer.type = OptimizerType::Adam;
        cfg.optimizer.learningRate = 1e-2f;
        cfg.optimizer.encodingLearningRate = 2e-2f;
        cfg.optimizer.epsilon = 1e-12f;
        cfg.optimizer.lossScale = 128.0f;
        cfg.ema.enabled = true;
        cfg.ema.decay = 0.96f;
        cfg.seed = 2026;

        auto cpuRes = CpuNetwork::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpuNet = cpuRes.value();

        constexpr uint32_t kMaxN = 512;
        constexpr uint32_t N = 384;
        VkNetworkCreateInfo vci{cfg, kMaxN, ExecutionBackend::Auto, ExecutionBackend::GpuCoopMat, true};
        auto vkRes = VkNetwork::create(h.ctx(), vci);
        REQUIRE(vkRes.ok());
        auto& vkNet = vkRes.value();
        REQUIRE(vkNet.activeTrainBackend() == ExecutionBackend::GpuCoopMat);
        REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

        std::vector<float> inputs(kMaxN * 7, 0.5f);
        std::vector<float> targets(kMaxN * 3, 1.0f);
        Rng rng(2026);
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

        const float cpuLoss0 = cpuNet.trainStep(inputs, targets, N);
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            vkNet.recordTrainStepIndirect(cmd, inBuf.slice(), tgtBuf.slice(), countBuf.slice(), kMaxN);
        }).ok());
        auto gl0 = vkNet.readLastLoss(h.queue(), h.commandPool());
        REQUIRE(gl0.ok());
        INFO("CoopMat 3D HDR 4x64 step0: cpu=" << cpuLoss0 << " gpu=" << gl0.value());
        CHECK(std::fabs(cpuLoss0 - gl0.value()) < 5e-2f);

        // Converge on GPU using CoopMat indirect training (10 steps per submit)
        for (int batch = 0; batch < 12; ++batch) {
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                for (int s = 0; s < 10; ++s) {
                    vkNet.recordTrainStepIndirect(cmd, inBuf.slice(), tgtBuf.slice(), countBuf.slice(), kMaxN);
                }
            }).ok());
        }
        auto finalLoss = vkNet.readLastLoss(h.queue(), h.commandPool());
        REQUIRE(finalLoss.ok());
        INFO("CoopMat 3D HDR 4x64 121-step finalLoss=" << finalLoss.value());
        CHECK(finalLoss.value() < gl0.value() * 0.05f);
        CHECK(finalLoss.value() < 0.08f);
    }
}
