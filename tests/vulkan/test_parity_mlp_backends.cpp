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

TEST_CASE("GPU vs CPU parity: MLP Inference (GpuFp16 & GpuDp4a, Direct + Indirect, Multi-Network)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const uint32_t widths[] = {16u, 32u, 64u, 128u};
    const Activation acts[] = {Activation::ReLU, Activation::SiLU, Activation::HardSwish, Activation::LeakyReLU};

    for (size_t idx = 0; idx < 4; ++idx) {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, 8)}
        }, true);
        cfg.mlp.hiddenWidth = widths[idx];
        cfg.mlp.hiddenLayers = static_cast<uint32_t>(1 + (idx % 3));
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = acts[idx];
        cfg.mlp.outputActivation = (idx == 3) ? Activation::SafeExp : Activation::None;
        cfg.mlp.safeExpMaxLog = 6.0f;
        cfg.mlp.useBias = (idx % 2 == 0);
        cfg.networkCount = 2;
        cfg.seed = 300 + idx;

        auto cpuRes = CpuNetwork::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpuNet = cpuRes.value();

        constexpr uint32_t kMaxSamples = 256;
        constexpr uint32_t kActiveSamples = 173; // Non-multiple of 64 to verify bounds & indirect count
        Rng rng(8000 + idx);
        std::vector<float> inputs(kMaxSamples * 7);
        for (auto& x : inputs) x = rng.nextUniform(0.05f, 0.95f);

        auto inBuf = h.makeHostStorageBuffer(inputs);
        auto outDirectBuf = h.makeEmptyHostStorageBuffer(kMaxSamples * 3 * sizeof(float));
        auto outIndirectBuf = h.makeEmptyHostStorageBuffer(kMaxSamples * 3 * sizeof(float));
        std::vector<uint32_t> countVec = {kActiveSamples, 0, 0, 0};
        auto countBuf = h.makeHostStorageBuffer(countVec);

        // 1. GpuFp16 (Direct & Indirect on networkId = 1)
        {
            VkNetworkCreateInfo vci{cfg, kMaxSamples, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16};
            auto vkRes = VkNetwork::create(h.ctx(), vci);
            REQUIRE(vkRes.ok());
            auto& vkNet = vkRes.value();
            REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

            std::vector<float> cpuOut(kActiveSamples * 3);
            cpuNet.infer(inputs, cpuOut, kActiveSamples, true, CpuPrecisionMode::Fp16Emulated, 1);

            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                vkNet.recordInfer(cmd, inBuf.slice(), outDirectBuf.slice(), kActiveSamples, true, 1);
                h.ctx().barrierComputeToCompute(cmd);
                vkNet.recordInferIndirect(cmd, inBuf.slice(), outIndirectBuf.slice(),
                                          countBuf.slice(), kMaxSamples, true, 1);
            }).ok());

            std::vector<float> gpuDirect(kActiveSamples * 3), gpuIndirect(kActiveSamples * 3);
            REQUIRE(outDirectBuf.downloadHost(gpuDirect.data(), gpuDirect.size() * sizeof(float)).ok());
            REQUIRE(outIndirectBuf.downloadHost(gpuIndirect.data(), gpuIndirect.size() * sizeof(float)).ok());

            float maxDiffDirect = 0.0f;
            float maxDiffIndir = 0.0f;
            for (size_t i = 0; i < cpuOut.size(); ++i) {
                maxDiffDirect = std::max(maxDiffDirect, std::fabs(cpuOut[i] - gpuDirect[i]));
                maxDiffIndir = std::max(maxDiffIndir, std::fabs(gpuDirect[i] - gpuIndirect[i]));
            }
            INFO("GpuFp16 w=" << widths[idx] << " maxDiffCpu=" << maxDiffDirect << " directVsIndir=" << maxDiffIndir);
            CHECK(maxDiffDirect < 2e-2f);
            CHECK(maxDiffIndir < 1e-6f);
        }

        // 2. GpuDp4a (if supported by hardware)
        if (h.ctx().capabilities().supportsDp4a) {
            VkNetworkCreateInfo vci{cfg, kMaxSamples, ExecutionBackend::GpuDp4a, ExecutionBackend::GpuFp16};
            auto vkRes = VkNetwork::create(h.ctx(), vci);
            REQUIRE(vkRes.ok());
            auto& vkNet = vkRes.value();
            REQUIRE(vkNet.activeInferBackend() == ExecutionBackend::GpuDp4a);
            REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

            std::vector<float> cpuOut(kActiveSamples * 3);
            cpuNet.infer(inputs, cpuOut, kActiveSamples, true, CpuPrecisionMode::Int8Dp4aEmulated, 1);

            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                vkNet.recordInfer(cmd, inBuf.slice(), outDirectBuf.slice(), kActiveSamples, true, 1);
            }).ok());

            std::vector<float> gpuDp4a(kActiveSamples * 3);
            REQUIRE(outDirectBuf.downloadHost(gpuDp4a.data(), gpuDp4a.size() * sizeof(float)).ok());

            float maxDiff = 0.0f;
            for (size_t i = 0; i < cpuOut.size(); ++i) {
                maxDiff = std::max(maxDiff, std::fabs(cpuOut[i] - gpuDp4a[i]));
            }
            INFO("GpuDp4a w=" << widths[idx] << " maxDiffCpuDp4a=" << maxDiff);
            CHECK(maxDiff < 5e-2f);
        }
    }
}
