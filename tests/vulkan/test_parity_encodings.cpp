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

namespace {

void verifyEncodingParity(const EncodingConfig& encCfg, uint32_t sampleCount,
                          float inLo, float inHi, float tol = 1e-5f) {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    NetworkConfig cfg;
    cfg.encoding = encCfg;
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 1;
    cfg.mlp.outputDim = 3;
    cfg.seed = 4242;

    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpuNet = cpuRes.value();

    // Give trainable grids non-trivial random values
    if (cpuNet.encParamsPerNetwork() > 0) {
        Rng prng(777);
        for (auto& v : cpuNet.encMasterParams()) v = prng.nextUniform(-1.0f, 1.0f);
        cpuNet.encEmaParams() = cpuNet.encMasterParams();
    }

    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxBatchSize = sampleCount;
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE(vkRes.ok());
    auto& vkNet = vkRes.value();
    REQUIRE(vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuNet).ok());

    Rng rng(12345);
    const uint32_t inD = cpuNet.inputDim();
    const uint32_t encD = cpuNet.encodedDim();
    std::vector<float> inputs(static_cast<size_t>(sampleCount) * inD);
    for (auto& x : inputs) x = rng.nextUniform(inLo, inHi);

    // CPU reference encode
    std::vector<float> cpuEncoded(static_cast<size_t>(sampleCount) * encD, 0.0f);
    cpuNet.encoding().forward(inputs, cpuNet.encEmaParams(), cpuEncoded, sampleCount);

    // GPU encode
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto outBuf = h.makeEmptyHostStorageBuffer(cpuEncoded.size() * sizeof(float));

    auto st = submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        vkNet.recordEncode(cmd, inBuf.slice(), outBuf.slice(), sampleCount, true, 0);
    });
    REQUIRE(st.ok());

    std::vector<float> gpuEncoded(cpuEncoded.size(), 0.0f);
    REQUIRE(outBuf.downloadHost(gpuEncoded.data(), gpuEncoded.size() * sizeof(float)).ok());

    float maxAbsDiff = 0.0f;
    for (size_t i = 0; i < cpuEncoded.size(); ++i) {
        maxAbsDiff = std::max(maxAbsDiff, std::fabs(cpuEncoded[i] - gpuEncoded[i]));
    }
    INFO("EncodingType=" << static_cast<int>(encCfg.type) << " maxAbsDiff=" << maxAbsDiff);
    CHECK(maxAbsDiff < tol);
}

} // namespace

TEST_CASE("GPU vs CPU parity: all 8 graphical encodings") {
    verifyEncodingParity(EncodingConfig::makeIdentity(4), 64, -2.0f, 2.0f, 1e-6f);
    verifyEncodingParity(EncodingConfig::makeFrequency(3, 5, true), 64, -1.0f, 1.0f, 1e-4f);
    verifyEncodingParity(EncodingConfig::makeTriangleWave(3, 5, true), 64, 0.05f, 0.95f, 1e-5f);
    verifyEncodingParity(EncodingConfig::makeOneBlob(2, 16), 64, 0.0f, 1.0f, 1e-5f);
    verifyEncodingParity(EncodingConfig::makeSphericalHarmonics(2, true), 64, -1.0f, 1.0f, 1e-5f);
    verifyEncodingParity(EncodingConfig::makeSphericalHarmonics(3, true), 64, -1.0f, 1.0f, 1e-5f);
    verifyEncodingParity(EncodingConfig::makeSphericalHarmonics(4, true), 64, -1.0f, 1.0f, 1e-5f);
    verifyEncodingParity(EncodingConfig::makeGrid2D(4, 4, 4, 1.8f), 128, 0.01f, 0.99f, 1e-5f);
    verifyEncodingParity(EncodingConfig::makeHashGrid3D(8, 2, 4, 1.6f, 10), 128, 0.01f, 0.99f, 1e-5f);

    // NRC Composite encoding (aligned to 16)
    auto nrcEnc = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(6, 2, 4, 1.6f, 10)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    verifyEncodingParity(nrcEnc, 128, 0.05f, 0.95f, 1e-5f);
}
