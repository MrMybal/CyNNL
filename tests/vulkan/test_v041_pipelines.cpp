// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.4.1 (Cyngine, "Neural libraries: addenda for CyNNL 0.4", part A):
//   1. VkNetwork::create builds only the pipelines of the network's own path (inference backend,
//      fused or not, training when enabled); a kernel another call needs is built at its first use
//      and gives the bits of the same kernel built at creation.
//   2. The headless host keeps its pipelines in a file from one run to the next
//      (HeadlessHostOptions::pipelineCacheFile) and takes CyNNL's programs from a folder or a
//      source the host gives (spirvDirectory, shaderSource).

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/shader_source.hpp"
#include "vk_test_harness.hpp"

#include <cstring>
#include <filesystem>
#include <memory>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

NetworkConfig makeConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeFrequency(3, 4, true); // no encoding parameter
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    cfg.networkCount = 1;
    cfg.seed = 41;
    return cfg;
}

VkNetworkCreateInfo makeInfo(const NetworkConfig& cfg, bool training, bool fused) {
    VkNetworkCreateInfo ci{};
    ci.config = cfg;
    ci.maxInferBatchSize = 256;
    ci.maxTrainBatchSize = 256;
    ci.inferBackend = ExecutionBackend::GpuFp16;
    ci.trainBackend = ExecutionBackend::GpuFp16;
    ci.enableTraining = training;
    ci.enableFusedInference = fused;
    return ci;
}

bool sameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::filesystem::path tempFile(const char* name) {
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    return ec ? std::filesystem::path(name) : dir / name;
}

} // namespace

TEST_CASE("v0.4.1: VkNetwork::create builds only the pipelines of its own path, the others at first use") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const NetworkConfig cfg = makeConfig();
    auto cpu = CpuNetwork::create(cfg);
    REQUIRE(cpu.ok());

    // Inference only, fused: the fused FP16 kernel and the weight conversions of an upload (INT8,
    // and the cooperative copies on a device that has them). 0.4.0 built every kernel it knew.
    auto inferRes = VkNetwork::create(h.ctx(), makeInfo(cfg, false, true));
    REQUIRE(inferRes.ok());
    VkNetwork& infer = inferRes.value();
    const uint32_t inferOwn = infer.builtPipelineCount();
    CAPTURE(inferOwn);
    CHECK(inferOwn >= 2u);
    CHECK(inferOwn <= 3u);

    // The same network with training: its seven training kernels too (encoder, forward, backward,
    // dW, optimizer, non-finite scan, step), nothing else (no grid: no encoder backward).
    auto trainRes = VkNetwork::create(h.ctx(), makeInfo(cfg, true, true));
    REQUIRE(trainRes.ok());
    CHECK(trainRes.value().builtPipelineCount() == inferOwn + 7u);

    // Unfused: the encoder and the unfused kernel instead of the fused one.
    auto unfusedRes = VkNetwork::create(h.ctx(), makeInfo(cfg, false, false));
    REQUIRE(unfusedRes.ok());
    VkNetwork& unfused = unfusedRes.value();
    CHECK(unfused.builtPipelineCount() == inferOwn + 1u);

    REQUIRE(infer.uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());
    REQUIRE(unfused.uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());
    CHECK(infer.builtPipelineCount() == inferOwn); // an upload uses only the network's own kernels

    constexpr uint32_t N = 200;
    std::vector<float> in(static_cast<size_t>(N) * infer.inputDim());
    Rng rng(9);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    auto inBuf = h.makeHostStorageBuffer(in);
    const VkDeviceSize encBytes = static_cast<VkDeviceSize>(N) * infer.encodedDim() * sizeof(float);
    const VkDeviceSize outBytes = static_cast<VkDeviceSize>(N) * infer.outputDim() * sizeof(float);
    auto fusedOut = h.makeEmptyHostStorageBuffer(outBytes);
    auto encLazy = h.makeEmptyHostStorageBuffer(encBytes);
    auto outLazy = h.makeEmptyHostStorageBuffer(outBytes);
    auto encOwn = h.makeEmptyHostStorageBuffer(encBytes);
    auto outOwn = h.makeEmptyHostStorageBuffer(outBytes);

    // recordInfer stays on the network's own path.
    REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(infer.recordInfer(cmd, inBuf.slice(), fusedOut.slice(), N, false, 0).ok());
    }).ok());
    CHECK(infer.builtPipelineCount() == inferOwn);

    // recordEncode + recordInferMlpOnly on the fused network: two kernels built at first use, once.
    for (int round = 0; round < 2; ++round) {
        REQUIRE(h.host()->submitAndWait([&](VkCommandBuffer cmd) {
            REQUIRE(infer.recordEncode(cmd, inBuf.slice(), encLazy.slice(), N, false, 0).ok());
            h.ctx().barrierComputeToCompute(cmd);
            REQUIRE(infer.recordInferMlpOnly(cmd, encLazy.slice(), outLazy.slice(), N, false, 0).ok());
            REQUIRE(unfused.recordEncode(cmd, inBuf.slice(), encOwn.slice(), N, false, 0).ok());
            h.ctx().barrierComputeToCompute(cmd);
            REQUIRE(unfused.recordInferMlpOnly(cmd, encOwn.slice(), outOwn.slice(), N, false, 0).ok());
        }).ok());
        CHECK(infer.builtPipelineCount() == inferOwn + 2u);
        CHECK(unfused.builtPipelineCount() == inferOwn + 1u);
    }

    // Built at first use or at creation, the same kernel gives the same bits.
    const size_t nEnc = static_cast<size_t>(N) * infer.encodedDim();
    const size_t nOut = static_cast<size_t>(N) * infer.outputDim();
    std::vector<float> a(nEnc), b(nEnc), c(nOut), d(nOut), f(nOut);
    REQUIRE(encLazy.downloadHost(a.data(), nEnc * sizeof(float)).ok());
    REQUIRE(encOwn.downloadHost(b.data(), nEnc * sizeof(float)).ok());
    REQUIRE(outLazy.downloadHost(c.data(), nOut * sizeof(float)).ok());
    REQUIRE(outOwn.downloadHost(d.data(), nOut * sizeof(float)).ok());
    REQUIRE(fusedOut.downloadHost(f.data(), nOut * sizeof(float)).ok());
    CHECK(sameBits(a, b));
    CHECK(sameBits(c, d));
    float maxAbs = 0.0f, maxDiff = 0.0f;
    for (size_t i = 0; i < nOut; ++i) {
        maxAbs = std::max(maxAbs, std::abs(c[i]));
        maxDiff = std::max(maxDiff, std::abs(c[i] - f[i]));
    }
    CHECK(maxAbs > 1e-3f);    // not a comparison of zeros
    CHECK(maxDiff <= 1e-3f);  // fused and unfused kernels agree (FP16 storage of the encodings)
}

TEST_CASE("v0.4.1: HeadlessHost keeps its pipelines in a file and takes its programs from a folder") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const std::filesystem::path dir = librarySpirvDirectory();
    const std::filesystem::path cacheFile = tempFile("cynnl-tests-v041-host-pipelines.cache");
    std::error_code ec;
    std::filesystem::remove(cacheFile, ec);

    HeadlessHostOptions opt;
    opt.readEnvironment = false;
    opt.deviceNameFilter = h.ctx().capabilities().deviceName; // the device of the other suites
    opt.pipelineCacheFile = cacheFile;
    const bool haveFolder = !dir.empty() && std::filesystem::exists(dir);
    if (haveFolder) opt.spirvDirectory = dir;

    const NetworkConfig cfg = makeConfig();
    {
        auto hostRes = HeadlessHost::create(opt);
        REQUIRE_MESSAGE(hostRes.ok(), hostRes.status().message);
        HeadlessHost& host = *hostRes.value();
        CHECK(host.pipelineCache() != VK_NULL_HANDLE);
        CHECK(host.externalContext().pipelineCache == host.pipelineCache());
        CHECK(host.ctx().pipelineCache() == host.pipelineCache());
        if (haveFolder) {
            REQUIRE(host.shaderSource() != nullptr);
            CHECK(host.externalContext().shaderSource == host.shaderSource());
            auto words = host.ctx().programSpirv("mlp_infer_fused_fp16");
            REQUIRE(words.ok());
            CHECK(words.value().data() == host.shaderSource()->spirv("mlp_infer_fused_fp16").data());
        } else {
            MESSAGE("SPIR-V folder not available: spirvDirectory not checked");
        }
        auto net = VkNetwork::create(host.ctx(), makeInfo(cfg, false, true));
        REQUIRE(net.ok());
    } // the host writes its cache here
    REQUIRE(std::filesystem::exists(cacheFile));
    CHECK(std::filesystem::file_size(cacheFile) > 0u);

    {   // A second run reads it back (the driver may still refuse data it did not write).
        auto hostRes = HeadlessHost::create(opt);
        REQUIRE_MESSAGE(hostRes.ok(), hostRes.status().message);
        CHECK(hostRes.value()->pipelineCache() != VK_NULL_HANDLE);
        auto net = VkNetwork::create(hostRes.value()->ctx(), makeInfo(cfg, false, true));
        REQUIRE(net.ok());
    }

    // A folder that is not there is an error, not a silent fallback to the embedded programs.
    HeadlessHostOptions bad = opt;
    bad.pipelineCacheFile.clear();
    bad.spirvDirectory = dir.empty() ? std::filesystem::path("cynnl-no-such-folder") : dir / "no-such-folder";
    CHECK_FALSE(HeadlessHost::create(bad).ok());

    std::filesystem::remove(cacheFile, ec);
}
