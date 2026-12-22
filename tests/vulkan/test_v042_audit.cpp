// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// GPU side of the audit corrections of 0.4.2.

#include <doctest/doctest.h>

#include "cynnl/core/file_io.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/shader_source.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

// The floating-point inference paths of the test device.
std::vector<ExecutionBackend> inferBackends(const VkTestHarness& h) {
    std::vector<ExecutionBackend> out = {ExecutionBackend::GpuFp16};
    if (h.ctx().capabilities().canUseCoopMat16x16x16) out.push_back(ExecutionBackend::GpuCoopMat);
    if (h.ctx().capabilities().supportsCoopVec) out.push_back(ExecutionBackend::GpuCoopVec);
    return out;
}

// Outputs of `cpu` for `inputs` on one GPU path (master weights of network networkId).
std::vector<float> gpuInfer(VkTestHarness& h, const CpuNetwork& cpu, const std::vector<float>& inputs,
                            ExecutionBackend backend, bool fused, uint32_t networkId = 0) {
    const uint32_t n = static_cast<uint32_t>(inputs.size() / cpu.inputDim());
    VkNetworkCreateInfo info{cpu.config(), n, backend, ExecutionBackend::Auto, false};
    info.enableFusedInference = fused;
    auto res = VkNetwork::create(h.ctx(), info);
    REQUIRE(res.ok());
    auto& net = res.value();
    REQUIRE(net.activeInferBackend() == backend);
    REQUIRE(net.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    auto inBuf = h.makeHostStorageBuffer(inputs);
    std::vector<float> out(static_cast<size_t>(n) * cpu.outputDim());
    auto outBuf = h.makeEmptyHostStorageBuffer(out.size() * sizeof(float));
    Status recorded;
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        recorded = net.recordInfer(cmd, inBuf.slice(), outBuf.slice(), n, false, networkId);
    }).ok());
    REQUIRE(recorded.ok());
    REQUIRE(outBuf.downloadHost(out.data(), out.size() * sizeof(float)).ok());
    return out;
}

} // namespace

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

TEST_CASE("B7: huge finite inputs give the CPU's finite encodings on every GPU path") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    const float huge[] = {1e7f, 3e13f, 1e20f, 3e38f, -3e38f};
    std::vector<float> inputs;
    for (const float x : huge) inputs.insert(inputs.end(), {x, -0.5f * x, 0.25f * x});
    constexpr uint32_t N = 5;

    // The encodings themselves
    for (const auto& enc : {EncodingConfig::makeTriangleWave(3, 32, false), EncodingConfig::makeFrequency(3, 8, false),
                            EncodingConfig::makeOneBlob(3, 16), EncodingConfig::makeSphericalHarmonics(4, false),
                            EncodingConfig::makeSphericalHarmonics(4, true)}) {
        CAPTURE(static_cast<int>(enc.type));
        NetworkConfig cfg;
        cfg.encoding = enc;
        cfg.mlp.hiddenWidth = 16;
        cfg.mlp.hiddenLayers = 1;
        cfg.mlp.outputDim = 1;
        auto cpuRes = CpuNetwork::create(cfg);
        REQUIRE(cpuRes.ok());
        const auto& cpu = cpuRes.value();
        std::vector<float> expected(static_cast<size_t>(N) * cpu.encodedDim());
        cpu.encoding().forward(inputs, {}, expected, N);

        VkNetworkCreateInfo info{cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::Auto, false};
        auto vkRes = VkNetwork::create(h.ctx(), info);
        REQUIRE(vkRes.ok());
        auto inBuf = h.makeHostStorageBuffer(inputs);
        auto outBuf = h.makeEmptyHostStorageBuffer(expected.size() * sizeof(float));
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            vkRes.value().recordEncode(cmd, inBuf.slice(), outBuf.slice(), N, false, 0);
        }).ok());
        std::vector<float> encoded(expected.size());
        REQUIRE(outBuf.downloadHost(encoded.data(), encoded.size() * sizeof(float)).ok());
        size_t wrong = 0;
        for (size_t i = 0; i < encoded.size(); ++i) {
            const float tolerance = 1e-4f * std::max(1.0f, std::fabs(expected[i]));
            wrong += std::isfinite(encoded[i]) && std::fabs(encoded[i] - expected[i]) <= tolerance ? 0u : 1u;
        }
        CHECK(wrong == 0u);
    }

    // Whole networks: the fused kernels have an encoder of their own
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeTriangleWave(3, 8, false);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    std::vector<float> expected(N * 3);
    cpuRes.value().infer(inputs, expected, N, false);
    for (const ExecutionBackend backend : inferBackends(h)) {
        for (const bool fused : {true, false}) {
            CAPTURE(std::string(executionBackendName(backend)));
            CAPTURE(fused);
            const auto out = gpuInfer(h, cpuRes.value(), inputs, backend, fused);
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(out[i] == doctest::Approx(expected[i]).epsilon(5e-2));
            }
        }
    }
}

TEST_CASE("B8: outputs beyond 65 504 need a path without cooperative hardware (documented limit)") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeIdentity(2);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 1;
    cfg.mlp.outputDim = 2;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::None;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpu = cpuRes.value();
    // y0 = 100 x, y1 = 10 x: every weight and every hidden value fits in half precision
    auto& w = cpu.mlpMasterParams();
    std::fill(w.begin(), w.end(), 0.0f);
    const auto& layers = cpu.mlp().layers();
    w[layers.front().weightOffset] = 1.0f;
    w[layers.back().weightOffset] = 100.0f;
    w[layers.back().weightOffset + layers.back().inDim] = 10.0f;
    cpu.syncDerivedWeights();

    auto backends = inferBackends(h);
    if (h.ctx().capabilities().supportsDp4a) backends.push_back(ExecutionBackend::GpuDp4a);
    for (const ExecutionBackend backend : backends) {
        for (const bool fused : {true, false}) {
            CAPTURE(std::string(executionBackendName(backend)));
            CAPTURE(fused);
            const auto out = gpuInfer(h, cpu, {1000.0f, 0.0f}, backend, fused);
            CHECK(out[1] == doctest::Approx(1e4f).epsilon(1e-2));
            const bool cooperative = backend == ExecutionBackend::GpuCoopMat || backend == ExecutionBackend::GpuCoopVec;
            if (cooperative) {
                CHECK(std::isinf(out[0]));
            } else {
                CHECK(out[0] == doctest::Approx(1e5f).epsilon(1e-2));
            }
        }
    }
}

TEST_CASE("B9: grids with one feature do not shift the FP16 reads of the grids after them") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    NetworkConfig cfg;
    // 17 x 17 = 289 values: everything after starts in the middle of a 32-bit word
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeGrid2D(1, 1, 16, 1.0f)},
        {2, EncodingConfig::makeGrid2D(3, 2, 8, 1.7f)},
        {4, EncodingConfig::makeHashGrid3D(3, 4, 4, 1.6f, 8)}}, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.networkCount = 2;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpu = cpuRes.value();
    Rng rng(9);
    for (auto& p : cpu.encMasterParams()) p = rng.nextUniform(-1.0f, 1.0f);
    constexpr uint32_t N = 64;
    std::vector<float> inputs(N * 7), expected(N * 3);
    for (auto& x : inputs) x = rng.nextUniform(0.02f, 0.98f);

    for (const uint32_t networkId : {0u, 1u}) {
        cpu.infer(inputs, expected, N, false, CpuPrecisionMode::Fp32, networkId);
        for (const ExecutionBackend backend : inferBackends(h)) {
            for (const bool fused : {true, false}) {
                const auto out = gpuInfer(h, cpu, inputs, backend, fused, networkId);
                float maxDiff = 0.0f;
                for (size_t i = 0; i < out.size(); ++i) maxDiff = std::max(maxDiff, std::fabs(out[i] - expected[i]));
                CAPTURE(std::string(executionBackendName(backend)));
                CAPTURE(fused);
                CAPTURE(networkId);
                CHECK(maxDiff < 2e-2f);
            }
        }
    }
}

TEST_CASE("Periodic Grid2D: every GPU path matches the CPU across the edges, training included") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(4, {
        {0, EncodingConfig::makeGrid2D(3, 2, 8, 2.0f, true)},
        {2, EncodingConfig::makeGrid2D(2, 4, 4, 2.0f, false)}}, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 2;
    auto cpuRes = CpuNetwork::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpu = cpuRes.value();
    Rng rng(12);
    for (auto& p : cpu.encMasterParams()) p = rng.nextUniform(-1.0f, 1.0f);
    constexpr uint32_t N = 64;
    std::vector<float> inputs(N * 4), targets(N * 2), expected(N * 2);
    for (uint32_t s = 0; s < N; ++s) {
        const bool edge = s % 2u == 0u; // around the seam, or anywhere in [-3, 3]
        for (uint32_t d = 0; d < 2u; ++d) {
            inputs[s * 4u + d] = edge ? 1.0f + rng.nextUniform(-0.03f, 0.03f) : rng.nextUniform(-3.0f, 3.0f);
            inputs[s * 4u + 2u + d] = rng.nextUniform(-0.2f, 1.2f);
        }
    }
    for (auto& t : targets) t = rng.nextUniform(-0.5f, 0.5f);

    cpu.infer(inputs, expected, N, false);
    for (const ExecutionBackend backend : inferBackends(h)) {
        for (const bool fused : {true, false}) {
            const auto out = gpuInfer(h, cpu, inputs, backend, fused);
            float maxDiff = 0.0f;
            for (size_t i = 0; i < out.size(); ++i) maxDiff = std::max(maxDiff, std::fabs(out[i] - expected[i]));
            CAPTURE(std::string(executionBackendName(backend)));
            CAPTURE(fused);
            CHECK(maxDiff < 2e-2f);
        }
    }

    // One training step: the gradients of the edge vertices land on the same parameters
    auto vkRes = VkNetwork::create(h.ctx(), {cfg, N, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16});
    REQUIRE(vkRes.ok());
    auto& gpu = vkRes.value();
    REQUIRE(gpu.uploadFromCpu(h.queue(), h.commandPool(), cpu).ok());
    auto inBuf = h.makeHostStorageBuffer(inputs);
    auto tgtBuf = h.makeHostStorageBuffer(targets);
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        gpu.recordTrainStep(cmd, inBuf.slice(), tgtBuf.slice(), N);
    }).ok());
    const auto before = cpu.encMasterParams();
    (void)cpu.trainStep(inputs, targets, N);
    auto after = CpuNetwork::create(cfg);
    REQUIRE(after.ok());
    REQUIRE(gpu.downloadToCpu(h.queue(), h.commandPool(), after.value()).ok());
    // Adam moves each touched parameter by about the learning rate: the same ones must have moved
    size_t moved = 0, different = 0;
    for (size_t i = 0; i < before.size(); ++i) {
        const bool onCpu = cpu.encMasterParams()[i] != before[i];
        const bool onGpu = after.value().encMasterParams()[i] != before[i];
        moved += onCpu ? 1u : 0u;
        different += onCpu != onGpu ? 1u : 0u;
    }
    CHECK(moved > 200u);
    CHECK(different == 0u);
}

TEST_CASE("SpirvLibrary serves the programs of another library") {
    static constexpr SpirvProgramInfo kTable[] = {{"lib_a", "a.slang", "mainA", "spirv_1_5", "", ""},
                                                  {"lib_b", "b.slang", "mainB", "spirv_1_5", "", ""}};
    CHECK(findSpirvProgram(kTable, "lib_b") == &kTable[1]);
    CHECK(findSpirvProgram(kTable, "mlp_infer_fp16") == nullptr);

    const std::vector<uint32_t> words = {0x07230203u, 0x00010500u, 0u, 1u, 0u};
    SpirvLibrary lib(kTable);
    CHECK(lib.programs().size() == 2u);
    CHECK(lib.size() == 0u);
    REQUIRE(lib.add("lib_a", words).ok());
    CHECK_FALSE(lib.add("mlp_infer_fp16", words).ok()); // CyNNL's, not in this table
    CHECK(lib.size() == 1u);
    CHECK(lib.spirv("lib_a").size() == words.size());
    CHECK(lib.spirv("lib_b").empty());

    SpirvLibrary moved = std::move(lib);
    CHECK(moved.size() == 1u);
    CHECK(moved.programs().data() == kTable);

    // From files: the missing one is optional unless requireAll
    const auto dir = std::filesystem::temp_directory_path() /
                     ("cynnl_spirv_" + std::to_string(std::random_device{}()));
    REQUIRE(std::filesystem::create_directory(dir));
    const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(words.data()), words.size() * 4u);
    REQUIRE(writeFileAtomically(dir / "lib_b.spv", bytes).ok());
    auto count = moved.loadDirectory(dir);
    REQUIRE(count.ok());
    CHECK(count.value() == 1u);
    CHECK(moved.size() == 2u);
    CHECK_FALSE(moved.loadDirectory(dir, true).ok());
    REQUIRE(writeFileAtomically(dir / "lib_b.spv", bytes.first(6)).ok());
    CHECK(moved.loadDirectory(dir).status().code == StatusCode::InvalidFormat);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    CHECK(SpirvLibrary().programs().data() == spirvPrograms().data());
}
