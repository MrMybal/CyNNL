// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace cynnl;

namespace {

NetworkConfig multiConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 10)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}}, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.networkCount = 4;
    cfg.seed = 5;
    return cfg;
}

CpuNetwork makeTrainedNetwork() {
    auto netRes = CpuNetwork::create(multiConfig());
    REQUIRE(netRes.ok());
    auto net = std::move(netRes.value());
    std::vector<float> in(64 * 7), tgt(64 * 3);
    Rng rng(8);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& t : tgt) t = rng.nextUniform(0.2f, 1.0f);
    for (uint32_t n = 0; n < 4; ++n) {
        (void)net.trainStep(in, tgt, 64, n);
    }
    return net;
}

} // namespace

TEST_CASE("Workspace inference == legacy inference (all modes, chunked, multi-network grouping)") {
    const CpuNetwork net = makeTrainedNetwork();
    constexpr uint32_t N = 3001;
    std::vector<float> in(N * 7);
    std::vector<uint32_t> ids(N);
    Rng rng(11);
    for (auto& x : in) x = rng.nextUniform(-0.1f, 1.1f);
    for (auto& id : ids) id = rng.nextU32() % 4u;

    auto wsRes = CpuInferWorkspace::create(net, 700);
    REQUIRE(wsRes.ok());
    auto& ws = wsRes.value();

    for (auto mode : {CpuPrecisionMode::Fp32, CpuPrecisionMode::Fp16Emulated, CpuPrecisionMode::Int8Dp4aEmulated}) {
        for (bool ema : {false, true}) {
            std::vector<float> legacy(N * 3), viaWs(N * 3, -1.0f);
            net.infer(in, legacy, N, ema, mode, 3);
            REQUIRE(net.infer(in, viaWs, N, ws, ema, 3, mode).ok());
            CHECK(legacy == viaWs);

            // Multi-network: each sample must equal a single-network inference of that sample.
            std::vector<float> multi(N * 3, -1.0f), multiWs(N * 3, -2.0f);
            net.inferMultiNetwork(in, ids, multi, N, ema, mode);
            REQUIRE(net.inferMultiNetwork(in, ids, multiWs, N, ws, ema, mode).ok());
            CHECK(multi == multiWs);
            std::vector<float> perNet(N * 3);
            for (uint32_t g = 0; g < 4; ++g) {
                net.infer(in, perNet, N, ema, mode, g);
                for (uint32_t s = 0; s < N; ++s) {
                    if (ids[s] != g) continue;
                    for (uint32_t c = 0; c < 3; ++c) {
                        REQUIRE(multi[s * 3 + c] == perNet[s * 3 + c]);
                    }
                }
            }
        }
    }

    // Validation
    std::vector<float> out(N * 3);
    CHECK(net.infer(in, out, N, ws, true, 4).code == StatusCode::OutOfRange);
    CHECK_FALSE(net.infer(std::span<const float>(in).subspan(0, 10), out, N, ws).ok());
    ids[17] = 9;
    CHECK(net.inferMultiNetwork(in, ids, out, N, ws).code == StatusCode::OutOfRange);
    auto otherCfg = multiConfig();
    otherCfg.mlp.outputDim = 2;
    auto otherWs = CpuInferWorkspace::create(otherCfg, 64);
    REQUIRE(otherWs.ok());
    CHECK_FALSE(net.infer(in, out, N, otherWs.value()).ok());
    auto cfgWs = CpuInferWorkspace::create(multiConfig(), 64);
    REQUIRE(cfgWs.ok());
    CHECK(net.infer(in, out, N, cfgWs.value()).ok());
    CHECK_FALSE(CpuInferWorkspace::create(net, 0).ok());
}

TEST_CASE("Stress: 8 threads infer concurrently on one const CpuNetwork") {
    const CpuNetwork net = makeTrainedNetwork();
    constexpr uint32_t N = 2500;
    std::vector<float> in(N * 7);
    std::vector<uint32_t> ids(N);
    Rng rng(21);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& id : ids) id = rng.nextU32() % 4u;

    std::vector<float> refSingle(N * 3), refMulti(N * 3), refFp16(N * 3);
    net.infer(in, refSingle, N, true, CpuPrecisionMode::Fp32, 1);
    net.inferMultiNetwork(in, ids, refMulti, N, true, CpuPrecisionMode::Fp32);
    net.infer(in, refFp16, N, false, CpuPrecisionMode::Fp16Emulated, 2);

    std::vector<int> mismatches(8, 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            auto wsRes = CpuInferWorkspace::create(net, 512u + static_cast<uint32_t>(t) * 100u);
            if (!wsRes.ok()) {
                mismatches[t] += 1000;
                return;
            }
            auto& ws = wsRes.value();
            std::vector<float> a(N * 3), b(N * 3), c(N * 3), d(N * 3);
            for (int rep = 0; rep < 6; ++rep) {
                net.infer(in, a, N, true, CpuPrecisionMode::Fp32, 1);
                if (!net.infer(in, b, N, ws, true, 1).ok()) ++mismatches[t];
                if (!net.inferMultiNetwork(in, ids, c, N, ws, true).ok()) ++mismatches[t];
                net.infer(in, d, N, false, CpuPrecisionMode::Fp16Emulated, 2);
                if (a != refSingle || b != refSingle || c != refMulti || d != refFp16) ++mismatches[t];
            }
        });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < 8; ++t) {
        CHECK(mismatches[t] == 0);
    }
}

TEST_CASE("inferChunked streams inputs/outputs and matches one-shot inference") {
    const CpuNetwork net = makeTrainedNetwork();
    constexpr uint32_t N = 2777;
    std::vector<float> in(N * 7);
    Rng rng(31);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);

    for (auto mode : {CpuPrecisionMode::Fp32, CpuPrecisionMode::Int8Dp4aEmulated}) {
        std::vector<float> ref(N * 3);
        net.infer(in, ref, N, true, mode, 2);

        auto wsRes = CpuInferWorkspace::create(net, 400);
        REQUIRE(wsRes.ok());
        std::vector<float> streamed(N * 3, -1.0f);
        uint64_t expectedFirst = 0;
        bool ordered = true;
        uint32_t maxCount = 0;
        const Status st = net.inferChunked(
            [&](uint64_t first, uint32_t count, std::span<float> dst) {
                ordered = ordered && (first == expectedFirst) && dst.size() == count * 7u;
                maxCount = std::max(maxCount, count);
                std::copy(in.begin() + static_cast<ptrdiff_t>(first * 7),
                          in.begin() + static_cast<ptrdiff_t>((first + count) * 7), dst.begin());
            },
            [&](uint64_t first, uint32_t count, std::span<const float> src) {
                ordered = ordered && (first == expectedFirst) && src.size() == count * 3u;
                std::copy(src.begin(), src.end(), streamed.begin() + static_cast<ptrdiff_t>(first * 3));
                expectedFirst += count;
            },
            N, wsRes.value(), true, 2, mode);
        REQUIRE(st.ok());
        CHECK(ordered);
        CHECK(maxCount == 400u);
        CHECK(expectedFirst == N);
        CHECK(streamed == ref);
    }

    auto wsRes = CpuInferWorkspace::create(net, 64);
    REQUIRE(wsRes.ok());
    const Status thrown = net.inferChunked(
        [](uint64_t first, uint32_t, std::span<float>) {
            if (first > 0) throw std::runtime_error("source exhausted");
        },
        [](uint64_t, uint32_t, std::span<const float>) {}, 1000, wsRes.value());
    CHECK_FALSE(thrown.ok());
    CHECK(thrown.message.find("source exhausted") != std::string::npos);
    CHECK_FALSE(net.inferChunked(nullptr, nullptr, 10, wsRes.value()).ok());
    CHECK(net.inferChunked([](uint64_t, uint32_t, std::span<float>) {},
                           [](uint64_t, uint32_t, std::span<const float>) {}, 0, wsRes.value()).ok());
}
