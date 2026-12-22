// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// The bits of the CPU reference (0.4.2): the documented order of the matrix-vector sums, and
// checksums that must be the same with every compiler, C runtime and processor.

#include <doctest/doctest.h>

#include "cynnl/core/encoding.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

using namespace cynnl;

namespace {

struct ThreadCountGuard {
    uint32_t saved = threadCount();
    explicit ThreadCountGuard(uint32_t n) { setThreadCount(n); }
    ~ThreadCountGuard() { setThreadCount(saved); }
};

uint64_t checksum(std::span<const float> values, uint64_t h = 1469598103934665603ull) {
    for (const float v : values) {
        h = (h ^ std::bit_cast<uint32_t>(v)) * 1099511628211ull; // FNV-1a, one word at a time
    }
    return h;
}

// The order of the sum written in mlp.cpp (matVec), one row.
float laneSum(const float* w, const float* x, uint32_t cols, float bias) {
    float lane[8] = {};
    for (uint32_t i = 0; i < cols; ++i) {
        lane[i % 8u] += w[i] * x[i];
    }
    return bias + (((lane[0] + lane[4]) + (lane[2] + lane[6])) + ((lane[1] + lane[5]) + (lane[3] + lane[7])));
}

} // namespace

TEST_CASE("CPU matrix-vector sums follow the documented 8-lane order") {
    // Linear layers: the outputs are the sums themselves. Rows and columns that are not multiples
    // of the lane and row blocks included.
    for (const uint32_t inD : {3u, 16u, 21u, 64u, 127u}) {
        for (const uint32_t outD : {1u, 3u, 7u}) {
            CAPTURE(inD);
            CAPTURE(outD);
            MlpConfig cfg;
            cfg.hiddenWidth = 16;
            cfg.hiddenLayers = 1;
            cfg.outputDim = outD;
            cfg.hiddenActivation = Activation::None;
            cfg.outputActivation = Activation::None;
            auto res = CpuMlp::create(inD, cfg);
            REQUIRE(res.ok());
            const CpuMlp& mlp = res.value();
            std::vector<float> params(mlp.paramsPerNetwork());
            Rng rng(100 + inD);
            for (auto& p : params) p = rng.nextUniform(-1.0f, 1.0f); // biases too
            std::vector<float> in(static_cast<size_t>(inD) * 5u);
            for (auto& x : in) x = rng.nextUniform(-2.0f, 2.0f);

            std::vector<float> expected;
            for (uint32_t s = 0; s < 5u; ++s) {
                std::vector<float> cur(in.begin() + s * inD, in.begin() + (s + 1u) * inD);
                for (const auto& lay : mlp.layers()) {
                    std::vector<float> next(lay.outDim);
                    for (uint32_t o = 0; o < lay.outDim; ++o) {
                        next[o] = laneSum(params.data() + lay.weightOffset + o * lay.inDim, cur.data(), lay.inDim,
                                          params[lay.biasOffset + o]);
                    }
                    cur = next;
                }
                expected.insert(expected.end(), cur.begin(), cur.end());
            }

            std::vector<float> out(expected.size()), trained(expected.size());
            mlp.forward(in, params, out, 5);
            CHECK(out == expected);
            MlpForwardCache cache;
            mlp.forwardTrain(in, params, trained, cache, 5);
            CHECK(trained == expected);
        }
    }
}

TEST_CASE("CPU reference checksums are the same on every platform") {
    SUBCASE("activations and their derivatives") {
        uint64_t h = checksum({});
        for (const Activation act : {Activation::SiLU, Activation::Sigmoid, Activation::Softplus, Activation::SafeExp}) {
            for (int32_t i = -40000; i <= 40000; ++i) {
                const float x = static_cast<float>(i) * 0.0011f;
                const float v[2] = {activateForward(act, x), activateBackward(act, x, 1.0f)};
                h = checksum(v, h);
            }
        }
        CHECK(h == 0x5147965acfbcf1c5ull);
    }
    SUBCASE("frequency encoding") {
        auto res = createEncoding(EncodingConfig::makeFrequency(1, 10, true));
        REQUIRE(res.ok());
        std::vector<float> in(20000), out(in.size() * res.value()->outputDim());
        Rng rng(7);
        for (auto& x : in) x = rng.nextUniform(-3.0f, 3.0f);
        res.value()->forward(in, {}, out, static_cast<uint32_t>(in.size()));
        CHECK(checksum(out) == 0xdb3590dc2390543dull);
    }
    SUBCASE("training: hash grid and frequency encodings, SiLU, SafeExp, Adam, EMA, 4 threads") {
        ThreadCountGuard guard(4);
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeComposite(6, {
            {0, EncodingConfig::makeHashGrid3D(6, 2, 4, 1.5f, 11)},
            {3, EncodingConfig::makeFrequency(3, 4, true)}}, true);
        cfg.mlp.hiddenWidth = 32;
        cfg.mlp.hiddenLayers = 2;
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = Activation::SiLU;
        cfg.mlp.outputActivation = Activation::SafeExp;
        cfg.loss = LossType::RelativeL2;
        cfg.ema.enabled = true;
        auto res = CpuNetwork::create(cfg);
        REQUIRE(res.ok());
        auto& net = res.value();
        constexpr uint32_t n = 2048;
        std::vector<float> in(n * 6u), target(n * 3u), out(n * 3u);
        Rng rng(11);
        for (uint32_t step = 0; step < 20u; ++step) {
            for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
            for (auto& t : target) t = rng.nextUniform(0.1f, 4.0f);
            net.trainStep(in, target, n);
        }
        CHECK(checksum(net.mlpMasterParams()) == 0xad547feb182736e7ull);
        CHECK(checksum(net.encEmaParams()) == 0x06d2cd98e243b394ull);
        net.infer(in, out, n);
        CHECK(checksum(out) == 0x4b95a6c1872a3e31ull);
        net.infer(in, out, n, true, CpuPrecisionMode::Fp16Emulated);
        CHECK(checksum(out) == 0xfb16c9c1690647bbull);
    }
}
