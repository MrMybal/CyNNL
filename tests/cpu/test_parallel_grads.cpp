// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/encoding.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/core/optimizer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace cynnl;

namespace {

constexpr uint32_t kN = 4096;
constexpr uint32_t kSubBatches[] = {1000, 1000, 1000, 1000, 96}; // each < 1024 -> single chunk

struct ThreadCountGuard {
    uint32_t saved = threadCount();
    explicit ThreadCountGuard(uint32_t n) { setThreadCount(n); }
    ~ThreadCountGuard() { setThreadCount(saved); }
};

std::vector<float> randomVec(size_t n, uint64_t seed, float lo, float hi) {
    std::vector<float> v(n);
    Rng rng(seed);
    for (auto& x : v) x = rng.nextUniform(lo, hi);
    return v;
}

// |a - b| <= 1e-5 * max|b| + 1e-7 element-wise (different summation orders)
void checkClose(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float maxAbs = 0.0f;
    for (float x : b) maxAbs = std::max(maxAbs, std::fabs(x));
    const float tol = 1e-5f * maxAbs + 1e-7f;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    CAPTURE(worst);
    CAPTURE(tol);
    CHECK(worst <= tol);
    CHECK(maxAbs > 0.0f);
}

bool sameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void checkEncoding(const EncodingConfig& cfg) {
    auto res = createEncoding(cfg);
    REQUIRE(res.ok());
    const IEncoding& enc = *res.value();
    const uint32_t inD = enc.inputDim();
    const uint32_t outD = enc.outputDim();
    std::vector<float> params(static_cast<size_t>(enc.paramCount()));
    enc.initParams(params, 3);
    for (auto& p : params) p += 0.01f; // non-zero values for input gradients
    const auto in = randomVec(static_cast<size_t>(kN) * inD, 4, 0.0f, 1.0f);
    const auto dOut = randomVec(static_cast<size_t>(kN) * outD, 5, -1.0f, 1.0f);

    std::vector<float> dP(params.size(), 0.0f), dIn(static_cast<size_t>(kN) * inD);
    enc.backward(in, params, dOut, dP, dIn, kN);

    std::vector<float> dPSub(params.size(), 0.0f), dInSub(dIn.size());
    uint32_t first = 0;
    for (uint32_t n : kSubBatches) {
        enc.backward(std::span<const float>(in).subspan(static_cast<size_t>(first) * inD, static_cast<size_t>(n) * inD),
                     params,
                     std::span<const float>(dOut).subspan(static_cast<size_t>(first) * outD, static_cast<size_t>(n) * outD),
                     dPSub,
                     std::span<float>(dInSub).subspan(static_cast<size_t>(first) * inD, static_cast<size_t>(n) * inD), n);
        first += n;
    }
    REQUIRE(first == kN);
    checkClose(dP, dPSub);
    CHECK(sameBits(dIn, dInSub)); // per-sample, order independent

    // Deterministic across runs (per-worker buffers + ordered reduction)
    for (int run = 0; run < 3; ++run) {
        std::vector<float> again(params.size(), 0.0f);
        enc.backward(in, params, dOut, again, {}, kN);
        CHECK(sameBits(again, dP));
    }
}

// Parameter gradients of one backward pass on 16 threads (or on one).
std::vector<float> paramGrads(const EncodingConfig& cfg, uint32_t sampleCount, uint32_t threads) {
    ThreadCountGuard guard(threads);
    auto res = createEncoding(cfg);
    REQUIRE(res.ok());
    const IEncoding& enc = *res.value();
    const std::vector<float> params(static_cast<size_t>(enc.paramCount()), 0.01f);
    const auto in = randomVec(static_cast<size_t>(sampleCount) * enc.inputDim(), 4, 0.0f, 1.0f);
    const auto dOut = randomVec(static_cast<size_t>(sampleCount) * enc.outputDim(), 5, -1.0f, 1.0f);
    std::vector<float> dP(params.size(), 0.0f);
    enc.backward(in, params, dOut, dP, {}, sampleCount);
    return dP;
}

} // namespace

TEST_CASE("Multithreaded Grid2D / HashGrid3D gradients == sum of single-chunk sub-batches, deterministic") {
    ThreadCountGuard guard(8);
    SUBCASE("Grid2D") { checkEncoding(EncodingConfig::makeGrid2D(4, 2, 8, 2.0f)); }
    SUBCASE("HashGrid3D dense + hashed levels") { checkEncoding(EncodingConfig::makeHashGrid3D(6, 2, 4, 1.8f, 12)); }
}

// 16 workers x 4 bytes: levels beyond 524 288 parameters in total do not fit the 32 MiB of
// per-worker buffers and take the other accumulation path.
TEST_CASE("Grid gradients beyond the per-worker buffer budget are deterministic") {
    SUBCASE("some levels beyond the budget: 12x2, T=2^15 (689 520 parameters)") {
        const auto cfg = EncodingConfig::makeHashGrid3D(12, 2, 16, 1.4f, 15);
        const auto first = paramGrads(cfg, 16384, 16);
        CHECK(first.size() > 524288u);
        for (int run = 0; run < 4; ++run) {
            CHECK(sameBits(paramGrads(cfg, 16384, 16), first));
        }
        checkClose(first, paramGrads(cfg, 16384, 1));
    }
    // Every level beyond the budget: summed in sample order, so the bits are those of one thread.
    SUBCASE("HashGrid3D, every level beyond the budget, large batch") {
        const auto cfg = EncodingConfig::makeHashGrid3D(2, 2, 128, 2.0f, 19);
        CHECK(sameBits(paramGrads(cfg, 100000, 16), paramGrads(cfg, 100000, 1)));
    }
    SUBCASE("Grid2D, every level beyond the budget") {
        const auto cfg = EncodingConfig::makeGrid2D(2, 2, 800, 1.5f);
        CHECK(sameBits(paramGrads(cfg, 16384, 16), paramGrads(cfg, 16384, 1)));
    }
}

TEST_CASE("CPU training of a large hash grid gives the same bits in every run") {
    ThreadCountGuard guard(16);
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeHashGrid3D(12, 2, 16, 1.4f, 15);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 1;
    constexpr uint32_t n = 8192;
    const auto train = [&] {
        auto res = CpuNetwork::create(cfg);
        REQUIRE(res.ok());
        auto& net = res.value();
        for (uint32_t step = 0; step < 3u; ++step) {
            const auto in = randomVec(static_cast<size_t>(n) * net.inputDim(), 10 + step, 0.0f, 1.0f);
            const auto target = randomVec(static_cast<size_t>(n) * net.outputDim(), 20 + step, 0.0f, 1.0f);
            net.trainStep(in, target, n);
        }
        const auto enc = net.encMasterParams();
        return std::vector<float>(enc.begin(), enc.end());
    };
    const auto first = train();
    for (int run = 0; run < 3; ++run) {
        CHECK(sameBits(train(), first));
    }
}

TEST_CASE("Optimizer, EMA and finite check give the same bits on any number of threads") {
    constexpr size_t n = 150001; // several ranges, the last one shorter
    const auto start = randomVec(n, 1, -1.0f, 1.0f);
    std::vector<uint8_t> mask(n);
    for (size_t i = 0; i < n; ++i) mask[i] = static_cast<uint8_t>(i % 3u != 0u);

    for (const OptimizerType type : {OptimizerType::Adam, OptimizerType::SGD}) {
        for (const float weightDecay : {0.0f, 0.01f}) {
            for (const bool masked : {false, true}) {
                CAPTURE(static_cast<int>(type));
                CAPTURE(weightDecay);
                CAPTURE(masked);
                OptimizerConfig cfg;
                cfg.type = type;
                cfg.weightDecay = weightDecay;
                EmaConfig ema;
                ema.enabled = true;
                const auto run = [&](uint32_t threads) {
                    ThreadCountGuard guard(threads);
                    std::vector<float> params = start, avg = start;
                    OptimizerState state;
                    state.init(n, cfg);
                    for (uint32_t step = 0; step < 3u; ++step) {
                        const auto grads = randomVec(n, 50 + step, -10.0f, 10.0f);
                        CHECK(stepOptimizer(params, grads, state, cfg, 0.01f,
                                            masked ? std::span<const uint8_t>(mask) : std::span<const uint8_t>{}));
                        updateEma(avg, params, ema, state.step);
                    }
                    params.insert(params.end(), avg.begin(), avg.end());
                    params.insert(params.end(), state.m.begin(), state.m.end());
                    params.insert(params.end(), state.v.begin(), state.v.end());
                    return params;
                };
                CHECK(sameBits(run(16), run(1)));
            }
        }
    }

    ThreadCountGuard guard(16);
    std::vector<float> values = start;
    CHECK(allFinite(values));
    for (const size_t at : {size_t{0}, size_t{70000}, n - 1}) {
        for (const float bad : {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity()}) {
            values[at] = bad;
            CHECK_FALSE(allFinite(values));
            values[at] = start[at];
        }
    }
    CHECK(allFinite({}));
}

TEST_CASE("Moments too small for a normal float become zero, the parameters do not move") {
    // Untouched grid cells: the first moment decays into subnormal numbers, which processors
    // handle many times slower than the others.
    for (const OptimizerType type : {OptimizerType::Adam, OptimizerType::SGD}) {
        CAPTURE(static_cast<int>(type));
        OptimizerConfig cfg;
        cfg.type = type;
        cfg.weightDecay = 0.0f; // with SGD it feeds the velocity
        std::vector<float> params(64, 0.25f);
        const std::vector<float> grads(64, 0.0f);
        OptimizerState state;
        state.init(params.size(), cfg);
        for (auto& m : state.m) m = 1.2e-38f;
        for (auto& v : state.v) v = 1e-6f;
        applyOptimizerStep(params, grads, state, cfg, 0.01f, 1.0f);
        CHECK(std::all_of(state.m.begin(), state.m.end(), [](float m) { return m == 0.0f; }));
        CHECK(std::all_of(state.v.begin(), state.v.end(), [](float v) { return v > 0.9e-6f; }));
        CHECK(std::all_of(params.begin(), params.end(), [](float p) { return p == 0.25f; }));
    }
}

TEST_CASE("Multithreaded MLP gradients == sum of single-chunk sub-batches, deterministic") {
    ThreadCountGuard guard(8);
    MlpConfig cfg;
    cfg.hiddenWidth = 32;
    cfg.hiddenLayers = 2;
    cfg.outputDim = 3;
    cfg.hiddenActivation = Activation::SiLU;
    constexpr uint32_t inD = 16;
    auto res = CpuMlp::create(inD, cfg, 2);
    REQUIRE(res.ok());
    const CpuMlp& mlp = res.value();
    std::vector<float> params(static_cast<size_t>(mlp.totalParamCount()));
    mlp.initParams(params, 9);
    const auto in = randomVec(static_cast<size_t>(kN) * inD, 6, -1.0f, 1.0f);
    const auto dOut = randomVec(static_cast<size_t>(kN) * 3, 7, -1.0f, 1.0f);

    for (bool qat : {false, true}) {
        CAPTURE(qat);
        QatConfig q;
        q.enabled = qat;
        MlpForwardCache cache;
        std::vector<float> out(static_cast<size_t>(kN) * 3);
        mlp.forwardTrain(in, params, out, cache, kN, 1, q);
        std::vector<float> dP(mlp.paramsPerNetwork(), 0.0f), dIn(in.size());
        mlp.backwardNetwork(in, params, cache, dOut, dP, dIn, 1, q);

        std::vector<float> dPSub(dP.size(), 0.0f), dInSub(dIn.size());
        uint32_t first = 0;
        for (uint32_t n : kSubBatches) {
            const auto subIn = std::span<const float>(in).subspan(static_cast<size_t>(first) * inD, static_cast<size_t>(n) * inD);
            std::vector<float> subOut(static_cast<size_t>(n) * 3);
            MlpForwardCache subCache;
            mlp.forwardTrain(subIn, params, subOut, subCache, n, 1, q);
            CHECK(std::equal(subOut.begin(), subOut.end(), out.begin() + static_cast<ptrdiff_t>(first) * 3));
            mlp.backwardNetwork(subIn, params, subCache,
                                std::span<const float>(dOut).subspan(static_cast<size_t>(first) * 3, static_cast<size_t>(n) * 3),
                                dPSub, std::span<float>(dInSub).subspan(static_cast<size_t>(first) * inD, static_cast<size_t>(n) * inD),
                                1, q);
            first += n;
        }
        checkClose(dP, dPSub);
        CHECK(sameBits(dIn, dInSub));

        // backward() on the full gradient buffer writes the same values into network 1's slice
        std::vector<float> dAll(params.size(), 0.0f);
        mlp.backward(in, params, cache, dOut, dAll, {}, 1, q);
        CHECK(std::equal(dP.begin(), dP.end(), dAll.begin() + mlp.paramsPerNetwork()));
        CHECK(std::all_of(dAll.begin(), dAll.begin() + mlp.paramsPerNetwork(), [](float x) { return x == 0.0f; }));

        for (int run = 0; run < 3; ++run) {
            std::vector<float> again(dP.size(), 0.0f);
            mlp.backwardNetwork(in, params, cache, dOut, again, {}, 1, q);
            CHECK(sameBits(again, dP));
        }
    }
}
