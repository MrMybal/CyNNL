// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

using namespace cynnl;

namespace {

NetworkConfig trainConfig(uint32_t networkCount, bool qat) {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 10)},
        {3, EncodingConfig::makeFrequency(2, 3, true)}}, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.networkCount = networkCount;
    cfg.seed = 21;
    cfg.qat.enabled = qat;
    cfg.optimizer.dynamicLossScale = true;
    return cfg;
}

struct Batch {
    std::vector<float> in;
    std::vector<float> tgt;
};

Batch makeBatch(uint32_t n, uint64_t seed) {
    Batch b;
    b.in.resize(static_cast<size_t>(n) * 5);
    b.tgt.resize(static_cast<size_t>(n) * 3);
    Rng rng(seed);
    for (auto& x : b.in) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& t : b.tgt) t = rng.nextUniform(0.1f, 0.9f);
    return b;
}

bool sameBits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// 0.2 trainStep, rebuilt from public building blocks (full-size MLP gradient, per-optimizer
// finite checks, sync of every network). Without overflow it must match the targeted 0.3 path.
float referenceTrainStep(CpuNetwork& net, const Batch& b, uint32_t n, uint32_t id) {
    const auto& cfg = net.config();
    const auto& enc = net.encoding();
    const auto& mlp = net.mlp();
    const uint64_t encPerNet = enc.paramCount();
    const uint32_t per = mlp.paramsPerNetwork();
    auto encSlice = std::span<float>(net.encMasterParams()).subspan(id * encPerNet, encPerNet);

    std::vector<float> encoded(static_cast<size_t>(n) * enc.outputDim());
    std::vector<float> pred(static_cast<size_t>(n) * 3), dPred(pred.size());
    MlpForwardCache cache;
    enc.forward(b.in, encSlice, encoded, n);
    mlp.forwardTrain(encoded, net.mlpMasterParams(), pred, cache, n, id, cfg.qat);
    LossParams lp;
    lp.type = cfg.loss;
    lp.epsilon = cfg.lossEpsilon;
    lp.huberDelta = cfg.huberDelta;
    lp.lossScale = net.mlpOptimStates()[id].currentLossScale;
    const float loss = computeLossAndGrad(pred, b.tgt, dPred, n, 3, lp);

    std::vector<float> dMlp(net.mlpMasterParams().size(), 0.0f);
    std::vector<float> dEncoded(encoded.size()), dEnc(encPerNet, 0.0f);
    mlp.backward(encoded, net.mlpMasterParams(), cache, dPred, dMlp, dEncoded, id, cfg.qat);
    enc.backward(b.in, encSlice, dEncoded, dEnc, {}, n);

    auto mlpSlice = std::span<float>(net.mlpMasterParams()).subspan(static_cast<size_t>(id) * per, per);
    const bool ok = stepOptimizer(mlpSlice, std::span<const float>(dMlp).subspan(static_cast<size_t>(id) * per, per),
                                  net.mlpOptimStates()[id], cfg.optimizer, cfg.optimizer.learningRate,
                                  mlp.weightDecayMask());
    if (ok) {
        net.encOptimStates()[id].currentLossScale = lp.lossScale;
        (void)stepOptimizer(encSlice, dEnc, net.encOptimStates()[id], cfg.optimizer,
                            cfg.optimizer.encodingLearningRate);
        updateEma(std::span<float>(net.mlpEmaParams()).subspan(static_cast<size_t>(id) * per, per), mlpSlice,
                  cfg.ema, net.mlpOptimStates()[id].step);
        updateEma(std::span<float>(net.encEmaParams()).subspan(id * encPerNet, encPerNet), encSlice, cfg.ema,
                  net.encOptimStates()[id].step);
    }
    net.syncDerivedWeights();
    return loss;
}

} // namespace

TEST_CASE("Targeted trainStep is bit-identical to the 0.2 algorithm (no overflow)") {
    for (bool qat : {false, true}) {
        CAPTURE(qat);
        auto aRes = CpuNetwork::create(trainConfig(3, qat));
        auto bRes = CpuNetwork::create(trainConfig(3, qat));
        REQUIRE(aRes.ok());
        REQUIRE(bRes.ok());
        auto& a = aRes.value();
        auto& b = bRes.value();
        for (uint32_t step = 0; step < 6; ++step) {
            const uint32_t id = (step * 2u) % 3u;
            const uint32_t n = 300 + step * 517;
            const Batch batch = makeBatch(n, 100 + step);
            const float la = a.trainStep(batch.in, batch.tgt, n, id);
            const float lb = referenceTrainStep(b, batch, n, id);
            CHECK(std::memcmp(&la, &lb, sizeof(float)) == 0);
        }
        CHECK(sameBits(a.mlpMasterParams(), b.mlpMasterParams()));
        CHECK(sameBits(a.mlpEmaParams(), b.mlpEmaParams()));
        CHECK(sameBits(a.encMasterParams(), b.encMasterParams()));
        CHECK(sameBits(a.encEmaParams(), b.encEmaParams()));
        CHECK(a.mlpFp16Params() == b.mlpFp16Params());
        CHECK(a.mlpEmaFp16Params() == b.mlpEmaFp16Params());
        CHECK(a.mlpQuantized().weights == b.mlpQuantized().weights);
        CHECK(a.mlpEmaQuantized().weights == b.mlpEmaQuantized().weights);
        CHECK(sameBits(a.mlpEmaQuantized().scales, b.mlpEmaQuantized().scales));
        for (uint32_t id = 0; id < 3; ++id) {
            CHECK(a.mlpOptimStates()[id].step == b.mlpOptimStates()[id].step);
            CHECK(sameBits(a.mlpOptimStates()[id].m, b.mlpOptimStates()[id].m));
            CHECK(sameBits(a.encOptimStates()[id].v, b.encOptimStates()[id].v));
        }
    }
}

TEST_CASE("trainStep only touches the trained network") {
    auto res = CpuNetwork::create(trainConfig(3, false));
    REQUIRE(res.ok());
    auto& net = res.value();
    const Batch warm = makeBatch(128, 1);
    for (uint32_t id = 0; id < 3; ++id) (void)net.trainStep(warm.in, warm.tgt, 128, id);

    const auto master = net.mlpMasterParams();
    const auto fp16 = net.mlpFp16Params();
    const auto q = net.mlpQuantized().weights;
    const auto enc = net.encMasterParams();
    (void)net.trainStep(warm.in, warm.tgt, 128, 1);

    const size_t per = net.mlpParamsPerNetwork();
    const size_t encPer = static_cast<size_t>(net.encParamsPerNetwork());
    const size_t qPer = net.mlpQuantized().weightsPerNetwork;
    for (uint32_t id : {0u, 2u}) {
        CHECK(std::equal(master.begin() + id * per, master.begin() + (id + 1) * per,
                         net.mlpMasterParams().begin() + id * per));
        CHECK(std::equal(fp16.begin() + id * per, fp16.begin() + (id + 1) * per,
                         net.mlpFp16Params().begin() + id * per));
        CHECK(std::equal(q.begin() + id * qPer, q.begin() + (id + 1) * qPer,
                         net.mlpQuantized().weights.begin() + id * qPer));
        CHECK(std::equal(enc.begin() + id * encPer, enc.begin() + (id + 1) * encPer,
                         net.encMasterParams().begin() + id * encPer));
    }
    CHECK_FALSE(std::equal(master.begin() + per, master.begin() + 2 * per, net.mlpMasterParams().begin() + per));

    // Derived buffers of the trained network equal a full resync
    const auto fp16After = net.mlpFp16Params();
    const auto qAfter = net.mlpEmaQuantized().scales;
    net.syncDerivedWeights();
    CHECK(fp16After == net.mlpFp16Params());
    CHECK(sameBits(qAfter, net.mlpEmaQuantized().scales));
}

TEST_CASE("Non-finite gradients skip the whole step and back off the shared loss scale") {
    auto res = CpuNetwork::create(trainConfig(2, false));
    REQUIRE(res.ok());
    auto& net = res.value();
    const Batch good = makeBatch(256, 3);
    (void)net.trainStep(good.in, good.tgt, 256, 0);

    Batch bad = good;
    bad.tgt[17] = std::numeric_limits<float>::infinity();
    const auto master = net.mlpMasterParams();
    const auto ema = net.mlpEmaParams();
    const auto enc = net.encMasterParams();
    const auto encEma = net.encEmaParams();
    const uint64_t mlpStep = net.mlpOptimStates()[0].step;
    const uint64_t encStep = net.encOptimStates()[0].step;
    const float scale = net.mlpOptimStates()[0].currentLossScale;

    (void)net.trainStep(bad.in, bad.tgt, 256, 0);
    CHECK(sameBits(master, net.mlpMasterParams()));
    CHECK(sameBits(ema, net.mlpEmaParams()));
    CHECK(sameBits(enc, net.encMasterParams()));
    CHECK(sameBits(encEma, net.encEmaParams()));
    CHECK(net.mlpOptimStates()[0].step == mlpStep);
    CHECK(net.encOptimStates()[0].step == encStep);
    CHECK(net.mlpOptimStates()[0].currentLossScale == scale * 0.5f);
    CHECK(net.encOptimStates()[0].currentLossScale == scale * 0.5f);
    CHECK(net.mlpOptimStates()[1].currentLossScale == scale); // other network untouched

    (void)net.trainStep(good.in, good.tgt, 256, 0);
    CHECK(net.mlpOptimStates()[0].step == mlpStep + 1);
    CHECK(net.encOptimStates()[0].step == encStep + 1);
    CHECK(net.encOptimStates()[0].goodStepsSinceOverflow == net.mlpOptimStates()[0].goodStepsSinceOverflow);
}

TEST_CASE("Weight decay never touches the grids, only the MLP weights") {
    for (const OptimizerType type : {OptimizerType::Adam, OptimizerType::SGD}) {
        CAPTURE(static_cast<int>(type));
        NetworkConfig cfg = trainConfig(1, false);
        cfg.optimizer.type = type;
        cfg.optimizer.weightDecay = 1e-2f;
        auto res = CpuNetwork::create(cfg);
        REQUIRE(res.ok());
        auto& net = res.value();
        for (auto& p : net.encMasterParams()) p = 0.5f;
        const auto mlp = net.mlpMasterParams();

        const uint32_t n = 64;
        const Batch b = makeBatch(n, 5);
        const std::vector<float> zero(static_cast<size_t>(n) * 3, 0.0f);
        for (int step = 0; step < 50; ++step) {
            REQUIRE(net.trainStepFromOutputGrad(b.in, zero, n, 0, 1.0f).ok());
        }
        CHECK(std::all_of(net.encMasterParams().begin(), net.encMasterParams().end(),
                          [](float p) { return p == 0.5f; }));
        CHECK_FALSE(sameBits(mlp, net.mlpMasterParams()));
    }
}
