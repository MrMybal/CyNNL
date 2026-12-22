// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/encoding.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/core/numerics.hpp"

#include <cmath>
#include <limits>
#include <vector>

using namespace cynnl;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

bool allFinite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

} // namespace

TEST_CASE("Non-finite encoding inputs are sanitized to 0 for every encoding") {
    const std::vector<EncodingConfig> configs = {
        EncodingConfig::makeIdentity(3),
        EncodingConfig::makeFrequency(3, 6, true),
        EncodingConfig::makeTriangleWave(3, 5, true),
        EncodingConfig::makeOneBlob(3, 8),
        EncodingConfig::makeSphericalHarmonics(4, true),
        EncodingConfig::makeSphericalHarmonics(3, false),
        EncodingConfig::makeGrid2D(4, 2, 4, 1.5f),
        EncodingConfig::makeHashGrid3D(5, 2, 4, 1.7f, 8),
        EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, 8)}}, true),
    };

    for (const auto& cfg : configs) {
        auto encRes = createEncoding(cfg);
        REQUIRE(encRes.ok());
        const auto& enc = *encRes.value();
        const uint32_t inD = enc.inputDim();
        const uint32_t outD = enc.outputDim();
        constexpr uint32_t N = 12;

        std::vector<float> params(static_cast<size_t>(enc.paramCount()));
        Rng prng(17);
        for (auto& p : params) p = prng.nextUniform(-0.5f, 0.5f);

        Rng rng(99 + static_cast<uint64_t>(cfg.type));
        std::vector<float> dirty(N * inD), clean(N * inD);
        const float specials[] = {kNaN, kInf, -kInf, -kNaN};
        for (size_t i = 0; i < dirty.size(); ++i) {
            const float x = rng.nextUniform(0.05f, 0.95f);
            const bool bad = (i % 3u) == (i / inD) % 3u;
            dirty[i] = bad ? specials[i % 4u] : x;
            clean[i] = bad ? 0.0f : x;
        }

        std::vector<float> outDirty(N * outD, -1.0f), outClean(N * outD, -2.0f);
        enc.forward(dirty, params, outDirty, N);
        enc.forward(clean, params, outClean, N);
        INFO("encoding type " << static_cast<int>(cfg.type));
        CHECK(allFinite(outDirty));
        CHECK(outDirty == outClean);

        std::vector<float> dOut(N * outD);
        for (auto& g : dOut) g = rng.nextUniform(-1.0f, 1.0f);
        std::vector<float> dIn(N * inD, 7.0f);
        std::vector<float> dParams(params.size(), 0.0f);
        enc.backward(dirty, params, dOut, dParams, dIn, N);
        CHECK(allFinite(dIn));
        CHECK(allFinite(dParams));
        for (size_t i = 0; i < dirty.size(); ++i) {
            if (!std::isfinite(dirty[i])) {
                CHECK(dIn[i] == 0.0f);
            }
        }
        // Parameter gradients use the sanitized inputs
        std::vector<float> dParamsClean(params.size(), 0.0f);
        enc.backward(clean, params, dOut, dParamsClean, {}, N);
        CHECK(dParams == dParamsClean);
    }
}

TEST_CASE("Huge finite encoding inputs give finite outputs and gradients") {
    const std::vector<EncodingConfig> configs = {
        EncodingConfig::makeFrequency(3, 16, false),
        EncodingConfig::makeTriangleWave(3, 8, false),
        EncodingConfig::makeTriangleWave(3, 32, true),
        EncodingConfig::makeOneBlob(3, 16),
        EncodingConfig::makeSphericalHarmonics(4, true),
        EncodingConfig::makeSphericalHarmonics(4, false),
        EncodingConfig::makeGrid2D(4, 2, 4, 1.5f),
        EncodingConfig::makeHashGrid3D(5, 2, 4, 1.7f, 8),
    };
    for (const auto& cfg : configs) {
        auto encRes = createEncoding(cfg);
        REQUIRE(encRes.ok());
        const auto& enc = *encRes.value();
        std::vector<float> params(static_cast<size_t>(enc.paramCount()), 0.25f);
        INFO("encoding type " << static_cast<int>(cfg.type));
        for (const float huge : {1e7f, 3e13f, 1e20f, 3e38f, -3e38f}) {
            CAPTURE(huge);
            const std::vector<float> in = {huge, -0.5f * huge, 0.25f * huge};
            std::vector<float> out(enc.outputDim()), dOut(enc.outputDim(), 1e-3f), dIn(3, 0.0f);
            enc.forward({in.data(), enc.inputDim()}, params, out, 1);
            CHECK(allFinite(out));
            enc.backward({in.data(), enc.inputDim()}, params, dOut, {}, {dIn.data(), enc.inputDim()}, 1);
            CHECK(allFinite(dIn));
        }
    }

    // Triangle wave: the phase of every float from 2^24 on is 0, as it is just below.
    auto wave = createEncoding(EncodingConfig::makeTriangleWave(1, 4, false));
    REQUIRE(wave.ok());
    for (const float x : {16777216.0f, 16777218.0f, 1e12f, -1e12f, 3e38f}) {
        const std::vector<float> in = {x};
        std::vector<float> out(4);
        wave.value()->forward(in, {}, out, 1);
        CHECK(out == std::vector<float>(4, -1.0f));
    }
}

TEST_CASE("quantizeToInt8: NaN -> 0, round half away from zero, clamp to +/-127") {
    CHECK(quantizeToInt8(kNaN) == 0);
    CHECK(quantizeToInt8(-kNaN) == 0);
    CHECK(quantizeToInt8(kInf) == 127);
    CHECK(quantizeToInt8(-kInf) == -127);
    CHECK(quantizeToInt8(300.0f) == 127);
    CHECK(quantizeToInt8(-128.0f) == -127);
    CHECK(quantizeToInt8(2.5f) == 3);
    CHECK(quantizeToInt8(-2.5f) == -3);
    CHECK(quantizeToInt8(0.5f) == 1);
    CHECK(quantizeToInt8(0.49999997f) == 0);
    CHECK(quantizeToInt8(-0.49999997f) == 0);
    CHECK(quantizeToInt8(126.5f) == 127);
    CHECK(sanitizeInput(kNaN) == 0.0f);
    CHECK(sanitizeInput(-kInf) == 0.0f);
    CHECK(sanitizeInput(-3.5f) == -3.5f);
}

TEST_CASE("CpuNetwork inference with non-finite inputs stays finite in every precision mode") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeGrid2D(3, 2, 4, 1.5f)},
        {2, EncodingConfig::makeFrequency(3, 4, true)}}, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 2;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    const auto& net = netRes.value();

    std::vector<float> in = {kNaN, 0.5f, kInf, -kInf, kNaN,
                             0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    std::vector<float> clean = {0.0f, 0.5f, 0.0f, 0.0f, 0.0f,
                                0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    for (auto mode : {CpuPrecisionMode::Fp32, CpuPrecisionMode::Fp16Emulated, CpuPrecisionMode::Int8Dp4aEmulated}) {
        std::vector<float> out(4), outClean(4);
        net.infer(in, out, 2, true, mode);
        net.infer(clean, outClean, 2, true, mode);
        CHECK(allFinite(out));
        CHECK(out == outClean);
    }
}
