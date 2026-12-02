// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/encoding.hpp"
#include "cynnl/core/grad_check.hpp"

#include <cmath>
#include <vector>

using namespace cynnl;

namespace {

std::vector<float> makeSafeInputs(uint32_t samples, uint32_t dim, float lo, float hi, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> v(static_cast<size_t>(samples) * dim);
    for (auto& x : v) {
        x = rng.nextUniform(lo, hi);
    }
    return v;
}

} // namespace

TEST_CASE("Encoding finite-difference gradients: Identity") {
    auto encRes = createEncoding(EncodingConfig::makeIdentity(4));
    REQUIRE(encRes.ok());
    auto inputs = makeSafeInputs(8, 4, -2.0f, 2.0f, 101);
    auto rep = checkEncodingInputGradient(*encRes.value(), inputs, {}, 8);
    INFO(rep.detail);
    CHECK(rep.passed);
}

TEST_CASE("Encoding finite-difference gradients: Frequency") {
    for (bool incId : {false, true}) {
        auto encRes = createEncoding(EncodingConfig::makeFrequency(3, 4, incId));
        REQUIRE(encRes.ok());
        auto inputs = makeSafeInputs(6, 3, -1.0f, 1.0f, 202 + (incId ? 1 : 0));
        GradCheckOptions opt;
        opt.eps = 1e-4f;
        opt.absTol = 5e-3;
        opt.relTol = 2e-2;
        auto rep = checkEncodingInputGradient(*encRes.value(), inputs, {}, 6, opt);
        INFO(rep.detail);
        CHECK(rep.passed);
    }
}

TEST_CASE("Encoding finite-difference gradients: TriangleWave") {
    auto encRes = createEncoding(EncodingConfig::makeTriangleWave(3, 4, true));
    REQUIRE(encRes.ok());
    // Choose values away from exact dyadic kink points (k / 2^4)
    std::vector<float> inputs = {
        0.137f, 0.291f, 0.613f,
        0.742f, 0.083f, 0.419f,
        0.911f, 0.527f, 0.211f,
        0.367f, 0.823f, 0.173f
    };
    GradCheckOptions opt;
    opt.eps = 1e-4f;
    opt.absTol = 2e-3;
    opt.relTol = 1e-2;
    auto rep = checkEncodingInputGradient(*encRes.value(), inputs, {}, 4, opt);
    INFO(rep.detail);
    CHECK(rep.passed);
}

TEST_CASE("Encoding finite-difference gradients: OneBlob") {
    auto encRes = createEncoding(EncodingConfig::makeOneBlob(2, 16));
    REQUIRE(encRes.ok());
    auto& enc = *encRes.value();

    // Verify partition of unity inside interior [2/B, 1 - 2/B]
    std::vector<float> x = {0.35f, 0.72f};
    std::vector<float> y(enc.outputDim(), 0.0f);
    enc.forward(x, {}, y, 1);
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t b = 0; b < 16; ++b) {
        sum0 += y[b];
        sum1 += y[16 + b];
    }
    CHECK(sum0 == doctest::Approx(1.0f).epsilon(1e-5));
    CHECK(sum1 == doctest::Approx(1.0f).epsilon(1e-5));

    auto inputs = makeSafeInputs(8, 2, 0.05f, 0.95f, 303);
    GradCheckOptions opt;
    opt.eps = 5e-4f;
    opt.absTol = 3e-3;
    opt.relTol = 2e-2;
    auto rep = checkEncodingInputGradient(enc, inputs, {}, 8, opt);
    INFO(rep.detail);
    CHECK(rep.passed);
}

TEST_CASE("Encoding finite-difference gradients: SphericalHarmonics (L=2,3,4)") {
    for (uint32_t degree : {2u, 3u, 4u}) {
        for (bool normalize : {false, true}) {
            auto encRes = createEncoding(EncodingConfig::makeSphericalHarmonics(degree, normalize));
            REQUIRE(encRes.ok());
            auto& enc = *encRes.value();
            CHECK(enc.outputDim() == degree * degree);

            auto inputs = makeSafeInputs(6, 3, -1.0f, 1.0f, 400 + degree * 10 + (normalize ? 1 : 0));
            // Keep vectors safely away from zero length
            for (size_t s = 0; s < 6; ++s) {
                inputs[s * 3 + 0] += (inputs[s * 3 + 0] >= 0.0f ? 0.35f : -0.35f);
            }

            GradCheckOptions opt;
            opt.eps = 5e-4f;
            opt.absTol = 3e-3;
            opt.relTol = 2e-2;
            auto rep = checkEncodingInputGradient(enc, inputs, {}, 6, opt);
            INFO("degree=" << degree << " normalize=" << normalize << " " << rep.detail);
            CHECK(rep.passed);
        }
    }
}

TEST_CASE("Encoding finite-difference gradients: MultiResGrid2D (input + params)") {
    auto encRes = createEncoding(EncodingConfig::makeGrid2D(4, 2, 4, 1.5f));
    REQUIRE(encRes.ok());
    auto& enc = *encRes.value();
    REQUIRE(enc.hasTrainableParams());

    std::vector<float> params(static_cast<size_t>(enc.paramCount()));
    Rng rng(505);
    for (auto& p : params) p = rng.nextUniform(-0.5f, 0.5f);

    // Stay inside interior cell regions (away from exact grid lines)
    std::vector<float> inputs = {
        0.137f, 0.291f,
        0.613f, 0.742f,
        0.419f, 0.183f,
        0.827f, 0.539f
    };

    GradCheckOptions opt;
    opt.eps = 5e-4f;
    opt.absTol = 2e-3;
    opt.relTol = 1e-2;

    auto repIn = checkEncodingInputGradient(enc, inputs, params, 4, opt);
    INFO("Grid2D input: " << repIn.detail);
    CHECK(repIn.passed);

    auto repParam = checkEncodingParamGradient(enc, inputs, params, 4, opt);
    INFO("Grid2D params: " << repParam.detail);
    CHECK(repParam.passed);
}

TEST_CASE("Encoding finite-difference gradients: MultiResHashGrid3D (dense + hashed)") {
    // Base res 4, scale 1.7, 6 levels, log2HashmapSize 8 (256 entries) -> coarse dense + fine hashed!
    auto encRes = createEncoding(EncodingConfig::makeHashGrid3D(6, 2, 4, 1.7f, 8));
    REQUIRE(encRes.ok());
    auto& enc = *encRes.value();
    REQUIRE(enc.hasTrainableParams());

    // Confirm we actually exercise both dense and hashed levels
    bool hasDense = false, hasHashed = false;
    for (const auto& lvl : enc.gridLevels()) {
        if (lvl.isDense) hasDense = true;
        else hasHashed = true;
    }
    CHECK(hasDense);
    CHECK(hasHashed);

    std::vector<float> params(static_cast<size_t>(enc.paramCount()));
    Rng rng(606);
    for (auto& p : params) p = rng.nextUniform(-0.5f, 0.5f);

    std::vector<float> inputs = {
        0.137f, 0.291f, 0.613f,
        0.742f, 0.183f, 0.419f,
        0.827f, 0.539f, 0.217f,
        0.311f, 0.683f, 0.871f
    };

    GradCheckOptions opt;
    opt.eps = 2e-4f;
    opt.absTol = 3e-3;
    opt.relTol = 2e-2;

    auto repIn = checkEncodingInputGradient(enc, inputs, params, 4, opt);
    INFO("HashGrid3D input: " << repIn.detail);
    CHECK(repIn.passed);

    auto repParam = checkEncodingParamGradient(enc, inputs, params, 4, opt);
    INFO("HashGrid3D params: " << repParam.detail);
    CHECK(repParam.passed);
}

TEST_CASE("Encoding finite-difference gradients: CompositeEncoding (NRC layout aligned to 16)") {
    // NRC-like input: pos(3) + dir(3) + roughness(1) = 7 inputs
    // Encodings: HashGrid3D(4 levels * 2 = 8) + SH(L=3 -> 9) + OneBlob(8 bins -> 8) = 25 -> padded to 32
    auto cfg = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);

    auto encRes = createEncoding(cfg);
    REQUIRE(encRes.ok());
    auto& enc = *encRes.value();
    CHECK(enc.rawOutputDim() == 25u);
    CHECK(enc.outputDim() == 32u);

    std::vector<float> params(static_cast<size_t>(enc.paramCount()));
    Rng rng(707);
    for (auto& p : params) p = rng.nextUniform(-0.4f, 0.4f);

    std::vector<float> inputs = {
        0.137f, 0.291f, 0.613f,   0.4f, -0.7f, 0.5f,   0.25f,
        0.742f, 0.183f, 0.419f,  -0.6f,  0.3f, 0.7f,   0.63f,
        0.517f, 0.821f, 0.279f,   0.2f,  0.8f,-0.4f,   0.48f
    };

    // Verify padding tail is strictly zero
    std::vector<float> out(3u * enc.outputDim(), 123.0f);
    enc.forward(inputs, params, out, 3);
    for (uint32_t s = 0; s < 3; ++s) {
        for (uint32_t c = 25; c < 32; ++c) {
            CHECK(out[s * 32 + c] == 0.0f);
        }
    }

    GradCheckOptions opt;
    opt.eps = 2e-4f;
    opt.absTol = 3e-3;
    opt.relTol = 2e-2;

    auto repIn = checkEncodingInputGradient(enc, inputs, params, 3, opt);
    INFO("Composite input: " << repIn.detail);
    CHECK(repIn.passed);

    auto repParam = checkEncodingParamGradient(enc, inputs, params, 3, opt);
    INFO("Composite params: " << repParam.detail);
    CHECK(repParam.passed);
}
