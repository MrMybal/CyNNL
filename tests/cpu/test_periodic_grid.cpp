// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// EncodingConfig::periodic: a Grid2D whose right and left (top and bottom) edges are the same vertices.

#include <doctest/doctest.h>

#include "cynnl/core/encoding.hpp"
#include "cynnl/core/grad_check.hpp"
#include "cynnl/core/network.hpp"
#include "cynnl/core/numerics.hpp"
#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cynnl;

namespace {

std::vector<float> encode(const IEncoding& enc, const std::vector<float>& params, const std::vector<float>& uv) {
    const uint32_t n = static_cast<uint32_t>(uv.size() / 2u);
    std::vector<float> out(static_cast<size_t>(n) * enc.outputDim());
    enc.forward(uv, params, out, n);
    return out;
}

float maxDifference(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

} // namespace

TEST_CASE("A periodic Grid2D has no seam and repeats, a plain one is clamped as before") {
    for (const bool periodic : {true, false}) {
        CAPTURE(periodic);
        auto res = createEncoding(EncodingConfig::makeGrid2D(3, 2, 8, 2.0f, periodic));
        REQUIRE(res.ok());
        const auto& enc = *res.value();
        std::vector<float> params(enc.paramCount());
        Rng rng(3);
        for (auto& p : params) p = rng.nextUniform(-1.0f, 1.0f);

        std::vector<float> left, right, inside, shifted;
        for (uint32_t i = 0; i < 16u; ++i) {
            const float v = (static_cast<float>(i) + 0.5f) / 16.0f; // exact in float, like the shifts
            left.insert(left.end(), {0.0f, v, v, 0.0f});
            right.insert(right.end(), {1.0f, v, v, 1.0f});
            inside.insert(inside.end(), {v, 1.0f - v});
            shifted.insert(shifted.end(), {v - 2.0f, 4.0f - v});
        }
        const float seam = maxDifference(encode(enc, params, left), encode(enc, params, right));
        const float repeat = maxDifference(encode(enc, params, inside), encode(enc, params, shifted));
        if (periodic) {
            CHECK(seam == 0.0f);
            CHECK(repeat == 0.0f);
            // Continuous across the edge: the grid of 32 cells moves by at most 2 * 2 * 32 * 2e-5
            const std::vector<float> before = {1.0f - 1e-5f, 0.3f}, after = {1.0f + 1e-5f, 0.3f};
            CHECK(maxDifference(encode(enc, params, before), encode(enc, params, after)) < 3e-3f);
            // A negative value too small to be told from an edge
            CHECK(maxDifference(encode(enc, params, {-1e-12f, 0.3f}), encode(enc, params, {0.0f, 0.3f})) == 0.0f);
        } else {
            CHECK(seam > 0.1f);
            CHECK(repeat > 0.1f);
        }
    }
}

TEST_CASE("Periodic Grid2D: gradients of inputs and parameters, on both accumulation paths") {
    auto res = createEncoding(EncodingConfig::makeGrid2D(2, 2, 4, 2.0f, true));
    REQUIRE(res.ok());
    const auto& enc = *res.value();
    std::vector<float> params(enc.paramCount());
    Rng rng(4);
    for (auto& p : params) p = rng.nextUniform(-1.0f, 1.0f);
    // In the last cells (they wrap), in the first ones, beyond [0, 1]; away from the cell edges
    const std::vector<float> inputs = {0.94f, 0.31f, 0.33f, 0.93f, 0.95f, 0.94f, 0.06f, 0.07f, 1.94f, -0.81f, -0.06f, 2.69f};
    GradCheckOptions opt;
    opt.eps = 1e-3f;
    opt.absTol = 5e-3;
    opt.relTol = 2e-2;
    const auto inputReport = checkEncodingInputGradient(enc, inputs, params, 6, opt);
    INFO(inputReport.detail);
    CHECK(inputReport.passed);
    const auto paramReport = checkEncodingParamGradient(enc, inputs, params, 6, opt);
    INFO(paramReport.detail);
    CHECK(paramReport.passed);

    // Levels beyond the buffers of the workers are summed by another code: same gradients
    auto bigRes = createEncoding(EncodingConfig::makeGrid2D(1, 2, 2048, 1.0f, true));
    REQUIRE(bigRes.ok());
    const auto& big = *bigRes.value();
    constexpr uint32_t N = 20000;
    constexpr uint32_t kSide = 2049;
    std::vector<float> uv(N * 2u), dOut(N * 2u, 1.0f), grad(big.paramCount(), 0.0f), expected(big.paramCount(), 0.0f);
    for (auto& x : uv) x = 1.0f + (rng.nextUniform(0.0f, 8.0f) - 4.0f) / 2048.0f; // around the corner
    big.backward(uv, {}, dOut, grad, {}, N);
    for (uint32_t s = 0; s < N; ++s) {
        big.backward(std::span<const float>(uv).subspan(s * 2u, 2), {}, std::span<const float>(dOut).subspan(s * 2u, 2),
                     expected, {}, 1);
    }
    CHECK(maxDifference(grad, expected) < 1e-2f);
    double total = 0.0;
    float edge = 0.0f; // the vertices of the last row and column are never read
    for (uint32_t y = 0; y < kSide; ++y) {
        for (uint32_t x = 0; x < kSide; ++x) {
            const float g = std::fabs(grad[(static_cast<size_t>(y) * kSide + x) * 2u]);
            total += g;
            if (x == kSide - 1u || y == kSide - 1u) edge = std::max(edge, g);
        }
    }
    CHECK(total == doctest::Approx(static_cast<double>(N)).epsilon(1e-3));
    CHECK(edge == 0.0f);
}

TEST_CASE("Periodic Grid2D: configuration, .cynnl file, compatibility") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeGrid2D(2, 2, 8, 2.0f, true)},
        {2, EncodingConfig::makeSphericalHarmonics(2, true)}}, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 1;
    cfg.mlp.outputDim = 2;
    auto net = CpuNetwork::create(cfg);
    REQUIRE(net.ok());
    auto bytes = serializeNetwork(net.value());
    REQUIRE(bytes.ok());
    auto loaded = deserializeNetwork(bytes.value());
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().message);
    CHECK(loaded.value().config().encoding.slices[0].config.periodic);
    CHECK_FALSE(loaded.value().config().encoding.slices[1].config.periodic);
    const std::vector<float> in = {0.98f, 0.99f, 0.6f, 0.0f, 0.8f, 1.98f, -0.01f, 0.6f, 0.0f, 0.8f};
    std::vector<float> a(4), b(4);
    net.value().infer(in, a, 2, false);
    loaded.value().infer(in, b, 2, false);
    CHECK(a == b);
    CHECK(a[0] == doctest::Approx(a[2]).epsilon(1e-4));

    NetworkConfig plain = cfg;
    plain.encoding.slices[0].config.periodic = false;
    CHECK_FALSE(checkCompatible(cfg, plain).ok());
    CHECK(checkCompatible(cfg, plain).message.find("periodic") != std::string::npos);

    // Only a Grid2D has it
    for (auto enc : {EncodingConfig::makeHashGrid3D(2, 2, 4, 2.0f, 8), EncodingConfig::makeFrequency(2, 4)}) {
        enc.periodic = true;
        CHECK_FALSE(createEncoding(enc).ok());
    }
}
