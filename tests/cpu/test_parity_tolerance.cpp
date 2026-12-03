// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/core/parity.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <limits>
#include <vector>

using namespace cynnl;

TEST_CASE("parityTolerance values and mixed metric") {
    static_assert(parityTolerance(ExecutionBackend::CpuRef) == 1e-5f);
    CHECK(parityTolerance(ExecutionBackend::GpuFp16) == 2e-2f);
    CHECK(parityTolerance(ExecutionBackend::GpuCoopMat) == 5e-2f);
    CHECK(parityTolerance(ExecutionBackend::GpuCoopVec) == 5e-2f);
    CHECK(parityTolerance(ExecutionBackend::GpuDp4a) == 5e-2f);
    CHECK(parityTolerance(ExecutionBackend::Auto) == 5e-2f);

    CHECK(parityError(0.5f, 0.51f) == doctest::Approx(0.01f));       // absolute below 1
    CHECK(parityError(100.0f, 101.0f) == doctest::Approx(1.0f / 101.0f)); // relative above 1
    CHECK(parityError(-3.0f, 3.0f) == doctest::Approx(2.0f));
    CHECK(parityError(std::numeric_limits<float>::quiet_NaN(), 0.0f) > 1e30f);
    CHECK(withinParity(10.0f, 10.4f, ExecutionBackend::GpuDp4a));
    CHECK_FALSE(withinParity(10.0f, 10.6f, ExecutionBackend::GpuDp4a));
    CHECK_FALSE(withinParity(1.0f, std::numeric_limits<float>::quiet_NaN(), ExecutionBackend::Auto));
}

TEST_CASE("CPU reference is at CpuRef parity across thread counts") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 10);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.outputDim = 3;
    auto res = CpuNetwork::create(cfg);
    REQUIRE(res.ok());
    const auto& net = res.value();
    constexpr uint32_t N = 5000;
    std::vector<float> in(N * 3), a(N * 3), b(N * 3);
    Rng rng(4);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    const uint32_t saved = threadCount();
    setThreadCount(1);
    net.infer(in, a, N);
    setThreadCount(7);
    net.infer(in, b, N);
    setThreadCount(saved);
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, parityError(a[i], b[i]));
    CHECK(worst <= parityTolerance(ExecutionBackend::CpuRef));
}
