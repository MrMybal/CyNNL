// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Inference through a CpuInferWorkspace allocates nothing. The counter is alloc_counter.hpp:
// replaced global operator new / delete (alloc_counter_new_delete.cpp) or the host's own.

#include <doctest/doctest.h>

#include "alloc_counter.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <vector>

using namespace cynnl;

TEST_CASE("CpuInferWorkspace inference performs zero heap allocations") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(9, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 10)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeComposite(3, {
            {0, EncodingConfig::makeFrequency(2, 3, true)},
            {2, EncodingConfig::makeOneBlob(1, 8)}}, false)}}, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.networkCount = 3;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    const auto& net = netRes.value();

    constexpr uint32_t kMaxBatch = 1500;
    constexpr uint32_t N = 5000; // > maxBatch: exercises chunking
    auto wsRes = CpuInferWorkspace::create(net, kMaxBatch);
    REQUIRE(wsRes.ok());
    auto& ws = wsRes.value();

    std::vector<float> in(N * 9), out(N * 3), ref(N * 3);
    std::vector<uint32_t> ids(N);
    Rng rng(1);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    for (auto& id : ids) id = rng.nextU32() % 3u;

    const CpuPrecisionMode modes[] = {CpuPrecisionMode::Fp32, CpuPrecisionMode::Fp16Emulated,
                                      CpuPrecisionMode::Int8Dp4aEmulated};
    bool allOk = true;
    test::beginAllocationCount();
    for (auto mode : modes) {
        allOk = allOk && net.infer(in, out, N, ws, true, 2, mode).ok();
        allOk = allOk && net.inferMultiNetwork(in, ids, out, N, ws, false, mode).ok();
    }
    const test::AllocationCount counted = test::endAllocationCount();
    const uint64_t allocations = counted.all;

    CHECK(allOk);
#if defined(_MSC_VER) && defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL > 0
    // MSVC debug iterators allocate a 16-byte container proxy for every std::string (Status
    // carries one). Those are an artifact of the Debug STL: only larger allocations count.
    INFO("allocations including debug proxies: " << allocations);
    CHECK(counted.large == 0u);
#else
    CHECK(allocations == 0u);
#endif

    // Sanity: the counter does see allocations
    test::beginAllocationCount();
    net.infer(in, ref, N, true, CpuPrecisionMode::Fp32, 2); // workspace-free path allocates
    CHECK(test::endAllocationCount().all > 0u);
}
