// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"

#include <cmath>
#include <filesystem>
#include <vector>

using namespace cynnl;

TEST_CASE("Binary .cynnl serialization round-trip (FullWithOptim + CRC32 verification)") {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::SiLU;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.loss = LossType::RelativeL2;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.97f;
    cfg.networkCount = 2;
    cfg.seed = 999;

    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    auto& orig = netRes.value();

    // Run a few training steps so master, EMA, encoding params, and Adam moments diverge from init
    std::vector<float> inputs(16 * 7, 0.35f);
    std::vector<float> targets(16 * 3, 1.5f);
    for (int s = 0; s < 5; ++s) {
        orig.trainStep(inputs, targets, 16, 0);
        orig.trainStep(inputs, targets, 16, 1);
    }

    // 1. Serialize to memory & deserialize
    auto bytesRes = serializeNetwork(orig, SaveFlags::FullWithOptim);
    REQUIRE(bytesRes.ok());
    const auto& bytes = bytesRes.value();
    CHECK(bytes.size() > sizeof(CynnlFileHeader));

    auto loadedRes = deserializeNetwork(bytes);
    REQUIRE(loadedRes.ok());
    const auto& loaded = loadedRes.value();

    CHECK(loaded.inputDim() == orig.inputDim());
    CHECK(loaded.encodedDim() == orig.encodedDim());
    CHECK(loaded.outputDim() == orig.outputDim());
    CHECK(loaded.networkCount() == orig.networkCount());
    CHECK(loaded.mlpMasterParams() == orig.mlpMasterParams());
    CHECK(loaded.mlpEmaParams() == orig.mlpEmaParams());
    CHECK(loaded.encMasterParams() == orig.encMasterParams());
    CHECK(loaded.encEmaParams() == orig.encEmaParams());
    CHECK(loaded.mlpOptimStates()[0].step == orig.mlpOptimStates()[0].step);
    CHECK(loaded.mlpOptimStates()[1].m == orig.mlpOptimStates()[1].m);

    // Exact bit-for-bit inference parity
    std::vector<float> outOrig(16 * 3), outLoaded(16 * 3);
    orig.infer(inputs, outOrig, 16, true, CpuPrecisionMode::Fp32, 1);
    loaded.infer(inputs, outLoaded, 16, true, CpuPrecisionMode::Fp32, 1);
    CHECK(outOrig == outLoaded);

    // 2. File save/load round-trip
    const auto tmpPath = std::filesystem::temp_directory_path() / "cynnl_unit_test_roundtrip.cynnl";
    REQUIRE(orig.save(tmpPath, SaveFlags::Default).ok());
    auto fileLoadedRes = CpuNetwork::load(tmpPath);
    std::error_code ec;
    std::filesystem::remove(tmpPath, ec);
    REQUIRE(fileLoadedRes.ok());
    CHECK(fileLoadedRes.value().mlpEmaParams() == orig.mlpEmaParams());

    // 3. FP16-only inference export round-trip
    auto fp16OnlyBytes = serializeNetwork(orig, SaveFlags::Fp16Weights | SaveFlags::EncodingParams);
    REQUIRE(fp16OnlyBytes.ok());
    auto fp16Loaded = deserializeNetwork(fp16OnlyBytes.value());
    REQUIRE(fp16Loaded.ok());
    std::vector<float> outFp16Orig(16 * 3), outFp16Loaded(16 * 3);
    orig.infer(inputs, outFp16Orig, 16, false, CpuPrecisionMode::Fp16Emulated, 0);
    fp16Loaded.value().infer(inputs, outFp16Loaded, 16, false, CpuPrecisionMode::Fp16Emulated, 0);
    for (size_t i = 0; i < outFp16Orig.size(); ++i) {
        CHECK(outFp16Loaded[i] == doctest::Approx(outFp16Orig[i]).epsilon(1e-3));
    }

    // 4. CRC32 corruption detection (header & payload)
    {
        auto corrupted = bytes;
        corrupted[12] ^= 0x01u; // Flip a bit inside header flags
        auto badHdr = deserializeNetwork(corrupted);
        CHECK_FALSE(badHdr.ok());
        CHECK(badHdr.status().code == StatusCode::ChecksumMismatch);
    }
    {
        auto corrupted = bytes;
        corrupted[corrupted.size() - 17] ^= 0x80u; // Flip a bit inside payload
        auto badPayload = deserializeNetwork(corrupted);
        CHECK_FALSE(badPayload.ok());
        CHECK(badPayload.status().code == StatusCode::ChecksumMismatch);
    }
}
