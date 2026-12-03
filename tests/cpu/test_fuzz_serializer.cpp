// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Deterministic fuzzing of deserializeNetwork(): random bytes, truncations and random bit
// flips / field overwrites of a valid image (with all CRCs recomputed so parsing goes deep).
// The parser must never crash, hang or allocate unbounded memory; when it accepts an image the
// resulting network must be usable.

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"

#include "cynnl_file_patch.hpp"

#include <cmath>
#include <vector>

using namespace cynnl;
using namespace cynnl::test;

namespace {

std::vector<uint8_t> makeFuzzSeedImage(OptimizerType opt, SaveFlags flags) {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(6, {
        {0, EncodingConfig::makeHashGrid3D(3, 2, 4, 1.5f, 6)},
        {3, EncodingConfig::makeSphericalHarmonics(2, true)}
    }, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 1;
    cfg.mlp.outputDim = 2;
    cfg.networkCount = 2;
    cfg.optimizer.type = opt;
    auto netRes = CpuNetwork::create(cfg);
    REQUIRE(netRes.ok());
    std::vector<float> in(4 * 6, 0.3f), tgt(4 * 2, 0.7f);
    (void)netRes.value().trainStep(in, tgt, 4, 0);
    auto bytes = serializeNetwork(netRes.value(), flags);
    REQUIRE(bytes.ok());
    return bytes.value();
}

// Byte ranges worth targeting: header, section table and the structured sections.
std::vector<std::pair<uint64_t, uint64_t>> interestingRanges(const std::vector<uint8_t>& b) {
    std::vector<std::pair<uint64_t, uint64_t>> r;
    r.emplace_back(0, sizeof(CynnlFileHeader));
    const auto h = readHeader(b);
    r.emplace_back(sizeof(CynnlFileHeader), static_cast<uint64_t>(h.sectionCount) * sizeof(CynnlSectionEntry));
    for (const char* tag : {"META", "ENCD", "MLPC", "W8QT", "OPTM"}) {
        if (auto s = findSection(b, tag)) {
            r.emplace_back(s->offset, std::min<uint64_t>(s->byteSize, 64));
        }
    }
    return r;
}

} // namespace

TEST_CASE("Fuzz: deserializeNetwork survives random, truncated and bit-flipped images") {
    const std::vector<std::vector<uint8_t>> seeds = {
        makeFuzzSeedImage(OptimizerType::Adam, SaveFlags::FullWithOptim),
        makeFuzzSeedImage(OptimizerType::SGD, SaveFlags::FullWithOptim),
        makeFuzzSeedImage(OptimizerType::Adam, SaveFlags::Fp16Weights | SaveFlags::EncodingParams),
    };
    for (const auto& s : seeds) {
        REQUIRE(deserializeNetwork(s).ok());
    }

    Rng rng(0xC0FFEEull);
    constexpr uint32_t kIterations = 3000;
    uint32_t accepted = 0;
    uint32_t rejected = 0;

    for (uint32_t it = 0; it < kIterations; ++it) {
        const auto& seed = seeds[it % seeds.size()];
        std::vector<uint8_t> b;
        const uint32_t mode = rng.nextU32() % 6u;

        switch (mode) {
        case 0: { // pure random bytes (sometimes with a valid magic prefix)
            b.resize(rng.nextU32() % 2048u);
            for (auto& x : b) x = static_cast<uint8_t>(rng.nextU32());
            if (b.size() >= 8 && (rng.nextU32() & 1u)) {
                std::memcpy(b.data(), seed.data(), 8);
            }
            break;
        }
        case 1: { // truncation, optionally with header size/CRCs fixed up
            b.assign(seed.begin(), seed.begin() + (rng.nextU32() % seed.size()));
            if (rng.nextU32() & 1u) refreshCrcs(b);
            break;
        }
        case 2: { // random bit flips anywhere, CRCs recomputed
            b = seed;
            const uint32_t flips = 1u + rng.nextU32() % 8u;
            for (uint32_t f = 0; f < flips; ++f) {
                const size_t pos = rng.nextU32() % b.size();
                b[pos] ^= static_cast<uint8_t>(1u << (rng.nextU32() % 8u));
            }
            refreshCrcs(b, rng.nextU32() % 4u != 0u);
            break;
        }
        case 3: { // targeted bit flips in header / table / structured sections
            b = seed;
            const auto ranges = interestingRanges(b);
            const uint32_t flips = 1u + rng.nextU32() % 3u;
            for (uint32_t f = 0; f < flips; ++f) {
                const auto& [off, len] = ranges[rng.nextU32() % ranges.size()];
                if (len == 0) continue;
                const size_t pos = static_cast<size_t>(off + rng.nextU32() % len);
                if (pos < b.size()) b[pos] ^= static_cast<uint8_t>(1u << (rng.nextU32() % 8u));
            }
            refreshCrcs(b);
            break;
        }
        case 4: { // overwrite a 32-bit field in a structured section with an extreme value
            b = seed;
            const auto ranges = interestingRanges(b);
            const auto& [off, len] = ranges[rng.nextU32() % ranges.size()];
            if (len >= 4) {
                const size_t pos = static_cast<size_t>(off + (rng.nextU32() % (len - 3)));
                const uint32_t extremes[] = {0u, 1u, 0xFFFFFFFFu, 0x80000000u, 0x7F800000u /* +inf */,
                                             0x7FC00000u /* NaN */, 4096u, 65536u, rng.nextU32()};
                const uint32_t v = extremes[rng.nextU32() % (sizeof(extremes) / sizeof(extremes[0]))];
                if (pos + 4 <= b.size()) std::memcpy(b.data() + pos, &v, 4);
            }
            refreshCrcs(b);
            break;
        }
        default: { // grow / shrink the file and fix the header so the size check passes
            b = seed;
            if (rng.nextU32() & 1u) {
                b.resize(b.size() + 64u * (1u + rng.nextU32() % 4u), 0u);
            } else {
                b.resize(b.size() - std::min<size_t>(b.size(), 64u * (1u + rng.nextU32() % 4u)));
            }
            refreshCrcs(b);
            break;
        }
        }

        auto res = deserializeNetwork(b);
        if (res.ok()) {
            ++accepted;
            // An accepted image must yield a usable network.
            const auto& net = res.value();
            std::vector<float> in(2u * net.inputDim(), 0.25f);
            std::vector<float> out(2u * net.outputDim(), 0.0f);
            net.infer(in, out, 2, true, CpuPrecisionMode::Fp32, net.networkCount() - 1u);
        } else {
            ++rejected;
            CHECK_FALSE(res.status().message.empty());
        }
    }

    INFO("accepted=" << accepted << " rejected=" << rejected);
    CHECK(accepted + rejected == kIterations);
    CHECK(rejected > kIterations / 2u);
}
