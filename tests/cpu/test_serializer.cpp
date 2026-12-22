// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"

#include "cynnl_file_patch.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

using namespace cynnl;
using namespace cynnl::test;

namespace {

std::filesystem::path testDataDir() {
#ifdef CYNNL_TEST_DATA_DIR
    return std::filesystem::path(CYNNL_TEST_DATA_DIR);
#else
    return std::filesystem::path(__FILE__).parent_path() / "data";
#endif
}

std::vector<uint8_t> readAll(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

template <typename T>
std::vector<T> readPodFile(const std::filesystem::path& p) {
    const auto raw = readAll(p);
    std::vector<T> out(raw.size() / sizeof(T));
    std::memcpy(out.data(), raw.data(), out.size() * sizeof(T));
    return out;
}

// New directory under the system's temporary directory, removed with its content. Its name is its own:
// several test programs may run at the same time.
struct ScratchDir {
    std::filesystem::path path;
    explicit ScratchDir(const std::string& name) {
        std::random_device random;
        do {
            path = std::filesystem::temp_directory_path() / (name + "_" + std::to_string(random()));
        } while (!std::filesystem::create_directory(path));
    }
    ~ScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    [[nodiscard]] size_t entryCount() const {
        size_t n = 0;
        for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator(path)) ++n;
        return n;
    }
};

// Same topology as the checked-in 0.2 fixture (tests/cpu/data/v02_fixture.cynnl).
NetworkConfig fixtureLikeConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(4, 2, 4, 1.6f, 8)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = 16;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::SiLU;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.loss = LossType::RelativeL2;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.97f;
    cfg.networkCount = 2;
    cfg.seed = 999;
    return cfg;
}

std::vector<uint8_t> makeValidImage(SaveFlags flags = SaveFlags::FullWithOptim) {
    auto netRes = CpuNetwork::create(fixtureLikeConfig());
    REQUIRE(netRes.ok());
    std::vector<float> in(8 * 7, 0.4f), tgt(8 * 3, 1.0f);
    (void)netRes.value().trainStep(in, tgt, 8, 1);
    auto bytes = serializeNetwork(netRes.value(), flags);
    REQUIRE(bytes.ok());
    return bytes.value();
}

void expectRejected(std::vector<uint8_t> bytes, const char* what, bool refresh = true) {
    if (refresh) {
        refreshCrcs(bytes);
    }
    auto res = deserializeNetwork(bytes);
    INFO(what << ": " << res.status().message);
    CHECK_FALSE(res.ok());
}

} // namespace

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
    const ScratchDir scratch("cynnl_roundtrip_test");
    const auto tmpPath = scratch.path / "net.cynnl";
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

TEST_CASE("v0.2 fixture (written by the 0.2 serializer) still loads bit-exactly") {
    const auto dir = testDataDir();
    const auto fixture = readAll(dir / "v02_fixture.cynnl");
    REQUIRE(fixture.size() > sizeof(CynnlFileHeader));
    const auto inputs = readPodFile<float>(dir / "v02_fixture_inputs.bin");
    const auto expected = readPodFile<float>(dir / "v02_fixture_outputs_v042.bin");
    const auto expected02 = readPodFile<float>(dir / "v02_fixture_outputs.bin");
    REQUIRE(inputs.size() == 16u * 7u);
    REQUIRE(expected.size() == 16u * 3u);
    REQUIRE(expected02.size() == expected.size());

    auto loadedRes = deserializeNetwork(fixture);
    INFO(loadedRes.status().message);
    REQUIRE(loadedRes.ok());
    const auto& net = loadedRes.value();
    CHECK(checkCompatible(net.config(), fixtureLikeConfig()).ok());

    std::vector<float> out(16 * 3);
    net.infer(inputs, out, 16, true, CpuPrecisionMode::Fp32, 1);
    CHECK(out == expected);
    // 0.4.2 changed the order of the matrix-vector sums: 0.2's own outputs are 1 ulp away at most.
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(std::fabs(out[i] - expected02[i]) <= 1.2e-7f * std::fabs(expected02[i]));
    }

    // The current writer reproduces the 0.2 image byte for byte.
    auto again = serializeNetwork(net, SaveFlags::FullWithOptim);
    REQUIRE(again.ok());
    CHECK(again.value() == fixture);

    // And through the file API.
    auto fileRes = loadNetworkFromFile(dir / "v02_fixture.cynnl");
    REQUIRE(fileRes.ok());
    CHECK(fileRes.value().mlpMasterParams() == net.mlpMasterParams());
}

TEST_CASE("Forged .cynnl files are rejected without crashing") {
    const auto valid = makeValidImage();
    REQUIRE(deserializeNetwork(valid).ok());

    const auto meta = findSection(valid, "META");
    const auto w32 = findSection(valid, "W32M");
    const auto w16 = findSection(valid, "W16I");
    REQUIRE(meta);
    REQUIRE(w32);
    REQUIRE(w16);

    { // offset + byteSize overflows 64 bits
        auto b = valid;
        auto e = readEntry(b, w32->entryIndex);
        e.offset = 0xFFFFFFFFFFFFFFC0ull;
        e.byteSize = 0x80ull;
        writeEntry(b, w32->entryIndex, e);
        expectRejected(b, "overflowing offset");
    }
    { // huge byteSize
        auto b = valid;
        auto e = readEntry(b, w32->entryIndex);
        e.byteSize = 0xFFFFFFFFFFFFFFFFull;
        writeEntry(b, w32->entryIndex, e);
        expectRejected(b, "huge byteSize");
    }
    { // section starting inside the section table
        auto b = valid;
        auto e = readEntry(b, w32->entryIndex);
        e.offset = 64;
        e.byteSize = 32;
        writeEntry(b, w32->entryIndex, e);
        expectRejected(b, "offset inside table");
    }
    { // misaligned offset
        auto b = valid;
        auto e = readEntry(b, w32->entryIndex);
        e.offset += 4;
        e.byteSize -= 4;
        writeEntry(b, w32->entryIndex, e);
        expectRejected(b, "misaligned offset");
    }
    { // overlapping sections
        auto b = valid;
        auto e = readEntry(b, w16->entryIndex);
        e.offset = w32->offset;
        writeEntry(b, w16->entryIndex, e);
        expectRejected(b, "overlapping sections");
    }
    { // duplicate section tag
        auto b = valid;
        auto e = readEntry(b, w16->entryIndex);
        std::memcpy(e.tag, "W32M", 4);
        writeEntry(b, w16->entryIndex, e);
        expectRejected(b, "duplicate tag");
    }
    { // unknown section tag
        auto b = valid;
        auto e = readEntry(b, w16->entryIndex);
        std::memcpy(e.tag, "ZZZZ", 4);
        writeEntry(b, w16->entryIndex, e);
        expectRejected(b, "unknown tag");
    }
    { // truncated META section
        auto b = valid;
        auto e = readEntry(b, meta->entryIndex);
        e.byteSize = 10;
        writeEntry(b, meta->entryIndex, e);
        expectRejected(b, "truncated META");
    }
    { // truncated file
        auto b = valid;
        b.resize(b.size() - 64);
        expectRejected(b, "truncated file (size fixed up)");
        expectRejected(valid.size() > 100 ? std::vector<uint8_t>(valid.begin(), valid.begin() + 100) : valid,
                       "truncated file (no fixup)", false);
    }
    { // huge OPTM count: mSize = 2^62 must not allocate
        auto b = valid;
        patchSection<uint64_t>(b, "OPTM", 20, 1ull << 62);
        expectRejected(b, "huge OPTM count");
    }
    { // OPTM moment size inconsistent with the topology (but within the section)
        auto b = valid;
        patchSection<uint64_t>(b, "OPTM", 28, 0ull);
        expectRejected(b, "OPTM v size mismatch");
    }
    { // inconsistent dimensions: META outputDim
        auto b = valid;
        patchSection<uint32_t>(b, "META", 12, 4u);
        expectRejected(b, "META outputDim");
    }
    { // inconsistent dimensions: MLPC hiddenWidth changes the expected weight count
        auto b = valid;
        patchSection<uint32_t>(b, "MLPC", 0, 32u);
        expectRejected(b, "MLPC hiddenWidth vs W32M size");
    }
    { // W8QT internal layout
        auto b = valid;
        patchSection<uint32_t>(b, "W8QT", 0, 7u);
        expectRejected(b, "W8QT weightsPerNetwork");
    }
    { // missing EPRM (and EEMA), flags consistent with the missing sections
        auto b = valid;
        removeSectionEntry(b, "EPRM");
        removeSectionEntry(b, "EEMA");
        auto h = readHeader(b);
        h.flags &= ~static_cast<uint32_t>(SaveFlags::EncodingParams);
        writeHeader(b, h);
        refreshCrcs(b);
        auto res = deserializeNetwork(b);
        CHECK_FALSE(res.ok());
        CHECK(res.status().message.find("EPRM") != std::string::npos);
    }
    { // header flags disagree with the sections present
        auto b = valid;
        removeSectionEntry(b, "OPTM");
        expectRejected(b, "OPTM flag without section");
        auto h = readHeader(valid);
        auto c = valid;
        h.flags |= 1u << 9;
        writeHeader(c, h);
        expectRejected(c, "unknown flag bit");
    }
    { // bad enums
        auto b = valid;
        patchSection<uint8_t>(b, "MLPC", 12, 42u);
        expectRejected(b, "hidden activation 42");
        auto c = valid;
        patchSection<uint8_t>(c, "META", 24, 99u);
        expectRejected(c, "loss 99");
        auto d = valid;
        patchSection<uint8_t>(d, "ENCD", 0, 77u);
        expectRejected(d, "encoding type 77");
    }
    { // NaN / out-of-range hyperparameters
        auto b = valid;
        patchSection<float>(b, "META", 40, std::numeric_limits<float>::quiet_NaN());
        expectRejected(b, "NaN learningRate");
        auto c = valid;
        patchSection<float>(c, "META", 52, 1.5f);
        expectRejected(c, "beta2 = 1.5");
        auto d = valid;
        patchSection<float>(d, "MLPC", 24, -1.0f);
        expectRejected(d, "softplusBeta < 0");
    }
    { // non-zero reserved bytes / padding
        auto b = valid;
        auto h = readHeader(b);
        h.reserved[3] = 1;
        writeHeader(b, h);
        expectRejected(b, "header reserved");
        auto c = valid;
        patchSection<uint8_t>(c, "META", 73, 1u);
        expectRejected(c, "META padding");
    }
}

TEST_CASE("save rejects flag combinations that cannot be reloaded; save is atomic") {
    auto netRes = CpuNetwork::create(fixtureLikeConfig());
    REQUIRE(netRes.ok());
    const auto& net = netRes.value();

    CHECK_FALSE(serializeNetwork(net, SaveFlags::EncodingParams).ok());
    CHECK_FALSE(serializeNetwork(net, SaveFlags::Fp32Weights).ok()); // grid needs EncodingParams
    CHECK_FALSE(serializeNetwork(net, static_cast<SaveFlags>(1u << 12) | SaveFlags::Default).ok());
    CHECK(serializeNetwork(net, SaveFlags::Fp32Weights | SaveFlags::EncodingParams).ok());

    const ScratchDir scratch("cynnl_atomic_save_test");
    const auto& dir = scratch.path;
    const auto path = dir / "net.cynnl";

    REQUIRE(saveNetworkToFile(net, path).ok());
    REQUIRE(saveNetworkToFile(net, path, SaveFlags::FullWithOptim).ok()); // overwrite existing
    CHECK(scratch.entryCount() == 1u); // no temporary file left
    auto loaded = loadNetworkFromFile(path);
    REQUIRE(loaded.ok());
    CHECK(loaded.value().mlpOptimStates().size() == 2u);

    // Failure leaves no file behind
    const auto badPath = dir / "missing_dir" / "net.cynnl";
    const Status st = saveNetworkToFile(net, badPath);
    CHECK(st.code == StatusCode::IoError);
    CHECK_FALSE(std::filesystem::exists(badPath));

    // Invalid flags do not touch an existing file
    CHECK_FALSE(saveNetworkToFile(net, path, SaveFlags::EncodingParams).ok());
    CHECK(loadNetworkFromFile(path).ok());

    CHECK(loadNetworkFromFile(dir / "does_not_exist.cynnl").status().code == StatusCode::IoError);
}

TEST_CASE("A save that cannot replace its target never deletes it") {
    auto netRes = CpuNetwork::create(fixtureLikeConfig());
    REQUIRE(netRes.ok());
    const auto& net = netRes.value();
    const ScratchDir scratch("cynnl_failed_save_test");
    const auto path = scratch.path / "net.cynnl";

    SUBCASE("the target cannot be replaced: an (empty) directory") {
        std::filesystem::create_directory(path);
        CHECK(saveNetworkToFile(net, path).code == StatusCode::IoError);
        CHECK(std::filesystem::is_directory(path));
        CHECK(scratch.entryCount() == 1u); // no temporary file left
    }
    SUBCASE("another program holds <path>.tmp") {
        // On Windows a std::ifstream shares its file for reading and writing, not for renaming:
        // what an antivirus or a backup does.
        REQUIRE(saveNetworkToFile(net, path).ok());
        const auto tmpPath = scratch.path / "net.cynnl.tmp";
        std::ofstream(tmpPath, std::ios::binary).put('x');
        std::ifstream holder(tmpPath, std::ios::binary);
        REQUIRE(holder.is_open());
        CHECK(saveNetworkToFile(net, path).ok());
        CHECK(loadNetworkFromFile(path).ok());
    }
#ifdef _WIN32
    SUBCASE("another program holds the target (Windows)") {
        REQUIRE(saveNetworkToFile(net, path).ok());
        const auto before = readAll(path);
        std::ifstream holder(path, std::ios::binary);
        REQUIRE(holder.is_open());
        CHECK(saveNetworkToFile(net, path, SaveFlags::FullWithOptim).code == StatusCode::IoError);
        CHECK(readAll(path) == before);
        CHECK(scratch.entryCount() == 1u);

        // Held for a moment only: the save waits for it.
        std::thread release([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            holder.close();
        });
        const Status st = saveNetworkToFile(net, path, SaveFlags::FullWithOptim);
        release.join();
        CHECK(st.ok());
        CHECK(readAll(path).size() > before.size());
        CHECK(scratch.entryCount() == 1u);
    }
#endif
}

TEST_CASE("Concurrent saves to one file do not disturb each other") {
    auto netRes = CpuNetwork::create(fixtureLikeConfig());
    REQUIRE(netRes.ok());
    const auto& net = netRes.value();
    const ScratchDir scratch("cynnl_concurrent_save_test");
    const auto path = scratch.path / "net.cynnl";

    std::atomic<uint32_t> failures{0u};
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < 4u; ++t) {
        threads.emplace_back([&] {
            for (uint32_t i = 0; i < 8u; ++i) {
                if (!saveNetworkToFile(net, path).ok()) ++failures;
            }
        });
    }
    for (auto& t : threads) t.join();
    CHECK(failures.load() == 0u);
    CHECK(loadNetworkFromFile(path).ok());
    CHECK(scratch.entryCount() == 1u);
}

TEST_CASE("Weights that are not finite are refused, with the name of their section") {
    const auto valid = makeValidImage();
    const auto refused = [](const std::vector<uint8_t>& image, const char* tag) {
        CAPTURE(tag);
        const auto res = deserializeNetwork(image);
        CHECK_FALSE(res.ok());
        CHECK(res.status().code == StatusCode::InvalidFormat);
        CHECK(res.status().message.find(tag) != std::string::npos);
    };
    const uint32_t nan32 = 0x7FC00000u, inf32 = 0xFF800000u;
    for (const char* tag : {"W32M", "WEMA", "EPRM", "EEMA"}) {
        const auto section = findSection(valid, tag);
        REQUIRE(section);
        for (const uint32_t bad : {nan32, inf32}) {
            for (const uint64_t at : {uint64_t{0}, section->byteSize - 4u}) {
                auto b = valid;
                std::memcpy(b.data() + section->offset + at, &bad, 4);
                refreshCrcs(b);
                refused(b, tag);
            }
        }
    }
    { // moments: count, step, loss scale, good steps, two sizes, then m
        const auto section = findSection(valid, "OPTM");
        REQUIRE(section);
        for (const uint64_t at : {uint64_t{4 + 8 + 4 + 4 + 8 + 8}, section->byteSize - 4u}) {
            auto b = valid;
            std::memcpy(b.data() + section->offset + at, &inf32, 4);
            refreshCrcs(b);
            refused(b, "OPTM");
        }
    }

    // FP16 weights only count when the file has no FP32 ones; a save is refused like a load.
    auto res = deserializeNetwork(valid);
    REQUIRE(res.ok());
    auto& net = res.value();
    const SaveFlags halfOnly = SaveFlags::Fp16Weights | SaveFlags::EncodingParams;
    net.mlpMasterParams()[3] = 1e6f; // infinite as FP16
    net.syncDerivedWeights();
    auto both = serializeNetwork(net, SaveFlags::Fp32Weights | halfOnly);
    REQUIRE(both.ok());
    auto reloaded = deserializeNetwork(both.value());
    REQUIRE(reloaded.ok());
    CHECK(reloaded.value().mlpMasterParams()[3] == 1e6f);
    const auto half = serializeNetwork(net, halfOnly);
    CHECK_FALSE(half.ok());
    CHECK(half.status().message.find("W16I") != std::string::npos);
    {
        net.mlpMasterParams()[3] = 0.5f;
        net.syncDerivedWeights();
        auto image = serializeNetwork(net, halfOnly);
        REQUIRE(image.ok());
        const auto section = findSection(image.value(), "W16I");
        REQUIRE(section);
        const uint16_t inf16 = 0x7C00u;
        std::memcpy(image.value().data() + section->offset + 2u, &inf16, 2);
        refreshCrcs(image.value());
        refused(image.value(), "W16I");
    }

    // A network that diverged does not replace the last good file.
    const ScratchDir scratch("cynnl_diverged_save_test");
    const auto path = scratch.path / "net.cynnl";
    REQUIRE(net.save(path, SaveFlags::Default).ok());
    net.mlpMasterParams()[0] = std::numeric_limits<float>::quiet_NaN();
    const Status st = net.save(path, SaveFlags::Default);
    CHECK_FALSE(st.ok());
    CHECK(st.message.find("W32M") != std::string::npos);
    CHECK(loadNetworkFromFile(path).ok());
}
