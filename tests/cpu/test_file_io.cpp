// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Files shared with the libraries built on CyNNL (cynnl/core/file_io.hpp). The save itself is also
// covered through saveNetworkToFile() in test_serializer.cpp (blocked target, concurrent saves).

#include <doctest/doctest.h>

#include "cynnl/core/file_io.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <system_error>
#include <vector>

using namespace cynnl;

namespace {

struct ScratchDir {
    std::filesystem::path path;
    ScratchDir() {
        std::random_device random;
        do {
            path = std::filesystem::temp_directory_path() / ("cynnl_file_io_" + std::to_string(random()));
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

} // namespace

TEST_CASE("writeFileAtomically and readWholeFile: round trip, replacement, limits, errors") {
    const ScratchDir scratch;
    // A name outside the system code page of Windows
    const std::filesystem::path file = scratch.path / std::filesystem::path(u8"mod\u00E8le \u6A21.bin");
    const std::vector<uint8_t> first = {1, 2, 3, 0, 255}, second(100000, 7), none;

    REQUIRE(writeFileAtomically(file, first).ok());
    auto read = readWholeFile(file);
    REQUIRE(read.ok());
    CHECK(read.value() == first);

    REQUIRE(writeFileAtomically(file, second).ok());
    read = readWholeFile(file, second.size());
    REQUIRE(read.ok());
    CHECK(read.value() == second);
    CHECK(readWholeFile(file, second.size() - 1u).status().code == StatusCode::OutOfRange);

    REQUIRE(writeFileAtomically(file, none).ok());
    read = readWholeFile(file);
    REQUIRE(read.ok());
    CHECK(read.value().empty());
    CHECK(scratch.entryCount() == 1u); // no temporary file left

    CHECK(readWholeFile(scratch.path / "missing").status().code == StatusCode::IoError);
    CHECK(writeFileAtomically(scratch.path / "missing" / "file", first).code == StatusCode::IoError);

    // A target that cannot be replaced (a directory that is not empty) is left as it is
    const auto blocked = scratch.path / "blocked";
    std::filesystem::create_directory(blocked);
    REQUIRE(writeFileAtomically(blocked / "kept", first).ok());
    CHECK(writeFileAtomically(blocked, second).code == StatusCode::IoError);
    read = readWholeFile(blocked / "kept");
    REQUIRE(read.ok());
    CHECK(read.value() == first);
    CHECK(scratch.entryCount() == 2u);

    CHECK(pathToUtf8(std::filesystem::path(u8"\u00E9t\u00E9")) == "\xC3\xA9t\xC3\xA9");
}

TEST_CASE("fileSection and copySection refuse sizes that wrap around") {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    CHECK(rangeWithin(0, 0, 0));
    CHECK(rangeWithin(60, 4, 64));
    CHECK(rangeWithin(64, 0, 64));
    CHECK_FALSE(rangeWithin(60, 5, 64));
    CHECK_FALSE(rangeWithin(65, 0, 64));
    CHECK_FALSE(rangeWithin(32, kMax - 31u, 64)); // 32 + size == 0 modulo 2^64
    CHECK_FALSE(rangeWithin(kMax, 2, 64));

    std::vector<uint8_t> file(64);
    for (size_t i = 0; i < file.size(); ++i) file[i] = static_cast<uint8_t>(i);
    auto section = fileSection(file, 32, 16, "DATA", 32);
    REQUIRE(section.ok());
    CHECK(section.value().size() == 16u);
    CHECK(section.value().front() == 32u);
    for (const auto& bad : {fileSection(file, 32, kMax - 31u, "DATA"), fileSection(file, kMax, 1, "DATA"),
                            fileSection(file, 56, 9, "DATA"), fileSection(file, 16, 8, "DATA", 32)}) {
        CHECK(bad.status().code == StatusCode::InvalidFormat);
        CHECK(bad.status().message.find("DATA") != std::string::npos);
    }

    std::vector<uint32_t> values;
    REQUIRE(copySection(section.value(), 4, values, "DATA").ok());
    REQUIRE(values.size() == 4u);
    CHECK(values[0] == 0x23222120u);
    // 2^62 + 4 elements of 4 bytes: the product is 16 modulo 2^64
    CHECK(copySection(section.value(), (1ull << 62) + 4ull, values, "DATA").code == StatusCode::InvalidFormat);
    CHECK(copySection(section.value(), 3, values, "DATA").code == StatusCode::InvalidFormat);
    REQUIRE(copySection(std::span<const uint8_t>{}, 0, values, "DATA").ok());
    CHECK(values.empty());
}
