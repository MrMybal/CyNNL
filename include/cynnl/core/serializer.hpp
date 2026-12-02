// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/network.hpp"
#include "cynnl/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynnl {

constexpr uint32_t kCynnlFormatVersion = 1u;
constexpr uint64_t kCynnlSectionAlignment = 64ull;

struct CynnlFileHeader {
    char magic[8];           // "CYNNL\0\r\n"
    uint32_t formatVersion;  // 1
    uint32_t flags;          // SaveFlags bitmask
    uint32_t sectionCount;
    uint32_t headerSize;     // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;   // CRC32 over bytes [headerSize .. totalFileSize)
    uint32_t headerCrc32;    // CRC32 over bytes [0 .. 36)
    uint8_t reserved[24];
};
static_assert(sizeof(CynnlFileHeader) == 64, "CynnlFileHeader must be 64 bytes");

struct CynnlSectionEntry {
    char tag[4];             // FourCC: META, ENCD, MLPC, W32M, W16I, W8QT, WEMA, EPRM, EEMA, OPTM
    uint32_t flags;
    uint64_t offset;         // 64-byte aligned offset from start of file
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CynnlSectionEntry) == 32, "CynnlSectionEntry must be 32 bytes");

[[nodiscard]] Result<std::vector<uint8_t>> serializeNetwork(
    const CpuNetwork& network, SaveFlags flags = SaveFlags::Default);

[[nodiscard]] Result<CpuNetwork> deserializeNetwork(std::span<const uint8_t> bytes);

[[nodiscard]] Status saveNetworkToFile(const CpuNetwork& network,
                                       const std::filesystem::path& path,
                                       SaveFlags flags = SaveFlags::Default);

[[nodiscard]] Result<CpuNetwork> loadNetworkFromFile(const std::filesystem::path& path);

} // namespace cynnl
