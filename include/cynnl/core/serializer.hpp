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

// ---------------------------------------------------------------------------
// .cynnl binary format
//
//  * All integers and floats are stored little-endian (the implementation requires a
//    little-endian host; this is enforced with a static_assert).
//  * Layout: 64-byte header, section table (sectionCount x 32 bytes), then 64-byte aligned,
//    non-overlapping section payloads. Every section, the header and the whole payload are
//    protected by CRC32 (IEEE 802.3).
//  * formatVersion is a single number: readers require strict equality.
//  * Readers reject: unknown or duplicate section tags, sections out of bounds / overlapping /
//    misaligned / inside the table, non-zero reserved bytes, header flags that disagree with
//    the sections present, invalid configurations (see validateNetworkConfig), parameter
//    sections whose size does not match the topology, and a missing EPRM section when the
//    encoding has trainable parameters.
//  * NaN and infinities are refused too, with the name of the section, in the weights (FP32, EMA,
//    encoding; FP16 when the file has no FP32 weights) and in the optimizer state. Saving refuses
//    them as well (InvalidArgument): a diverged network never replaces the last good file.
//
// For in-memory use (network hand-off between threads, GPU readback, undo stacks) prefer
// serializeNetwork() / deserializeNetwork(): they never touch the filesystem.
// ---------------------------------------------------------------------------
constexpr uint32_t kCynnlFormatVersion = 1u;
constexpr uint64_t kCynnlSectionAlignment = 64ull;
constexpr uint64_t kCynnlMaxFileSize = 4ull << 30; // loadNetworkFromFile refuses larger files (4 GiB)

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

// Serializes to a .cynnl byte image. Rejects flag combinations that could not be reloaded:
// unknown bits, neither Fp32Weights nor Fp16Weights, or no EncodingParams while the encoding
// has trainable parameters.
[[nodiscard]] Result<std::vector<uint8_t>> serializeNetwork(
    const CpuNetwork& network, SaveFlags flags = SaveFlags::Default);

// Parses and validates a .cynnl byte image. Never throws; all bounds are checked before
// any allocation (allocation size is bounded by the input size).
[[nodiscard]] Result<CpuNetwork> deserializeNetwork(std::span<const uint8_t> bytes);

// Atomic save: writes a temporary file of its own beside `path` ("<path>.<unique>.tmp"), closes
// and checks the stream, then renames it over `path` (an existing file is replaced). `path` is
// never deleted: on failure the previous file is left untouched and the temporary file is removed.
// Concurrent saves to one path are safe (the last rename wins). On Windows a file held by another
// program is tried again for about half a second before the call returns IoError.
[[nodiscard]] Status saveNetworkToFile(const CpuNetwork& network,
                                       const std::filesystem::path& path,
                                       SaveFlags flags = SaveFlags::Default);

// Reads the whole file (at most kCynnlMaxFileSize bytes) and calls deserializeNetwork().
[[nodiscard]] Result<CpuNetwork> loadNetworkFromFile(const std::filesystem::path& path);

} // namespace cynnl
