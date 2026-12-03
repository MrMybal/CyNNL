// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Test helpers to forge .cynnl images: locate sections, patch fields and recompute every
// CRC so the parser goes past the checksum checks.

#pragma once

#include "cynnl/core/serializer.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace cynnl::test {

struct SectionRef {
    size_t entryIndex = 0;
    uint64_t offset = 0;
    uint64_t byteSize = 0;
};

inline CynnlFileHeader readHeader(const std::vector<uint8_t>& b) {
    CynnlFileHeader h{};
    if (b.size() >= sizeof(h)) {
        std::memcpy(&h, b.data(), sizeof(h));
    }
    return h;
}

inline void writeHeader(std::vector<uint8_t>& b, const CynnlFileHeader& h) {
    if (b.size() >= sizeof(h)) {
        std::memcpy(b.data(), &h, sizeof(h));
    }
}

inline size_t entryCountInBounds(const std::vector<uint8_t>& b) {
    if (b.size() < sizeof(CynnlFileHeader)) {
        return 0;
    }
    const auto h = readHeader(b);
    const size_t maxEntries = (b.size() - sizeof(CynnlFileHeader)) / sizeof(CynnlSectionEntry);
    return std::min<size_t>(h.sectionCount, maxEntries);
}

inline CynnlSectionEntry readEntry(const std::vector<uint8_t>& b, size_t i) {
    CynnlSectionEntry e{};
    std::memcpy(&e, b.data() + sizeof(CynnlFileHeader) + i * sizeof(CynnlSectionEntry), sizeof(e));
    return e;
}

inline void writeEntry(std::vector<uint8_t>& b, size_t i, const CynnlSectionEntry& e) {
    std::memcpy(b.data() + sizeof(CynnlFileHeader) + i * sizeof(CynnlSectionEntry), &e, sizeof(e));
}

inline std::optional<SectionRef> findSection(const std::vector<uint8_t>& b, const char* tag) {
    const size_t n = entryCountInBounds(b);
    for (size_t i = 0; i < n; ++i) {
        const auto e = readEntry(b, i);
        if (std::memcmp(e.tag, tag, 4) == 0) {
            return SectionRef{i, e.offset, e.byteSize};
        }
    }
    return std::nullopt;
}

// Recomputes section CRCs (for in-bounds sections), the payload CRC and the header CRC.
// totalFileSize is set to the buffer size when `fixSize` is true.
inline void refreshCrcs(std::vector<uint8_t>& b, bool fixSize = true) {
    if (b.size() < sizeof(CynnlFileHeader)) {
        return;
    }
    const size_t n = entryCountInBounds(b);
    for (size_t i = 0; i < n; ++i) {
        auto e = readEntry(b, i);
        if (e.offset <= b.size() && e.byteSize <= b.size() - e.offset) {
            e.crc32 = crc32(std::span<const uint8_t>(b.data() + e.offset, static_cast<size_t>(e.byteSize)));
            writeEntry(b, i, e);
        }
    }
    auto h = readHeader(b);
    if (fixSize) {
        h.totalFileSize = b.size();
    }
    h.payloadCrc32 = crc32(std::span<const uint8_t>(b).subspan(sizeof(CynnlFileHeader)));
    std::memcpy(b.data(), &h, sizeof(h));
    h.headerCrc32 = crc32(std::span<const uint8_t>(b.data(), offsetof(CynnlFileHeader, headerCrc32)));
    writeHeader(b, h);
}

template <typename T>
inline void patchSection(std::vector<uint8_t>& b, const char* tag, size_t byteOffset, T value) {
    const auto ref = findSection(b, tag);
    if (ref && byteOffset + sizeof(T) <= ref->byteSize) {
        std::memcpy(b.data() + ref->offset + byteOffset, &value, sizeof(T));
    }
}

// Removes a section entry from the table (its payload bytes stay in place as an unused gap).
inline void removeSectionEntry(std::vector<uint8_t>& b, const char* tag) {
    const auto ref = findSection(b, tag);
    if (!ref) {
        return;
    }
    auto h = readHeader(b);
    for (size_t i = ref->entryIndex; i + 1 < h.sectionCount; ++i) {
        writeEntry(b, i, readEntry(b, i + 1));
    }
    writeEntry(b, h.sectionCount - 1u, CynnlSectionEntry{});
    h.sectionCount -= 1u;
    writeHeader(b, h);
}

} // namespace cynnl::test
