// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Files of the libraries built on CyNNL (v0.4.2): one safe save, one bounded read and one check of
// the sections of a file, so that each format does not need its own copy.

#pragma once

#include "cynnl/core/types.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace cynnl {

// `path` as UTF-8, for messages. Never throws on a name the system code page cannot represent,
// unlike std::filesystem::path::string() on Windows.
[[nodiscard]] std::string pathToUtf8(const std::filesystem::path& path);

// Atomic save: writes a temporary file of its own beside `path` ("<path>.<unique>.tmp"), closes and
// checks it, then renames it over `path` (an existing file is replaced). `path` is never deleted: on
// failure (IoError, OutOfRange when out of memory) the previous file is left untouched and the
// temporary file is removed. Concurrent saves to one path are safe (the last rename wins). On Windows
// a file held by another program is tried again for about half a second before the call fails.
[[nodiscard]] Status writeFileAtomically(const std::filesystem::path& path, std::span<const uint8_t> bytes);

// Reads a whole file. IoError when it cannot be read, OutOfRange beyond maxBytes (checked before any
// allocation).
[[nodiscard]] Result<std::vector<uint8_t>> readWholeFile(const std::filesystem::path& path,
                                                         uint64_t maxBytes = 4ull << 30);

// [offset, offset + size) lies within [0, total). `offset + size > total`, the usual test, accepts a
// size close to 2^64: the sum wraps around.
[[nodiscard]] constexpr bool rangeWithin(uint64_t offset, uint64_t size, uint64_t total) noexcept {
    return offset <= total && size <= total - offset;
}

// The bytes [offset, offset + byteSize) of a file read in memory; InvalidFormat with `name` when they
// are not all there. minOffset: end of the header and of the section table, that no section overlaps.
[[nodiscard]] Result<std::span<const uint8_t>> fileSection(std::span<const uint8_t> file, uint64_t offset,
                                                           uint64_t byteSize, std::string_view name,
                                                           uint64_t minOffset = 0);

// Copies a section that must hold exactly `count` elements of T (InvalidFormat otherwise). A count read
// from the file is safe: it is compared with the size of the section before any allocation, and the
// product cannot wrap around. For a product of counts, use uint64_t factors that were each bounded.
template <typename T>
[[nodiscard]] Status copySection(std::span<const uint8_t> section, uint64_t count, std::vector<T>& out,
                                 std::string_view name) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (count > std::numeric_limits<uint64_t>::max() / sizeof(T) || count * sizeof(T) != section.size()) {
        return Status::error(StatusCode::InvalidFormat, "Unexpected size of section " + std::string(name));
    }
    out.resize(static_cast<size_t>(count));
    if (!section.empty()) {
        std::memcpy(out.data(), section.data(), section.size());
    }
    return Status::success();
}

} // namespace cynnl
