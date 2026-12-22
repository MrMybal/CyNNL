// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/file_io.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <new>
#include <random>
#include <system_error>
#include <thread>

namespace cynnl {

namespace {

// Temporary file of a save: removed unless the save completed (path cleared).
struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

// "<target>.<random>-<n>.tmp", beside the target so that the final rename stays on one volume. The
// random part separates processes, the counter separates the saves of this process.
std::filesystem::path uniqueTempPath(const std::filesystem::path& target) {
    static std::atomic<uint32_t> counter{0u};
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), ".%08x-%x.tmp", static_cast<unsigned>(std::random_device{}()),
                  static_cast<unsigned>(counter.fetch_add(1u, std::memory_order_relaxed)));
    std::filesystem::path tmp = target;
    tmp += suffix;
    return tmp;
}

// Moves `from` over `to` in one step: rename() on POSIX, MoveFileExW(MOVEFILE_REPLACE_EXISTING) on
// Windows. `to` holds the old or the new content at any time; it is never deleted.
std::error_code replaceFile(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::error_code ec;
    std::filesystem::rename(from, to, ec);
#ifdef _WIN32
    // An antivirus, an indexer, a reader or another save may hold one of the two files for a
    // moment, which Windows refuses to rename: try again for about half a second.
    for (uint32_t delayMs = 1u; ec && delayMs <= 256u; delayMs *= 2u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delayMs));
        std::filesystem::rename(from, to, ec);
    }
#endif
    return ec;
}

} // namespace

std::string pathToUtf8(const std::filesystem::path& path) {
    try {
        const std::u8string text = path.u8string();
        return std::string(text.begin(), text.end());
    } catch (...) { // unpaired surrogates in a Windows name
        return "<unprintable path>";
    }
}

Status writeFileAtomically(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
    try {
        TempFile tmp;
        {
            const std::filesystem::path tmpPath = uniqueTempPath(path);
            std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                return Status::error(StatusCode::IoError, "Failed to open file for writing: " + pathToUtf8(tmpPath));
            }
            tmp.path = tmpPath;
            if (!bytes.empty()) {
                ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            }
            ofs.flush();
            ofs.close();
            if (ofs.fail()) {
                return Status::error(StatusCode::IoError, "Failed to write file: " + pathToUtf8(tmpPath));
            }
        }
        if (const std::error_code ec = replaceFile(tmp.path, path); ec) {
            return Status::error(StatusCode::IoError,
                                 "Failed to move file into place: " + pathToUtf8(path) + " (" + ec.message() + ")");
        }
        tmp.path.clear();
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfRange, "Out of memory while saving a file");
    } catch (const std::exception& e) {
        return Status::error(StatusCode::IoError, std::string("Failed to save file: ") + e.what());
    }
    return Status::success();
}

Result<std::vector<uint8_t>> readWholeFile(const std::filesystem::path& path, uint64_t maxBytes) {
    try {
        std::error_code ec;
        const uintmax_t size = std::filesystem::file_size(path, ec);
        if (ec) {
            return Status::error(StatusCode::IoError, "Failed to open file: " + pathToUtf8(path));
        }
        if (size > maxBytes) {
            return Status::error(StatusCode::OutOfRange, "File larger than " + std::to_string(maxBytes) +
                                                             " bytes: " + pathToUtf8(path));
        }
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            return Status::error(StatusCode::IoError, "Failed to open file: " + pathToUtf8(path));
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(size));
        if (!bytes.empty() && !ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) {
            return Status::error(StatusCode::IoError, "Failed to read file: " + pathToUtf8(path));
        }
        return bytes;
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfRange, "Out of memory while reading a file");
    } catch (const std::exception& e) {
        return Status::error(StatusCode::IoError, std::string("Failed to read file: ") + e.what());
    }
}

Result<std::span<const uint8_t>> fileSection(std::span<const uint8_t> file, uint64_t offset, uint64_t byteSize,
                                             std::string_view name, uint64_t minOffset) {
    if (!rangeWithin(offset, byteSize, file.size())) {
        return Status::error(StatusCode::InvalidFormat, "Section out of bounds: " + std::string(name));
    }
    if (offset < minOffset) {
        return Status::error(StatusCode::InvalidFormat,
                             "Section overlaps the header or section table: " + std::string(name));
    }
    return file.subspan(static_cast<size_t>(offset), static_cast<size_t>(byteSize));
}

} // namespace cynnl
