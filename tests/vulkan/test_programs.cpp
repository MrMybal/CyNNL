// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Where the Vulkan suites find their SPIR-V and caches (vk_test_harness.hpp, "Test programs and
// files"). CyNNL's build compiles the test programs into CYNNL_TEST_PROGRAMS_DIR and its own
// programs into CYNNL_TEST_SPIRV_DIR (tests/vulkan/CMakeLists.txt). A host with its own shader
// build replaces this file and keeps the three functions.

#include "vk_test_harness.hpp"

#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#ifndef CYNNL_TEST_PROGRAMS_DIR
#define CYNNL_TEST_PROGRAMS_DIR ""
#endif
#ifndef CYNNL_TEST_SPIRV_DIR
#define CYNNL_TEST_SPIRV_DIR ""
#endif

namespace cynnl::vk::test {

namespace {

std::vector<uint32_t> readSpirvFile(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || bytes % 4 != 0) return {};
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4u);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(words.data()), bytes)) return {};
    if (words[0] != 0x07230203u) return {}; // SPIR-V magic number
    return words;
}

} // namespace

std::span<const uint32_t> testSpirv(std::string_view name) noexcept {
    // Kept until the end of the run: the suites hold the spans in kernels they create.
    static std::mutex mutex;
    static std::map<std::string, std::vector<uint32_t>, std::less<>> programs;
    try {
        const std::lock_guard<std::mutex> lock(mutex);
        auto it = programs.find(name);
        if (it == programs.end()) {
            const std::filesystem::path file =
                std::filesystem::path(CYNNL_TEST_PROGRAMS_DIR) / (std::string(name) + ".spv");
            std::vector<uint32_t> words = readSpirvFile(file);
            if (words.empty()) {
                std::fprintf(stderr, "[cynnl-tests] test program missing or not SPIR-V: %s\n",
                             file.string().c_str());
            }
            it = programs.emplace(std::string(name), std::move(words)).first;
        }
        return {it->second.data(), it->second.size()};
    } catch (...) {
        return {};
    }
}

std::filesystem::path librarySpirvDirectory() {
    return std::filesystem::path(CYNNL_TEST_SPIRV_DIR);
}

std::filesystem::path testPipelineCacheFile() {
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    return ec ? std::filesystem::path{} : dir / "cynnl-tests-vulkan-pipelines.cache";
}

} // namespace cynnl::vk::test
