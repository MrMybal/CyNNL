// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

// Where cynnl_vk's compute programs come from (v0.4).
//
// CyNNL compiles every program to SPIR-V at build time (slangc, src/vk/programs.inc) and never
// compiles a shader at run time. By default the SPIR-V is embedded in the library. A host that
// compiles the programs itself (an engine with its own shader build), or that ships them as files,
// gives them to CyNNL through an IShaderBinarySource set in ExternalVkContext::shaderSource:
//
//     cynnl::vk::SpirvLibrary spirv;
//     if (auto n = spirv.loadDirectory("Shaders/CyNNL", /*requireAll=*/true); !n.ok()) { ... }
//     cynnl::vk::ExternalVkContext ext{...};
//     ext.shaderSource = &spirv;          // must outlive every CyNNL object of this context
//
// A program the source does not have falls back to the embedded one; built without embedded
// SPIR-V (CYNNL_EMBED_SPIRV=OFF, CYNNL_EMBEDDED_SPIRV=0), a missing required program makes
// VkNetwork::create fail, and a missing optional one (DP4a, CoopMat, CoopVec) disables that path.
//
// A library built on CyNNL uses the same types for its own programs (v0.4.2): it describes them in a
// table of SpirvProgramInfo and builds its SpirvLibrary with it, instead of a copy of this file:
//
//     std::span<const cynnl::vk::SpirvProgramInfo> mylib::vk::spirvPrograms() noexcept;
//     cynnl::vk::SpirvLibrary spirv(mylib::vk::spirvPrograms());

#pragma once

#include "cynnl/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cynnl::vk {

// One compute program (for CyNNL, one line of src/vk/programs.inc). Strings are static.
struct SpirvProgramInfo {
    const char* name;         // <name>.spv, key of IShaderBinarySource::spirv()
    const char* source;       // file in shaders/kernels/
    const char* entryPoint;   // compute entry point
    const char* profile;      // slangc -profile
    const char* capabilities; // slangc -capability, space separated ("" = none)
    const char* defines;      // slangc -D, space separated ("" = none)
};

// Every program cynnl_vk may load, in the order of programs.inc.
[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;
// Same, in the table of another library (v0.4.2).
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::span<const SpirvProgramInfo> programs,
                                                       std::string_view name) noexcept;

// True when this build of cynnl_vk embeds the SPIR-V of every program.
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

// Checks a SPIR-V module: non-empty, magic number, header present.
[[nodiscard]] Status validateSpirv(std::span<const uint32_t> words, std::string_view what = {});

class IShaderBinarySource {
public:
    virtual ~IShaderBinarySource() = default;
    // The SPIR-V words of program `name` (spirvPrograms()), or an empty span to use the embedded
    // one. The words must stay valid as long as the source. Called from the thread that creates a
    // CyNNL object (VkNetwork, GatherKernel), possibly from several threads at once.
    [[nodiscard]] virtual std::span<const uint32_t> spirv(std::string_view name) const = 0;
};

// An IShaderBinarySource that owns copies of the programs it is given (memory or files).
class SpirvLibrary final : public IShaderBinarySource {
public:
    // CyNNL's programs.
    SpirvLibrary();
    // The programs of another library (v0.4.2). The table must outlive this object (static).
    explicit SpirvLibrary(std::span<const SpirvProgramInfo> programs);
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    // Copies a program (replaces one of the same name). The name must be one of programs().
    Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of programs(); returns how many were
    // read. requireAll: a missing file is an error (nothing is kept from this call then).
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    // The table this library was built with (v0.4.2).
    [[nodiscard]] std::span<const SpirvProgramInfo> programs() const noexcept { return table_; }
    [[nodiscard]] uint32_t size() const noexcept; // programs held
    void clear() noexcept;

private:
    struct Impl;
    [[nodiscard]] Impl& storage();
    std::span<const SpirvProgramInfo> table_;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynnl::vk
