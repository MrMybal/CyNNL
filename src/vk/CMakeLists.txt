include(SlangCompile)
cynnl_resolve_slangc()

# Internal kernels may import helpers from shaders/kernels (CyNNL's public dir is always added).
set(CYNNL_SLANG_INCLUDE_DIRS "${PROJECT_SOURCE_DIR}/shaders/kernels")
# CYNNL_WARNINGS_AS_ERRORS also makes slangc warnings (e.g. E41012) fatal for CyNNL's shaders.
set(CYNNL_SLANG_WARNINGS_AS_ERRORS ${CYNNL_WARNINGS_AS_ERRORS})

set(CYNNL_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${CYNNL_SHADER_GEN_DIR}")

# CYNNL_PUBLIC_SLANG_DEPS (every module of shaders/public, cynnl_coopvec included) comes from the
# top-level CMakeLists.txt; it is also a property of cynnl_core / cynnl_vk.
set(CYNNL_COOPVEC_SLANG_DEPS ${CYNNL_PUBLIC_SLANG_DEPS})

# ---------------------------------------------------------------------------
# SPIR-V profile & capabilities (slangc 2026.23)
# ---------------------------------------------------------------------------
# Every kernel targets Vulkan 1.3 (SPIR-V <= 1.6). Pass the capabilities below so slangc never has
# to upgrade the profile implicitly (warning E41012, fatal with CYNNL_WARNINGS_AS_ERRORS):
#
#   public module / function                      profile     -capability
#   cynnl (common, encodings, FP16 MLP inline)    spirv_1_5   (none)
#   cynnl :: cynnlMlpEvalDp4a (dot4add_i8packed)  spirv_1_6   sm_6_4
#   cynnl_coopvec                                 spirv_1_6   spvCooperativeVectorNV
#   (internal) CoopMat kernels                    spirv_1_6   spvCooperativeMatrixKHR
#   (internal) WaveActiveSum in CoopMat bwd dX    spirv_1_6   spvGroupNonUniformArithmetic
#   (internal) CYNNL_USE_HW_FLOAT_ATOMIC=1        spirv_1_6   spvAtomicFloat32AddEXT
#
# sm_6_4 is the capability Slang's core module attaches to dot4add_i8packed; on SPIR-V it only
# emits OpSDot with DotProduct + DotProductInput4x8BitPacked (SPV_KHR_integer_dot_product, core in
# Vulkan 1.3 / SPIR-V 1.6). Declaring it leaves the SPIR-V unchanged and silences E41012.
# The device side matching each capability: shaderIntegerDotProduct (DP4a),
# VK_NV_cooperative_vector, VK_KHR_cooperative_matrix, subgroup arithmetic
# (VK_SUBGROUP_FEATURE_ARITHMETIC_BIT), shaderBufferFloat32AtomicAdd.

# ---------------------------------------------------------------------------
# Compute programs -> SPIR-V (one list: programs.inc)
# ---------------------------------------------------------------------------
# CYNNL_EMBED_SPIRV=ON (default): the SPIR-V is embedded in cynnl_vk (generated <name>_spv.hpp
# headers, CYNNL_EMBEDDED_SPIRV=1). OFF: cynnl_vk carries none and the host gives the programs at
# run time (ExternalVkContext::shaderSource); the SPIR-V files are still built, in
# ${CYNNL_SPIRV_OUTPUT_DIR}, for the host to load (SpirvLibrary::loadDirectory).
option(CYNNL_EMBED_SPIRV "Embed the SPIR-V of CyNNL's compute programs in cynnl_vk" ON)
set(CYNNL_SPIRV_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv" CACHE PATH
    "Directory of the compiled SPIR-V programs (<name>.spv)")
file(MAKE_DIRECTORY "${CYNNL_SPIRV_OUTPUT_DIR}")

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/programs.inc" _cynnl_program_lines REGEX "^CYNNL_PROGRAM[(]")
set(CYNNL_GENERATED_SHADER_HEADERS "")
set(CYNNL_SPIRV_FILES "")
set(CYNNL_PROGRAM_NAMES "")
set(_cynnl_builtin_includes "")
set(_cynnl_builtin_entries "")
foreach(_line IN LISTS _cynnl_program_lines)
    if(NOT _line MATCHES "^CYNNL_PROGRAM[(]([a-z0-9_]+), \"([^\"]+)\", \"([^\"]+)\", \"([^\"]+)\", \"([^\"]*)\", \"([^\"]*)\"[)]$")
        message(FATAL_ERROR "CyNNL: malformed line in programs.inc: ${_line}")
    endif()
    set(_name "${CMAKE_MATCH_1}")
    set(_src "${CMAKE_MATCH_2}")
    set(_entry "${CMAKE_MATCH_3}")
    set(_profile "${CMAKE_MATCH_4}")
    separate_arguments(_caps UNIX_COMMAND "${CMAKE_MATCH_5}")
    separate_arguments(_defs UNIX_COMMAND "${CMAKE_MATCH_6}")
    set(_extra "")
    if(_caps)
        set(_extra CAPABILITIES ${_caps})
    endif()
    if(_defs)
        list(APPEND _extra DEFINES ${_defs})
    endif()
    cynnl_add_slang_shader(
        NAME ${_name}
        SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/${_src}"
        ENTRY ${_entry}
        STAGE compute
        PROFILE ${_profile}
        ${_extra}
        OUTPUT_DIR "${CYNNL_SPIRV_OUTPUT_DIR}"
        OUTPUT_HEADER "${CYNNL_SHADER_GEN_DIR}/${_name}_spv.hpp"
        DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
    )
    list(APPEND CYNNL_SPIRV_FILES "${CYNNL_SPIRV_OUTPUT_DIR}/${_name}.spv")
    list(APPEND CYNNL_PROGRAM_NAMES ${_name})
    list(APPEND CYNNL_GENERATED_SHADER_HEADERS "${CYNNL_SHADER_GEN_DIR}/${_name}_spv.hpp")
    # snake_case -> PascalCase (the symbol cynnl_add_slang_shader gives the embedded array)
    string(REPLACE "_" ";" _parts "${_name}")
    set(_sym "")
    foreach(_p IN LISTS _parts)
        string(SUBSTRING "${_p}" 0 1 _first)
        string(SUBSTRING "${_p}" 1 -1 _rest)
        string(TOUPPER "${_first}" _first)
        string(APPEND _sym "${_first}${_rest}")
    endforeach()
    string(APPEND _cynnl_builtin_includes "#include \"${_name}_spv.hpp\"\n")
    string(APPEND _cynnl_builtin_entries "    {\"${_name}\", shaders::get${_sym}Spv()},\n")
endforeach()
list(LENGTH CYNNL_PROGRAM_NAMES _cynnl_program_count)
message(STATUS "CyNNL: ${_cynnl_program_count} compute programs (embedded SPIR-V: ${CYNNL_EMBED_SPIRV})")

# Table of the embedded programs, read by builtin_spirv.cpp when CYNNL_EMBEDDED_SPIRV=1.
file(CONFIGURE OUTPUT "${CYNNL_SHADER_GEN_DIR}/cynnl_builtin_spirv.hpp" CONTENT
"// Generated by src/vk/CMakeLists.txt from programs.inc -- DO NOT EDIT
#pragma once
${_cynnl_builtin_includes}
namespace cynnl::vk::detail {
struct BuiltinSpirv { const char* name; std::span<const std::uint32_t> words; };
inline constexpr BuiltinSpirv kBuiltinSpirv[] = {
${_cynnl_builtin_entries}};
} // namespace cynnl::vk::detail
" @ONLY)

# Every SPIR-V file, built even when nothing embeds it.
add_custom_target(cynnl_spirv ALL DEPENDS ${CYNNL_SPIRV_FILES})

set(_cynnl_vk_embedded_sources "")
if(CYNNL_EMBED_SPIRV)
    set(_cynnl_vk_embedded_sources ${CYNNL_GENERATED_SHADER_HEADERS})
endif()

add_library(cynnl_vk STATIC
    context.cpp
    shader_source.cpp
    buffer.cpp
    profiler.cpp
    compute_kernel.cpp
    submit.cpp
    staging.cpp
    allocator.cpp
    network_vk.cpp
    inline_eval.cpp
    gather_kernel.cpp
    ${_cynnl_vk_embedded_sources}
)
add_dependencies(cynnl_vk cynnl_spirv)
target_compile_definitions(cynnl_vk PRIVATE CYNNL_EMBEDDED_SPIRV=$<BOOL:${CYNNL_EMBED_SPIRV}>)
add_library(cynnl::vk ALIAS cynnl_vk)

target_include_directories(cynnl_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CYNNL_SHADER_GEN_DIR}"
)

target_link_libraries(cynnl_vk
    PUBLIC
        cynnl::core
        cynnl::volk
)
target_compile_features(cynnl_vk PUBLIC cxx_std_20)
set_target_properties(cynnl_vk PROPERTIES EXPORT_NAME vk DEBUG_POSTFIX d)

set_target_properties(cynnl_vk PROPERTIES
    CYNNL_PUBLIC_SLANG_DIR "${CYNNL_PUBLIC_SLANG_DIR}"
    CYNNL_PUBLIC_SLANG_DEPS "${CYNNL_PUBLIC_SLANG_DEPS}"
    CYNNL_SLANGC "${CYNNL_SLANGC}"
    CYNNL_SLANG_VERSION "${CYNNL_SLANG_VERSION}"
)

cynnl_configure_target(cynnl_vk)

# Optional headless host (owns VkInstance/VkDevice) for tests, tools, benchmarks and consumer CI.
add_library(cynnl_vk_headless STATIC headless_host.cpp)
add_library(cynnl::vk_headless ALIAS cynnl_vk_headless)
target_link_libraries(cynnl_vk_headless PUBLIC cynnl::vk)
cynnl_configure_target(cynnl_vk_headless)
