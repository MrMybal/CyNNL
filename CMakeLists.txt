cmake_minimum_required(VERSION 3.23)

project(CyNNL
    VERSION 0.4.2
    DESCRIPTION "Cy NeuralNetworkLibrary - Cross-vendor real-time neural rendering library (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options (tests & benchmarks default ON only when CyNNL is the top-level project)
# ---------------------------------------------------------------------------
option(CYNNL_ENABLE_VULKAN       "Build Vulkan 1.3 + Slang runtime (cynnl_vk)"             ON)
option(CYNNL_BUILD_TESTS         "Build unit and parity tests"                              ${PROJECT_IS_TOP_LEVEL})
option(CYNNL_BUILD_BENCHMARKS    "Build Vulkan benchmarks (requires Vulkan)"                ${PROJECT_IS_TOP_LEVEL})
option(CYNNL_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors on CyNNL targets (/WX, -Werror)" OFF)
option(CYNNL_INSTALL             "Generate install rules and the CyNNL CMake package"       ${PROJECT_IS_TOP_LEVEL})

# Cyngine build conditions (docs/BuildManifest.md). The engine compiles CyNNL's sources itself;
# these options reproduce its compiler options and its four build tiers in a standalone build.
option(CYNNL_CYNGINE_STRICT "Compile CyNNL targets with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CYNNL_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping (implies CYNNL_CYNGINE_STRICT)")
set_property(CACHE CYNNL_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)
if(NOT CYNNL_CYNGINE_TIER STREQUAL "")
    if(NOT CYNNL_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CYNNL_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CYNNL_CYNGINE_TIER}')")
    endif()
    if(NOT PROJECT_IS_TOP_LEVEL)
        message(FATAL_ERROR "CYNNL_CYNGINE_TIER is for a standalone CyNNL build only")
    endif()
    set(CYNNL_CYNGINE_STRICT ON)
    # The tier alone decides optimisation and NDEBUG, whatever CMAKE_BUILD_TYPE says.
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_C_FLAGS_${_cfg} "")
        set(CMAKE_CXX_FLAGS_${_cfg} "")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "")
    endforeach()
endif()
if(CYNNL_CYNGINE_STRICT)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "CYNNL_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
    endif()
    set(CYNNL_WARNINGS_AS_ERRORS ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

set(CYNNL_SANITIZE "" CACHE STRING
    "Sanitizers for CyNNL targets and tests on GCC/Clang: empty, 'address;undefined' or 'thread'")
set_property(CACHE CYNNL_SANITIZE PROPERTY STRINGS "" "address;undefined" "address" "undefined" "thread")

set(CYNNL_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing CyNNL public inline Slang modules (import cynnl;)")

# Global language settings only when CyNNL drives the build; as a subproject the
# C++20 requirement is carried by target_compile_features() on each target.
if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Deps)

# cynnl_add_slang_shader() & co. are global functions: also usable by an add_subdirectory()
# consumer (slangc is only resolved on first use).
include(SlangCompile)

# Public Slang modules (import cynnl; / import cynnl_coopvec;): exported as the cache variables
# CYNNL_PUBLIC_SLANG_DIR / CYNNL_PUBLIC_SLANG_DEPS, as global properties of the same names, as
# properties of cynnl_core / cynnl_vk, and (as a subproject) to the parent scope.
file(GLOB CYNNL_PUBLIC_SLANG_DEPS CONFIGURE_DEPENDS "${CYNNL_PUBLIC_SLANG_DIR}/*.slang")
list(SORT CYNNL_PUBLIC_SLANG_DEPS)
set(CYNNL_PUBLIC_SLANG_DEPS "${CYNNL_PUBLIC_SLANG_DEPS}" CACHE INTERNAL "CyNNL public Slang modules")
set_property(GLOBAL PROPERTY CYNNL_PUBLIC_SLANG_DIR "${CYNNL_PUBLIC_SLANG_DIR}")
set_property(GLOBAL PROPERTY CYNNL_PUBLIC_SLANG_DEPS "${CYNNL_PUBLIC_SLANG_DEPS}")
if(NOT PROJECT_IS_TOP_LEVEL)
    set(CYNNL_PUBLIC_SLANG_DIR "${CYNNL_PUBLIC_SLANG_DIR}" PARENT_SCOPE)
    set(CYNNL_PUBLIC_SLANG_DEPS "${CYNNL_PUBLIC_SLANG_DEPS}" PARENT_SCOPE)
endif()

# ---------------------------------------------------------------------------
# Sanitizers (GCC/Clang only)
# ---------------------------------------------------------------------------
set(_cynnl_sanitize_flags "")
if(CYNNL_SANITIZE)
    if(MSVC)
        message(WARNING "CyNNL: CYNNL_SANITIZE='${CYNNL_SANITIZE}' is only supported with GCC/Clang; ignored.")
    else()
        string(REPLACE ";" "," _cynnl_sanitize_list "${CYNNL_SANITIZE}")
        set(_cynnl_sanitize_flags -fsanitize=${_cynnl_sanitize_list} -fno-omit-frame-pointer)
        if("undefined" IN_LIST CYNNL_SANITIZE)
            list(APPEND _cynnl_sanitize_flags -fno-sanitize-recover=undefined)
        endif()
        message(STATUS "CyNNL: sanitizers enabled: ${_cynnl_sanitize_list}")
    endif()
endif()

# ---------------------------------------------------------------------------
# Warning / optimization flags helper (everything PRIVATE: nothing leaks to consumers)
# ---------------------------------------------------------------------------
# Tier of a Cyngine build (CYNNL_CYNGINE_TIER): optimisation, NDEBUG and the engine's definitions.
# Applied to every target CyNNL compiles, third-party code included (volk).
function(cynnl_apply_cyngine_tier target_name)
    if(CYNNL_CYNGINE_TIER STREQUAL "")
        return()
    endif()
    string(TOUPPER "${CYNNL_CYNGINE_TIER}" _tier)
    target_compile_definitions(${target_name} PRIVATE CYNGINE_BUILD_${_tier}=1)
    if(CYNNL_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=1)
    else()
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=0 NDEBUG)
    endif()
    if(CYNNL_CYNGINE_TIER STREQUAL "Debug")
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/Od,-O0>)
    elseif(CYNNL_CYNGINE_TIER STREQUAL "Shipping")
        # ThinLTO: the archiver must be llvm-lib / llvm-ar (the Cyngine toolchain file sets them).
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/clang:-O3,-O3> -flto=thin)
        if(NOT MSVC)
            target_link_options(${target_name} PRIVATE -flto=thin)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
    endif()
endfunction()

# Options of a Cyngine build that are not warnings (C runtime, floating point, debug info):
# applied to CyNNL's targets and to the third-party code it compiles.
function(cynnl_apply_cyngine_strict target_name)
    if(NOT CYNNL_CYNGINE_STRICT)
        return()
    endif()
    if(MSVC)
        # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
        target_compile_options(${target_name} PRIVATE /utf-8 /Zi /clang:-ffp-contract=off /clang:-fno-fast-math
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
        target_compile_definitions(${target_name} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
        set_target_properties(${target_name} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
        target_link_options(${target_name} PRIVATE /DEBUG)
    else()
        target_compile_options(${target_name} PRIVATE -g -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math)
        target_link_options(${target_name} PRIVATE -fuse-ld=lld)
        # Cyngine links libstdc++ statically into the executable (not with the sanitizers).
        get_target_property(_type ${target_name} TYPE)
        if(_type STREQUAL "EXECUTABLE" AND NOT CYNNL_SANITIZE)
            target_link_options(${target_name} PRIVATE -static-libstdc++ -static-libgcc)
        endif()
    endif()
    cynnl_apply_cyngine_tier(${target_name})
endfunction()

function(cynnl_configure_target target_name)
    cynnl_apply_cyngine_strict(${target_name})
    # The bits of the CPU reference: no a * b + c contracted into an FMA. GCC does it by default on
    # ARM64 (and on x64 with -mfma); MSVC only with /fp:contract or /fp:fast.
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND NOT CYNNL_CYNGINE_STRICT)
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/clang:-ffp-contract=off,-ffp-contract=off>)
    endif()
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNNL_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        # -Wno-missing-field-initializers: the Vulkan idiom `VkFooInfo info{VK_STRUCTURE_TYPE_FOO_INFO};`
        # deliberately value-initializes the remaining members.
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNNL_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
            # GCC >= 12 emits false positives from libstdc++ inlining at -O2/-O3 (std::vector copy
            # assignment, memcpy guarded by a size check): keep them visible, but not fatal.
            if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
                target_compile_options(${target_name} PRIVATE
                    -Wno-error=stringop-overflow -Wno-error=array-bounds -Wno-error=stringop-overread)
            endif()
        endif()
    endif()
    if(_cynnl_sanitize_flags)
        target_compile_options(${target_name} PRIVATE ${_cynnl_sanitize_flags})
        target_link_options(${target_name} PRIVATE ${_cynnl_sanitize_flags})
    endif()
endfunction()

if(TARGET cynnl_volk AND CYNNL_VOLK_PROVIDER STREQUAL "bundled")
    cynnl_apply_cyngine_strict(cynnl_volk)
endif()

# ---------------------------------------------------------------------------
# Target: cynnl_core (100% C++20, zero Vulkan dependency)
# ---------------------------------------------------------------------------
add_library(cynnl_core STATIC
    src/core/fp16.cpp
    src/core/host_allocator.cpp
    src/core/config.cpp
    src/core/encoding_analytic.cpp
    src/core/encoding_grid.cpp
    src/core/mlp.cpp
    src/core/loss.cpp
    src/core/optimizer.cpp
    src/core/network.cpp
    src/core/serializer.cpp
    src/core/file_io.cpp
    src/core/grad_check.cpp
    src/core/thread_pool.cpp
)
add_library(cynnl::core ALIAS cynnl_core)

# Generated <cynnl/version.hpp> (CYNNL_VERSION_* macros + cynnl::kVersion* constants)
set(CYNNL_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynnl/version.hpp.in "${CYNNL_GENERATED_INCLUDE_DIR}/cynnl/version.hpp" @ONLY)

target_include_directories(cynnl_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNNL_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynnl_core PUBLIC cxx_std_20)
set_target_properties(cynnl_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)

find_package(Threads REQUIRED)
target_link_libraries(cynnl_core PUBLIC Threads::Threads)
set_target_properties(cynnl_core PROPERTIES
    CYNNL_VERSION "${PROJECT_VERSION}" # read by cynnl_import()
    CYNNL_PUBLIC_SLANG_DIR "${CYNNL_PUBLIC_SLANG_DIR}"
    CYNNL_PUBLIC_SLANG_DEPS "${CYNNL_PUBLIC_SLANG_DEPS}"
)
cynnl_configure_target(cynnl_core)

# ---------------------------------------------------------------------------
# Target: cynnl_vk (Phase 2 & 3 - optional when CYNNL_ENABLE_VULKAN=ON)
# ---------------------------------------------------------------------------
if(CYNNL_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYNNL_BUILD_TESTS)
    enable_testing()

    add_executable(cynnl-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_encodings_grad.cpp
        tests/cpu/test_activations_loss_grad.cpp
        tests/cpu/test_mlp_grad.cpp
        tests/cpu/test_convergence_2d_3d.cpp
        tests/cpu/test_qat_ema.cpp
        tests/cpu/test_serializer.cpp
        tests/cpu/test_file_io.cpp
        tests/cpu/test_periodic_grid.cpp
        tests/cpu/test_types.cpp
        tests/cpu/test_config_validation.cpp
        tests/cpu/test_fuzz_serializer.cpp
        tests/cpu/test_nonfinite_inputs.cpp
        tests/cpu/test_grad_extra.cpp
        tests/cpu/test_thread_pool.cpp
        tests/cpu/test_infer_workspace.cpp
        tests/cpu/test_train_step.cpp
        tests/cpu/test_parallel_grads.cpp
        tests/cpu/test_checked_api.cpp
        tests/cpu/test_parity_tolerance.cpp
        tests/cpu/test_reference_bits.cpp
        tests/cpu/test_executor.cpp
        tests/cpu/test_host_allocator.cpp
    )
    # TSan supplies its own global new/delete definitions. Keep allocation-counting
    # instrumentation in the other configurations so TSan retains its interceptors.
    # alloc_counter_new_delete.cpp replaces the global operator new / delete; a host that replaces
    # them itself implements alloc_counter.hpp instead (docs/BuildManifest.md).
    if(NOT "thread" IN_LIST CYNNL_SANITIZE)
        target_sources(cynnl-tests-cpu PRIVATE tests/cpu/test_alloc_count.cpp tests/cpu/alloc_counter_new_delete.cpp)
    endif()
    target_link_libraries(cynnl-tests-cpu PRIVATE cynnl::core doctest::doctest)
    target_compile_definitions(cynnl-tests-cpu PRIVATE CYNNL_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu/data")
    cynnl_configure_target(cynnl-tests-cpu)
    add_test(NAME cynnl-tests-cpu COMMAND cynnl-tests-cpu)

    if(CYNNL_ENABLE_VULKAN AND TARGET cynnl::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks (Phase 3)
# ---------------------------------------------------------------------------
if(CYNNL_BUILD_BENCHMARKS AND CYNNL_ENABLE_VULKAN AND TARGET cynnl::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / export: find_package(CyNNL 0.4) -> cynnl::core, cynnl::vk
# ---------------------------------------------------------------------------
# Layout (relative to CMAKE_INSTALL_PREFIX):
#   include/cynnl/...                   public headers + generated version.hpp
#   include/cynnl/third_party/          bundled Vulkan headers + volk.h (Vulkan builds)
#   lib/                                cynnl_core, cynnl_vk, cynnl_volk (Debug: *d)
#   lib/cmake/CyNNL/                    CyNNLConfig*.cmake, CyNNLTargets*.cmake,
#                                       SlangCompile.cmake, EmbedSpv.cmake, ImportCyNNL.cmake
#   share/cynnl/slang/                  public Slang modules (CYNNL_PUBLIC_SLANG_DIR)
if(CYNNL_INSTALL)
    include(CMakePackageConfigHelpers)

    set(CYNNL_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNNL" CACHE STRING
        "Install directory of the CyNNL CMake package (relative to CMAKE_INSTALL_PREFIX)")
    set(CYNNL_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynnl/slang" CACHE STRING
        "Install directory of the public Slang modules (relative to CMAKE_INSTALL_PREFIX)")

    set(_cynnl_install_targets cynnl_core)
    set(_cynnl_cfg_vulkan FALSE)
    if(TARGET cynnl_vk)
        set(_cynnl_cfg_vulkan TRUE)
        list(APPEND _cynnl_install_targets cynnl_vk cynnl_volk cynnl_vulkan_headers)
    endif()

    install(TARGETS ${_cynnl_install_targets}
        EXPORT CyNNLTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )

    set(_cynnl_header_excludes "")
    if(NOT _cynnl_cfg_vulkan)
        set(_cynnl_header_excludes PATTERN "vk*" EXCLUDE)
    endif()
    install(DIRECTORY include/cynnl
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h"
        ${_cynnl_header_excludes}
    )
    install(FILES "${CYNNL_GENERATED_INCLUDE_DIR}/cynnl/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynnl")

    if(_cynnl_cfg_vulkan AND CYNNL_VULKAN_HEADERS_PROVIDER STREQUAL "bundled")
        install(DIRECTORY "${CYNNL_VULKAN_HEADERS_INCLUDE_DIR}/vulkan" "${CYNNL_VULKAN_HEADERS_INCLUDE_DIR}/vk_video"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynnl/third_party"
            FILES_MATCHING PATTERN "*.h")
        install(FILES "${CYNNL_VULKAN_HEADERS_LICENSE}"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/cynnl/licenses" RENAME Vulkan-Headers-LICENSE.md)
    endif()
    if(_cynnl_cfg_vulkan AND CYNNL_VOLK_PROVIDER STREQUAL "bundled")
        install(FILES "${CYNNL_VOLK_SOURCE_DIR}/volk.h"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynnl/third_party")
        install(FILES "${CYNNL_VOLK_SOURCE_DIR}/LICENSE.md"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/cynnl/licenses" RENAME volk-LICENSE.md)
    endif()
    install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/cynnl/licenses" RENAME CyNNL-LICENSE)

    install(DIRECTORY "${CYNNL_PUBLIC_SLANG_DIR}/"
        DESTINATION "${CYNNL_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang")

    install(EXPORT CyNNLTargets
        NAMESPACE cynnl::
        FILE CyNNLTargets.cmake
        DESTINATION "${CYNNL_INSTALL_CMAKEDIR}"
    )

    configure_package_config_file(cmake/CyNNLConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNNLConfig.cmake"
        INSTALL_DESTINATION "${CYNNL_INSTALL_CMAKEDIR}"
        PATH_VARS CYNNL_INSTALL_SLANGDIR
    )
    # 0.x: only the same minor release is API compatible.
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNNLConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${PROJECT_BINARY_DIR}/CyNNLConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNNLConfigVersion.cmake"
        cmake/SlangCompile.cmake
        cmake/EmbedSpv.cmake
        cmake/ImportCyNNL.cmake
        DESTINATION "${CYNNL_INSTALL_CMAKEDIR}"
    )
endif()
