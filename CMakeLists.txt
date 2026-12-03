cmake_minimum_required(VERSION 3.23)

project(CyNNL
    VERSION 0.2.0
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
include(FetchDeps)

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
function(cynnl_configure_target target_name)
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
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
        if(CYNNL_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
    if(_cynnl_sanitize_flags)
        target_compile_options(${target_name} PRIVATE ${_cynnl_sanitize_flags})
        target_link_options(${target_name} PRIVATE ${_cynnl_sanitize_flags})
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cynnl_core (100% C++20, zero Vulkan dependency)
# ---------------------------------------------------------------------------
add_library(cynnl_core STATIC
    src/core/fp16.cpp
    src/core/config.cpp
    src/core/encoding_analytic.cpp
    src/core/encoding_grid.cpp
    src/core/mlp.cpp
    src/core/loss.cpp
    src/core/optimizer.cpp
    src/core/network.cpp
    src/core/serializer.cpp
    src/core/grad_check.cpp
)
add_library(cynnl::core ALIAS cynnl_core)

target_include_directories(cynnl_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_features(cynnl_core PUBLIC cxx_std_20)

find_package(Threads REQUIRED)
target_link_libraries(cynnl_core PUBLIC Threads::Threads)
set_target_properties(cynnl_core PROPERTIES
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
    )
    target_link_libraries(cynnl-tests-cpu PRIVATE cynnl::core doctest::doctest)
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
