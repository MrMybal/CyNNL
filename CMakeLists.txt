cmake_minimum_required(VERSION 3.22)

project(CyNNL
    VERSION 0.2.0
    DESCRIPTION "Cy NeuralNetworkLibrary - Cross-vendor real-time neural rendering library (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options (tests & benchmarks default ON only when CyNNL is the top-level project)
# ---------------------------------------------------------------------------
set(_cynnl_is_top_level OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_cynnl_is_top_level ON)
endif()

option(CYNNL_ENABLE_VULKAN    "Build Vulkan 1.3 + Slang runtime (cynnl_vk)" ON)
option(CYNNL_BUILD_TESTS      "Build unit and parity tests"                 ${_cynnl_is_top_level})
option(CYNNL_BUILD_BENCHMARKS "Build Vulkan benchmarks (requires Vulkan)"   ${_cynnl_is_top_level})

set(CYNNL_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing CyNNL public inline Slang modules (import cynnl;)")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FetchDeps)

# ---------------------------------------------------------------------------
# Warning / optimization flags helper
# ---------------------------------------------------------------------------
function(cynnl_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /MP)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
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
    src/core/thread_pool.cpp
)
add_library(cynnl::core ALIAS cynnl_core)

target_include_directories(cynnl_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

find_package(Threads REQUIRED)
target_link_libraries(cynnl_core PUBLIC Threads::Threads)
set_target_properties(cynnl_core PROPERTIES CYNNL_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public")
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
        tests/cpu/test_types.cpp
        tests/cpu/test_config_validation.cpp
        tests/cpu/test_fuzz_serializer.cpp
        tests/cpu/test_nonfinite_inputs.cpp
        tests/cpu/test_grad_extra.cpp
        tests/cpu/test_thread_pool.cpp
        tests/cpu/test_infer_workspace.cpp
        tests/cpu/test_alloc_count.cpp
        tests/cpu/test_train_step.cpp
        tests/cpu/test_parallel_grads.cpp
        tests/cpu/test_checked_api.cpp
        tests/cpu/test_parity_tolerance.cpp
    )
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
