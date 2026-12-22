# Smoke test of CyNNL as a dependency (used by CI, not part of the CyNNL build).
#
#   find_package mode (default):
#     cmake -S tests/package_consumer -B build-consumer -DCMAKE_PREFIX_PATH=<cynnl install prefix>
#   add_subdirectory mode:
#     cmake -S tests/package_consumer -B build-consumer -DCYNNL_CONSUMER_USE_SUBDIRECTORY=ON
#   cmake/ImportCyNNL.cmake, as two libraries of one build use it:
#     cmake -S tests/package_consumer -B build-consumer -DCYNNL_CONSUMER_USE_IMPORT=ON
#
# All link cynnl::core (and cynnl::vk when available) and compile a Slang shader doing
# `import cynnl;` with cynnl_add_slang_shader().
cmake_minimum_required(VERSION 3.23)

project(CyNNLPackageConsumer LANGUAGES C CXX)

option(CYNNL_CONSUMER_USE_SUBDIRECTORY "Consume CyNNL with add_subdirectory() instead of find_package()" OFF)
option(CYNNL_CONSUMER_USE_IMPORT "Consume CyNNL with cynnl_import() instead of find_package()" OFF)
option(CYNNL_CONSUMER_VULKAN "cynnl_import() mode: ask for cynnl::vk" OFF)
set(CYNNL_CONSUMER_CYNNL_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH
    "CyNNL source tree for the add_subdirectory() and cynnl_import() modes")

if(CYNNL_CONSUMER_USE_IMPORT)
    include("${CYNNL_CONSUMER_CYNNL_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
    cynnl_import(FOR LibraryA VERSION 0.4.2 VULKAN ${CYNNL_CONSUMER_VULKAN} DOCTEST ON)
    # A second library of the same build: CyNNL is there already, nothing is added twice
    include("${CYNNL_CONSUMER_CYNNL_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
    cynnl_import(FOR LibraryB VERSION 0.4.0 DOCTEST ON)
    if(NOT TARGET doctest::doctest)
        message(FATAL_ERROR "Consumer: cynnl_import(DOCTEST ON) did not provide doctest::doctest")
    endif()
elseif(CYNNL_CONSUMER_USE_SUBDIRECTORY)
    add_subdirectory("${CYNNL_CONSUMER_CYNNL_SOURCE_DIR}" cynnl)
else()
    find_package(CyNNL 0.4 REQUIRED COMPONENTS core)
    message(STATUS "Consumer: found CyNNL ${CyNNL_VERSION} (Vulkan: ${CYNNL_VULKAN_ENABLED})")
    cynnl_import(FOR Consumer VERSION 0.4.2) # comes with the package: only checks here
endif()

add_executable(cynnl_consumer main.cpp)
target_compile_features(cynnl_consumer PRIVATE cxx_std_20)
target_link_libraries(cynnl_consumer PRIVATE cynnl::core)
if(TARGET cynnl::vk)
    target_link_libraries(cynnl_consumer PRIVATE cynnl::vk)
    target_compile_definitions(cynnl_consumer PRIVATE CYNNL_CONSUMER_HAS_VK=1)
endif()

# Works with CPU-only CyNNL packages too: the public Slang modules are always installed.
cynnl_add_slang_shader(
    NAME consumer_eval
    SOURCE shaders/consumer_eval.slang
    ENTRY mainConsumerEval
    PROFILE spirv_1_5
    INCLUDE_DIRS shaders/modules
    OUTPUT_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/consumer_eval_spv.hpp"
    NAMESPACE consumer::spv
    SYMBOL ConsumerEval
    TARGET cynnl_consumer
)

get_target_property(_consumer_slang_dir cynnl::core CYNNL_PUBLIC_SLANG_DIR)
get_target_property(_consumer_slang_deps cynnl::core CYNNL_PUBLIC_SLANG_DEPS)
if(NOT EXISTS "${_consumer_slang_dir}/cynnl.slang" OR NOT _consumer_slang_deps)
    message(FATAL_ERROR "Consumer: CYNNL_PUBLIC_SLANG_DIR / CYNNL_PUBLIC_SLANG_DEPS properties are not set")
endif()

enable_testing()
add_test(NAME cynnl_consumer COMMAND cynnl_consumer)
