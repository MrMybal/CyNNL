# Copyright (c) 2026 CyNNL Contributors
# SPDX-License-Identifier: MIT
#
# The one import of CyNNL for the libraries built on it (v0.4.2), instead of a copy in each.
#
#   # <library>/CMakeLists.txt
#   set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL source tree")
#   include("${CYNNL_DIR}/cmake/ImportCyNNL.cmake")
#   cynnl_import(FOR CyNSM VERSION 0.4.2 VULKAN ${CYNSM_ENABLE_VULKAN} DOCTEST ${CYNSM_BUILD_TESTS})
#
# or, with an installed CyNNL, find_package(CyNNL 0.4.2 CONFIG REQUIRED), which includes this file:
# cynnl_import() then only checks what is there. Either way the caller gets cynnl::core, cynnl::vk and
# cynnl::vk_headless (Vulkan; the last one from sources only) and cynnl_add_slang_shader().
#
#   FOR <name>       name of the caller, for messages (required)
#   VERSION <x.y.z>  oldest CyNNL accepted
#   VULKAN <bool>    the caller needs cynnl::vk
#   DOCTEST <bool>   also provide doctest::doctest, from CyNNL's third_party (sources) or find_package
#
# Several libraries of one build may call it: CyNNL is added once, by the first one that asks. A later
# one that needs Vulkan while CyNNL was added without it gets an error: let the application call
# cynnl_import(FOR <app> VULKAN ON) first.
include_guard(GLOBAL)

get_filename_component(_cynnl_import_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set_property(GLOBAL PROPERTY CYNNL_IMPORT_ROOT "${_cynnl_import_root}")
unset(_cynnl_import_root)

function(cynnl_import)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "FOR;VERSION;VULKAN;DOCTEST" "")
    if(NOT ARG_FOR)
        message(FATAL_ERROR "cynnl_import: FOR <name of the calling library> is required")
    endif()
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "${ARG_FOR}: cynnl_import: unknown arguments: ${ARG_UNPARSED_ARGUMENTS}")
    endif()
    get_property(_root GLOBAL PROPERTY CYNNL_IMPORT_ROOT)

    if(NOT TARGET cynnl::core)
        if(NOT EXISTS "${_root}/CMakeLists.txt" OR NOT EXISTS "${_root}/include/cynnl/core/types.hpp")
            message(FATAL_ERROR "${ARG_FOR}: no CyNNL sources in '${_root}' and no cynnl::core target. "
                                "Set CYNNL_DIR to a CyNNL source tree, or use find_package(CyNNL).")
        endif()
        # Normal variables: they reach CyNNL's option() calls (policy CMP0077) and change neither the
        # cache nor the options of the caller.
        if(ARG_VULKAN)
            set(CYNNL_ENABLE_VULKAN ON)
        else()
            set(CYNNL_ENABLE_VULKAN OFF)
        endif()
        set(CYNNL_BUILD_TESTS OFF)
        set(CYNNL_BUILD_BENCHMARKS OFF)
        set(CYNNL_INSTALL OFF)
        add_subdirectory("${_root}" "${CMAKE_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
        set(_origin "sources in ${_root}")
    else()
        set(_origin "already in this build")
    endif()

    get_target_property(_version cynnl::core CYNNL_VERSION)
    if(NOT _version)
        set(_version "0.4.1 or older")
        set(_comparable 0.4.1)
    else()
        set(_comparable ${_version})
    endif()
    if(ARG_VERSION AND _comparable VERSION_LESS ARG_VERSION)
        message(FATAL_ERROR "${ARG_FOR}: CyNNL >= ${ARG_VERSION} is required, found ${_version} (${_origin}).")
    endif()
    if(ARG_VULKAN AND NOT TARGET cynnl::vk)
        message(FATAL_ERROR "${ARG_FOR}: needs cynnl::vk, but CyNNL (${_origin}) has no Vulkan support. "
                            "Call cynnl_import(... VULKAN ON) before the first library that uses CyNNL.")
    endif()
    message(STATUS "${ARG_FOR}: using CyNNL ${_version} (${_origin})")

    if(ARG_DOCTEST AND NOT TARGET doctest::doctest)
        find_package(doctest CONFIG QUIET GLOBAL)
        if(NOT TARGET doctest::doctest)
            if(NOT EXISTS "${_root}/third_party/doctest/doctest.h")
                message(FATAL_ERROR "${ARG_FOR}: doctest not found (neither a package nor CyNNL sources).")
            endif()
            add_library(cynnl_import_doctest INTERFACE)
            target_include_directories(cynnl_import_doctest SYSTEM INTERFACE "${_root}/third_party")
            add_library(doctest::doctest ALIAS cynnl_import_doctest)
        endif()
    endif()
endfunction()
