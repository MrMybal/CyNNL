# Third-party dependencies of CyNNL (third_party/README.md).
#
# Every dependency is in third_party/, with its licence: configuring CyNNL downloads nothing.
# None of them is add_subdirectory()'d: CyNNL wraps their headers (and volk.c) in its own targets,
# which avoids target-name collisions with a parent project that already defines doctest /
# Vulkan::Headers / volk, and keeps the install/export set self-contained.
#
# A host replaces them with its own copies:
#   - a Vulkan::Headers target, or a volk::volk / volk target, defined before CyNNL is configured
#     is used as it is (Cyngine: the renderer's headers and volk);
#   - CYNNL_USE_SYSTEM_VULKAN_HEADERS / CYNNL_USE_SYSTEM_VOLK: find_package() them;
#   - CYNNL_VULKAN_HEADERS_DIR / CYNNL_VOLK_DIR / CYNNL_DOCTEST_DIR: other directories with the
#     same layout as third_party/<name>.
#
# Targets provided:
#   doctest::doctest         (tests only; reused if the parent already defines it)
#   cynnl_vulkan_headers     (exported as cynnl::vulkan_headers)
#   cynnl_volk / cynnl::volk (exported as cynnl::volk; static volk loader, VK_NO_PROTOTYPES)
#
# Variables set for the install rules:
#   CYNNL_VULKAN_HEADERS_PROVIDER  "bundled" or "external"
#   CYNNL_VULKAN_HEADERS_INCLUDE_DIR, CYNNL_VULKAN_HEADERS_LICENSE (bundled)
#   CYNNL_VOLK_PROVIDER            "bundled" or "external"
#   CYNNL_VOLK_SOURCE_DIR          directory of volk.h / volk.c / LICENSE.md (bundled)

set(CYNNL_THIRD_PARTY_DIR "${CMAKE_CURRENT_LIST_DIR}/../third_party")
cmake_path(NORMAL_PATH CYNNL_THIRD_PARTY_DIR)

# ---------------------------------------------------------------------------
# doctest (MIT) - unit and parity tests only (header-only)
# ---------------------------------------------------------------------------
if(CYNNL_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(CYNNL_DOCTEST_DIR "${CYNNL_THIRD_PARTY_DIR}/doctest" CACHE PATH
        "Directory containing doctest.h (default: CyNNL's third_party/doctest)")
    if(NOT EXISTS "${CYNNL_DOCTEST_DIR}/doctest.h")
        message(FATAL_ERROR "CyNNL: ${CYNNL_DOCTEST_DIR}/doctest.h not found (CYNNL_DOCTEST_DIR)")
    endif()
    add_library(cynnl_doctest INTERFACE)
    # doctest.h is included as <doctest/doctest.h>: expose the parent of a "doctest" directory, or
    # a generated forwarding directory when CYNNL_DOCTEST_DIR has another name.
    cmake_path(GET CYNNL_DOCTEST_DIR FILENAME _cynnl_doctest_leaf)
    if(_cynnl_doctest_leaf STREQUAL "doctest")
        cmake_path(GET CYNNL_DOCTEST_DIR PARENT_PATH _cynnl_doctest_inc)
    else()
        set(_cynnl_doctest_inc "${PROJECT_BINARY_DIR}/cynnl_doctest_include")
        file(MAKE_DIRECTORY "${_cynnl_doctest_inc}/doctest")
        file(CONFIGURE OUTPUT "${_cynnl_doctest_inc}/doctest/doctest.h"
            CONTENT "#include \"${CYNNL_DOCTEST_DIR}/doctest.h\"\n")
    endif()
    target_include_directories(cynnl_doctest SYSTEM INTERFACE "${_cynnl_doctest_inc}")
    add_library(doctest::doctest ALIAS cynnl_doctest)
endif()

# ---------------------------------------------------------------------------
# Vulkan-Headers (Apache-2.0 OR MIT) & volk (MIT)
# No link dependency on vulkan-1.lib / libvulkan.so: volk loads the loader at run time.
# ---------------------------------------------------------------------------
if(CYNNL_ENABLE_VULKAN)
    option(CYNNL_USE_SYSTEM_VULKAN_HEADERS
        "Use Vulkan::Headers from find_package(VulkanHeaders) / find_package(Vulkan) instead of third_party" OFF)
    option(CYNNL_USE_SYSTEM_VOLK
        "Use volk::volk from find_package(volk) instead of building third_party/volk" OFF)
    set(CYNNL_VULKAN_HEADERS_DIR "${CYNNL_THIRD_PARTY_DIR}/vulkan-headers" CACHE PATH
        "Vulkan-Headers directory (include/vulkan/vulkan_core.h, LICENSE.md)")
    set(CYNNL_VOLK_DIR "${CYNNL_THIRD_PARTY_DIR}/volk" CACHE PATH
        "volk directory (volk.h, volk.c, LICENSE.md)")

    # --- Vulkan headers ------------------------------------------------------
    add_library(cynnl_vulkan_headers INTERFACE)
    set_target_properties(cynnl_vulkan_headers PROPERTIES EXPORT_NAME vulkan_headers)

    if(NOT TARGET Vulkan::Headers AND CYNNL_USE_SYSTEM_VULKAN_HEADERS)
        find_package(VulkanHeaders CONFIG QUIET)
        if(NOT TARGET Vulkan::Headers)
            find_package(Vulkan REQUIRED) # FindVulkan provides Vulkan::Headers
        endif()
    endif()

    if(TARGET Vulkan::Headers)
        set(CYNNL_VULKAN_HEADERS_PROVIDER "external")
        target_link_libraries(cynnl_vulkan_headers INTERFACE Vulkan::Headers)
        message(STATUS "CyNNL: using the existing Vulkan::Headers target")
    else()
        set(CYNNL_VULKAN_HEADERS_PROVIDER "bundled")
        set(CYNNL_VULKAN_HEADERS_INCLUDE_DIR "${CYNNL_VULKAN_HEADERS_DIR}/include")
        set(CYNNL_VULKAN_HEADERS_LICENSE "${CYNNL_VULKAN_HEADERS_DIR}/LICENSE.md")
        if(NOT EXISTS "${CYNNL_VULKAN_HEADERS_INCLUDE_DIR}/vulkan/vulkan_core.h")
            message(FATAL_ERROR "CyNNL: ${CYNNL_VULKAN_HEADERS_INCLUDE_DIR}/vulkan/vulkan_core.h not found "
                                "(CYNNL_VULKAN_HEADERS_DIR)")
        endif()
        target_include_directories(cynnl_vulkan_headers SYSTEM INTERFACE
            $<BUILD_INTERFACE:${CYNNL_VULKAN_HEADERS_INCLUDE_DIR}>
        )
        target_include_directories(cynnl_vulkan_headers INTERFACE
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/cynnl/third_party>
        )
    endif()

    # --- volk ----------------------------------------------------------------
    if(NOT TARGET volk::volk AND NOT TARGET volk AND CYNNL_USE_SYSTEM_VOLK)
        find_package(volk CONFIG REQUIRED)
    endif()

    if(TARGET volk::volk OR TARGET volk)
        set(CYNNL_VOLK_PROVIDER "external")
        add_library(cynnl_volk INTERFACE)
        if(TARGET volk::volk)
            target_link_libraries(cynnl_volk INTERFACE volk::volk cynnl_vulkan_headers)
        else()
            target_link_libraries(cynnl_volk INTERFACE volk cynnl_vulkan_headers)
        endif()
        target_compile_definitions(cynnl_volk INTERFACE VK_NO_PROTOTYPES)
        message(STATUS "CyNNL: using the existing volk target")
    else()
        set(CYNNL_VOLK_PROVIDER "bundled")
        set(CYNNL_VOLK_SOURCE_DIR "${CYNNL_VOLK_DIR}")
        if(NOT EXISTS "${CYNNL_VOLK_SOURCE_DIR}/volk.c")
            message(FATAL_ERROR "CyNNL: ${CYNNL_VOLK_SOURCE_DIR}/volk.c not found (CYNNL_VOLK_DIR)")
        endif()
        add_library(cynnl_volk STATIC "${CYNNL_VOLK_SOURCE_DIR}/volk.c")
        target_include_directories(cynnl_volk SYSTEM PUBLIC
            $<BUILD_INTERFACE:${CYNNL_VOLK_SOURCE_DIR}>
        )
        target_include_directories(cynnl_volk PUBLIC
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/cynnl/third_party>
        )
        target_compile_definitions(cynnl_volk PUBLIC VK_NO_PROTOTYPES)
        target_link_libraries(cynnl_volk PUBLIC cynnl_vulkan_headers)
        if(NOT WIN32)
            target_link_libraries(cynnl_volk PUBLIC ${CMAKE_DL_LIBS})
        endif()
        # Third-party code: the top-level CMakeLists.txt applies Cyngine's tier and runtime
        # options (cynnl_apply_cyngine_strict), never CyNNL's warnings.
    endif()
    set_target_properties(cynnl_volk PROPERTIES EXPORT_NAME volk)
    if(CYNNL_VOLK_PROVIDER STREQUAL "bundled")
        set_target_properties(cynnl_volk PROPERTIES DEBUG_POSTFIX d)
    endif()
    add_library(cynnl::volk ALIAS cynnl_volk)
endif()
