# Third-party dependencies of CyNNL.
#
# Every archive is pinned by commit SHA + SHA256 (the release tag is kept in a comment) and
# downloaded as a GitHub source tarball. The usual FetchContent overrides keep working:
#   -DFETCHCONTENT_SOURCE_DIR_DOCTEST=<dir>
#   -DFETCHCONTENT_SOURCE_DIR_VULKAN_HEADERS=<dir>
#   -DFETCHCONTENT_SOURCE_DIR_VOLK=<dir>
#   -DFETCHCONTENT_FULLY_DISCONNECTED=ON (offline, after a first populate)
#
# None of the fetched projects is add_subdirectory()'d: CyNNL only needs their headers (and
# volk.c), so it wraps them in its own targets. This avoids target-name collisions with a parent
# project that already defines doctest / Vulkan::Headers / volk, and makes the install/export
# set self-contained (see the install rules in the top-level CMakeLists.txt).
#
# Targets provided:
#   doctest::doctest        (tests only; reused if the parent already defines it)
#   cynnl_vulkan_headers    (exported as cynnl::vulkan_headers)
#   cynnl_volk / cynnl::volk (exported as cynnl::volk; static volk loader built from source)

include(FetchContent)

# Directory that never contains a CMakeLists.txt: FetchContent_MakeAvailable() then only
# populates the sources without calling add_subdirectory().
set(_cynnl_no_cmake_subdir "_cynnl_sources_only")

# ---------------------------------------------------------------------------
# doctest (MIT License) - used for unit & parity tests (header-only)
# ---------------------------------------------------------------------------
if(CYNNL_BUILD_TESTS AND NOT TARGET doctest::doctest)
    FetchContent_Declare(
        doctest
        # v2.4.11
        URL      https://github.com/doctest/doctest/archive/ae7a13539fb71f270b87eb2e874fbac80bc8dda2.tar.gz
        URL_HASH SHA256=3882bb436ee458653e0562bf799af21a085bd6c64325a837b77d7edd867144dc
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_SUBDIR ${_cynnl_no_cmake_subdir}
    )
    FetchContent_MakeAvailable(doctest)

    # A parent may have declared "doctest" first with its own CMake build: reuse its target.
    if(NOT TARGET doctest::doctest)
        add_library(cynnl_doctest INTERFACE)
        target_include_directories(cynnl_doctest SYSTEM INTERFACE "${doctest_SOURCE_DIR}")
        add_library(doctest::doctest ALIAS cynnl_doctest)
    endif()
endif()

# ---------------------------------------------------------------------------
# Vulkan-Headers (MIT / Apache-2.0 dual-licensed) & volk (MIT)
# Zero link dependency on vulkan-1.lib / libvulkan.so (loaded dynamically)
# ---------------------------------------------------------------------------
if(CYNNL_ENABLE_VULKAN)
    option(CYNNL_USE_SYSTEM_VULKAN_HEADERS
        "Use Vulkan::Headers from find_package(VulkanHeaders) / find_package(Vulkan) instead of fetching them" OFF)
    option(CYNNL_USE_SYSTEM_VOLK
        "Use volk::volk from find_package(volk) instead of building volk from source" OFF)

    # --- Vulkan headers ------------------------------------------------------
    # CYNNL_VULKAN_HEADERS_PROVIDER: "bundled" (fetched, installed with CyNNL) or "external"
    # (Vulkan::Headers provided by the parent project or by find_package).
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
        message(STATUS "CyNNL: using existing Vulkan::Headers target")
    else()
        set(CYNNL_VULKAN_HEADERS_PROVIDER "bundled")
        FetchContent_Declare(
            vulkan_headers
            # v1.4.309 (peeled tag commit)
            URL      https://github.com/KhronosGroup/Vulkan-Headers/archive/952f776f6573aafbb62ea717d871cd1d6816c387.tar.gz
            URL_HASH SHA256=4c744e80c908bcc65c2057482f44e57d7e3d748f6eae4cd759fd593018f4ce35
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            SOURCE_SUBDIR ${_cynnl_no_cmake_subdir}
        )
        FetchContent_MakeAvailable(vulkan_headers)
        set(CYNNL_VULKAN_HEADERS_INCLUDE_DIR "${vulkan_headers_SOURCE_DIR}/include")
        target_include_directories(cynnl_vulkan_headers SYSTEM INTERFACE
            $<BUILD_INTERFACE:${CYNNL_VULKAN_HEADERS_INCLUDE_DIR}>
        )
        target_include_directories(cynnl_vulkan_headers INTERFACE
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/cynnl/third_party>
        )
    endif()

    # --- volk ----------------------------------------------------------------
    # CYNNL_VOLK_PROVIDER: "bundled" (cynnl_volk static library built from volk.c) or "external".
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
        message(STATUS "CyNNL: using existing volk target")
    else()
        set(CYNNL_VOLK_PROVIDER "bundled")
        FetchContent_Declare(
            volk
            # vulkan-sdk-1.4.309.0
            URL      https://github.com/zeux/volk/archive/58689c063427f5bad4f133625049b1a3c5dd8287.tar.gz
            URL_HASH SHA256=05842874ad3095ea1ce147ee0d05eae77fe65847ad5ad7cc1fca7788becd0876
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            SOURCE_SUBDIR ${_cynnl_no_cmake_subdir}
        )
        FetchContent_MakeAvailable(volk)
        set(CYNNL_VOLK_SOURCE_DIR "${volk_SOURCE_DIR}")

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
    endif()
    set_target_properties(cynnl_volk PROPERTIES EXPORT_NAME volk)
    if(CYNNL_VOLK_PROVIDER STREQUAL "bundled")
        set_target_properties(cynnl_volk PROPERTIES DEBUG_POSTFIX d)
    endif()
    add_library(cynnl::volk ALIAS cynnl_volk)
endif()
