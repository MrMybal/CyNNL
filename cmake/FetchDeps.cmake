include(FetchContent)

# ---------------------------------------------------------------------------
# doctest (MIT License) - used for unit & parity tests
# ---------------------------------------------------------------------------
if(CYNNL_BUILD_TESTS)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG        v2.4.11
        GIT_SHALLOW    TRUE
    )
    set(DOCTEST_WITH_TESTS OFF CACHE BOOL "" FORCE)
    set(DOCTEST_WITH_MAIN_IN_STATIC_LIB OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(doctest)
endif()

# ---------------------------------------------------------------------------
# Vulkan-Headers (MIT / Apache-2.0 dual-licensed) & volk (MIT)
# Zero link dependency on vulkan-1.lib / libvulkan.so (loaded dynamically)
# ---------------------------------------------------------------------------
if(CYNNL_ENABLE_VULKAN)
    FetchContent_Declare(
        vulkan_headers
        GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
        GIT_TAG        v1.4.309
        GIT_SHALLOW    TRUE
    )
    set(VULKAN_HEADERS_ENABLE_TESTS OFF CACHE INTERNAL "")
    set(VULKAN_HEADERS_ENABLE_INSTALL OFF CACHE INTERNAL "")
    set(VULKAN_HEADERS_ENABLE_MODULE OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(vulkan_headers)

    FetchContent_Declare(
        volk
        GIT_REPOSITORY https://github.com/zeux/volk.git
        GIT_TAG        vulkan-sdk-1.4.309.0
        GIT_SHALLOW    TRUE
    )
    set(VOLK_STATIC_DEFINES VK_NO_PROTOTYPES CACHE INTERNAL "")
    set(VOLK_INSTALL OFF CACHE INTERNAL "")
    set(VOLK_PULL_IN_VULKAN OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(volk)

    target_link_libraries(volk PUBLIC Vulkan::Headers)
    target_link_libraries(volk_headers INTERFACE Vulkan::Headers)
endif()
