# CyNNL Slang toolchain helpers.
#
# slangc resolution (lazy: done by cynnl_resolve_slangc(), called on first use):
#   1. CYNNL_SLANGC_PATH (explicit path, must exist)
#   2. slangc found on the system (PATH, $VULKAN_SDK/Bin, $SLANG_ROOT/bin)
#   3. CYNNL_FETCH_SLANG=ON: official prebuilt release CYNNL_SLANG_VERSION, downloaded with a
#      pinned SHA256 (file(DOWNLOAD ... EXPECTED_HASH)) and extracted with file(ARCHIVE_EXTRACT).
#
# Results:
#   CYNNL_SLANGC           cache FILEPATH, resolved slangc executable
#   CYNNL_SLANG_VERSION    cache STRING, pinned Slang release (default 2026.23)
#   CYNNL_SLANGC_VERSION   cache STRING (internal), version reported by `slangc -v`

include_guard(GLOBAL)

set(CYNNL_SLANGC_PATH "" CACHE FILEPATH "Optional explicit path to slangc executable")
set(CYNNL_SLANG_VERSION "2026.23" CACHE STRING "Pinned Slang release (auto-fetched slangc must report this version)")
set(CYNNL_SLANG_SHA256 "" CACHE STRING
    "SHA256 of the slang-<version>-<platform>.zip archive; only needed when CYNNL_SLANG_VERSION is not a pinned release")
option(CYNNL_FETCH_SLANG "Automatically download the official prebuilt slangc when not found" ON)

# SHA256 of the official release archives
# https://github.com/shader-slang/slang/releases/download/v<ver>/slang-<ver>-<platform>.zip
set(_CYNNL_SLANG_SHA256_2026.23_windows-x86_64  9fce5e31cc458a6e5752843c7b32f2f3c523efffdc65fad2031208fc0495c8b2)
set(_CYNNL_SLANG_SHA256_2026.23_windows-aarch64 1305277cb0632326792cd4d57046ad08ad1588bc17d3d56e1a8183df3f7fc855)
set(_CYNNL_SLANG_SHA256_2026.23_linux-x86_64    fba1b115f1a30875ca446967fc3fd4ca8371fbfe12c9f9b4655295912f06aee8)
set(_CYNNL_SLANG_SHA256_2026.23_linux-aarch64   9a8be94c9c86d4ae80fefb7d22ec1dee65f8c1186149f56531b266f1d77a328c)
set(_CYNNL_SLANG_SHA256_2026.23_macos-x86_64    8b13d3c471caf1576ba813cd7f35c8898edeb880dde96506b4fcd460ddb5b19f)
set(_CYNNL_SLANG_SHA256_2026.23_macos-aarch64   caa214ee6773ccba83135ab15e600efa646b124a05a55e364ef868c81929ad53)

# Downloads + extracts the pinned prebuilt Slang release for the host; returns the slangc path.
function(_cynnl_fetch_slangc out_var)
    string(TOLOWER "${CMAKE_HOST_SYSTEM_PROCESSOR}" _cpu)
    if(_cpu MATCHES "^(arm64|aarch64)")
        set(_arch "aarch64")
    elseif(_cpu MATCHES "^(x86_64|amd64|x64)$")
        set(_arch "x86_64")
    else()
        set(_arch "${_cpu}")
    endif()

    set(_exe_suffix "")
    if(CMAKE_HOST_WIN32)
        set(_os "windows")
        set(_exe_suffix ".exe")
    elseif(CMAKE_HOST_APPLE)
        set(_os "macos")
    elseif(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
        set(_os "linux")
    else()
        message(FATAL_ERROR
            "CyNNL: no prebuilt slangc for host '${CMAKE_HOST_SYSTEM_NAME}/${CMAKE_HOST_SYSTEM_PROCESSOR}'. "
            "Install Slang ${CYNNL_SLANG_VERSION} and pass -DCYNNL_SLANGC_PATH=<path/to/slangc>.")
    endif()
    set(_platform "${_os}-${_arch}")
    set(_ver "${CYNNL_SLANG_VERSION}")

    if(CYNNL_SLANG_SHA256)
        set(_sha256 "${CYNNL_SLANG_SHA256}")
    elseif(DEFINED _CYNNL_SLANG_SHA256_${_ver}_${_platform})
        set(_sha256 "${_CYNNL_SLANG_SHA256_${_ver}_${_platform}}")
    else()
        message(FATAL_ERROR
            "CyNNL: no pinned SHA256 for slang-${_ver}-${_platform}.zip. Either pass "
            "-DCYNNL_SLANGC_PATH=<path/to/slangc>, or -DCYNNL_SLANG_SHA256=<sha256 of the archive>.")
    endif()

    if(DEFINED FETCHCONTENT_BASE_DIR)
        set(_base "${FETCHCONTENT_BASE_DIR}")
    else()
        set(_base "${CMAKE_BINARY_DIR}/_deps")
    endif()
    set(_root "${_base}/cynnl_slang-${_ver}-${_platform}")
    set(_slangc "${_root}/bin/slangc${_exe_suffix}")
    set(_stamp "${_root}/.cynnl_sha256")

    set(_stamp_hash "")
    if(EXISTS "${_stamp}")
        file(READ "${_stamp}" _stamp_hash)
        string(STRIP "${_stamp_hash}" _stamp_hash)
    endif()

    if(NOT EXISTS "${_slangc}" OR NOT _stamp_hash STREQUAL _sha256)
        set(_url "https://github.com/shader-slang/slang/releases/download/v${_ver}/slang-${_ver}-${_platform}.zip")
        set(_archive "${_base}/slang-${_ver}-${_platform}.zip")
        message(STATUS "CyNNL: downloading ${_url}")
        file(DOWNLOAD "${_url}" "${_archive}"
            EXPECTED_HASH SHA256=${_sha256}
            TLS_VERIFY ON
            STATUS _status
        )
        list(GET _status 0 _code)
        if(NOT _code EQUAL 0)
            list(GET _status 1 _msg)
            file(REMOVE "${_archive}")
            message(FATAL_ERROR "CyNNL: failed to download ${_url}: ${_msg}")
        endif()
        file(REMOVE_RECURSE "${_root}")
        file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${_root}")
        file(REMOVE "${_archive}")
        if(NOT EXISTS "${_slangc}")
            message(FATAL_ERROR "CyNNL: ${_url} does not contain bin/slangc${_exe_suffix}")
        endif()
        if(NOT CMAKE_HOST_WIN32)
            file(CHMOD "${_slangc}" PERMISSIONS
                OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
        endif()
        file(WRITE "${_stamp}" "${_sha256}\n")
    endif()

    set(${out_var} "${_slangc}" PARENT_SCOPE)
endfunction()

# Resolves CYNNL_SLANGC once per configure run. Safe to call many times.
function(cynnl_resolve_slangc)
    get_property(_resolved GLOBAL PROPERTY _CYNNL_SLANGC_RESOLVED)
    if(_resolved)
        return()
    endif()

    set(_fetched FALSE)
    if(CYNNL_SLANGC_PATH)
        if(NOT EXISTS "${CYNNL_SLANGC_PATH}")
            message(FATAL_ERROR "CyNNL: CYNNL_SLANGC_PATH='${CYNNL_SLANGC_PATH}' does not exist.")
        endif()
        set(_slangc "${CYNNL_SLANGC_PATH}")
    else()
        find_program(CYNNL_SLANGC_SYSTEM
            NAMES slangc
            HINTS
                "$ENV{VULKAN_SDK}/Bin"
                "$ENV{VULKAN_SDK}/bin"
                "$ENV{SLANG_ROOT}/bin"
            DOC "slangc found on the system (used when CYNNL_SLANGC_PATH is empty)"
        )
        mark_as_advanced(CYNNL_SLANGC_SYSTEM)
        if(CYNNL_SLANGC_SYSTEM)
            set(_slangc "${CYNNL_SLANGC_SYSTEM}")
        elseif(CYNNL_FETCH_SLANG)
            _cynnl_fetch_slangc(_slangc)
            set(_fetched TRUE)
        else()
            message(FATAL_ERROR
                "CyNNL: slangc not found! Install Slang ${CYNNL_SLANG_VERSION}, pass -DCYNNL_SLANGC_PATH=..., "
                "or enable -DCYNNL_FETCH_SLANG=ON.")
        endif()
    endif()

    execute_process(
        COMMAND "${_slangc}" -v
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err
        RESULT_VARIABLE _rc
    )
    string(STRIP "${_out}${_err}" _version)
    if(NOT _rc EQUAL 0 OR _version STREQUAL "")
        message(FATAL_ERROR "CyNNL: '${_slangc} -v' failed (${_rc}): ${_version}")
    endif()
    if(NOT _version STREQUAL CYNNL_SLANG_VERSION)
        if(_fetched)
            message(FATAL_ERROR
                "CyNNL: fetched slangc reports version '${_version}', expected '${CYNNL_SLANG_VERSION}'.")
        endif()
        message(WARNING
            "CyNNL: slangc at '${_slangc}' reports version '${_version}' but CyNNL is pinned to "
            "${CYNNL_SLANG_VERSION}. Pass -DCYNNL_SLANGC_PATH=<slangc ${CYNNL_SLANG_VERSION}> or clear it "
            "to let CyNNL fetch the pinned release.")
    endif()

    set(CYNNL_SLANGC "${_slangc}" CACHE FILEPATH
        "Resolved slangc executable (set CYNNL_SLANGC_PATH to override)" FORCE)
    set(CYNNL_SLANGC_VERSION "${_version}" CACHE INTERNAL "Version reported by CYNNL_SLANGC")
    set_property(GLOBAL PROPERTY _CYNNL_SLANGC_RESOLVED TRUE)
    message(STATUS "CyNNL: using slangc ${_version} at ${CYNNL_SLANGC}")
endfunction()

function(cynnl_add_slang_shader)
    cmake_parse_arguments(ARG "" "NAME;SOURCE;ENTRY;STAGE;PROFILE;OUTPUT_DIR" "CAPABILITIES;DEFINES;DEPENDS" ${ARGN})
    cynnl_resolve_slangc()

    set(_spv_file "${ARG_OUTPUT_DIR}/${ARG_NAME}.spv")
    set(_hpp_file "${ARG_OUTPUT_DIR}/${ARG_NAME}_spv.hpp")

    # Convert snake_case NAME to PascalCase for symbol name
    string(REPLACE "_" ";" _parts "${ARG_NAME}")
    set(_symbol "")
    foreach(_p ${_parts})
        string(SUBSTRING "${_p}" 0 1 _first)
        string(SUBSTRING "${_p}" 1 -1 _rest)
        string(TOUPPER "${_first}" _first_up)
        string(APPEND _symbol "${_first_up}${_rest}")
    endforeach()

    set(_slang_args
        "${ARG_SOURCE}"
        -target spirv
        -profile "${ARG_PROFILE}"
        -entry "${ARG_ENTRY}"
        -stage "${ARG_STAGE}"
        -fvk-use-entrypoint-name
        -emit-spirv-directly
        -O2
        -I "${PROJECT_SOURCE_DIR}/shaders/public"
        -I "${PROJECT_SOURCE_DIR}/shaders/kernels"
        -o "${_spv_file}"
    )

    foreach(_cap ${ARG_CAPABILITIES})
        list(APPEND _slang_args -capability "${_cap}")
    endforeach()
    foreach(_def ${ARG_DEFINES})
        list(APPEND _slang_args "-D${_def}")
    endforeach()

    add_custom_command(
        OUTPUT "${_spv_file}" "${_hpp_file}"
        COMMAND "${CYNNL_SLANGC}" ${_slang_args}
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_SPV=${_spv_file}"
            "-DOUTPUT_HPP=${_hpp_file}"
            "-DSYMBOL_NAME=${_symbol}"
            -P "${PROJECT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
        DEPENDS "${ARG_SOURCE}" ${ARG_DEPENDS} "${PROJECT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
        COMMENT "Compiling Slang shader ${ARG_NAME} (${ARG_ENTRY}) -> SPIR-V"
        VERBATIM
    )
endfunction()
