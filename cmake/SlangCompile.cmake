# CyNNL Slang toolchain helpers.
#
# slangc resolution (lazy: done by cynnl_resolve_slangc(), called on first use):
#   1. CYNNL_SLANGC_PATH (explicit path, must exist)
#   2. slangc of the Cyngine toolchains (CYNGINE_ROOT/Toolchains/slang/<version>/Win64/bin,
#      ~/.cyngine/toolchains/slang/<version>/Linux64/bin), then the system (PATH, $VULKAN_SDK/Bin,
#      $SLANG_ROOT/bin)
#   3. CYNNL_FETCH_SLANG=ON: official prebuilt release CYNNL_SLANG_VERSION, downloaded with a
#      pinned SHA256 (file(DOWNLOAD ... EXPECTED_HASH)) and extracted with file(ARCHIVE_EXTRACT).
#      Never with FETCHCONTENT_FULLY_DISCONNECTED=ON: configuring then downloads nothing.
#
# Results:
#   CYNNL_SLANGC           cache FILEPATH, resolved slangc executable
#   CYNNL_SLANG_VERSION    cache STRING, pinned Slang release (default 2026.23.1, as Cyngine)
#   CYNNL_SLANGC_VERSION   cache STRING (internal), version reported by `slangc -v`

include_guard(GLOBAL)

set(CYNNL_SLANGC_PATH "" CACHE FILEPATH "Optional explicit path to slangc executable")
set(CYNNL_SLANG_VERSION "2026.23.1" CACHE STRING "Pinned Slang release (auto-fetched slangc must report this version)")
set(CYNNL_SLANG_SHA256 "" CACHE STRING
    "SHA256 of the slang-<version>-<platform>.zip archive; only needed when CYNNL_SLANG_VERSION is not a pinned release")
option(CYNNL_FETCH_SLANG "Automatically download the official prebuilt slangc when not found" ON)

# Downloads + extracts the pinned prebuilt Slang release for the host; returns the slangc path.
function(_cynnl_fetch_slangc out_var)
    # Function-local pins also work when an add_subdirectory() consumer calls this
    # helper from its parent directory after the CyNNL directory scope has ended.
    # SHA256 of the official release archives:
    # https://github.com/shader-slang/slang/releases/download/v<ver>/slang-<ver>-<platform>.zip
    # 2026.23.1 (Cyngine's pin): the Linux archive is a .tar.gz.
    set(_CYNNL_SLANG_SHA256_2026.23.1_windows-x86_64 88957ecbd51e0c45f6eab1c884138dc8a8f77a7f6b8963c9f01931a12e2eca43)
    set(_CYNNL_SLANG_SHA256_2026.23.1_linux-x86_64   2f62c0dec237609f810f9a0cdec8c1ee70e84c272a98d51f351773ff0657fdea)
    set(_CYNNL_SLANG_EXT_2026.23.1_linux-x86_64      tar.gz)
    set(_CYNNL_SLANG_SHA256_2026.23_windows-x86_64  9fce5e31cc458a6e5752843c7b32f2f3c523efffdc65fad2031208fc0495c8b2)
    set(_CYNNL_SLANG_SHA256_2026.23_windows-aarch64 1305277cb0632326792cd4d57046ad08ad1588bc17d3d56e1a8183df3f7fc855)
    set(_CYNNL_SLANG_SHA256_2026.23_linux-x86_64    fba1b115f1a30875ca446967fc3fd4ca8371fbfe12c9f9b4655295912f06aee8)
    set(_CYNNL_SLANG_SHA256_2026.23_linux-aarch64   9a8be94c9c86d4ae80fefb7d22ec1dee65f8c1186149f56531b266f1d77a328c)
    set(_CYNNL_SLANG_SHA256_2026.23_macos-x86_64    8b13d3c471caf1576ba813cd7f35c8898edeb880dde96506b4fcd460ddb5b19f)
    set(_CYNNL_SLANG_SHA256_2026.23_macos-aarch64   caa214ee6773ccba83135ab15e600efa646b124a05a55e364ef868c81929ad53)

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
        if(FETCHCONTENT_FULLY_DISCONNECTED)
            message(FATAL_ERROR
                "CyNNL: slangc ${_ver} not found and FETCHCONTENT_FULLY_DISCONNECTED=ON forbids the download. "
                "Pass -DCYNNL_SLANGC_PATH=<path/to/slangc>.")
        endif()
        set(_ext "zip")
        if(DEFINED _CYNNL_SLANG_EXT_${_ver}_${_platform})
            set(_ext "${_CYNNL_SLANG_EXT_${_ver}_${_platform}}")
        endif()
        set(_url "https://github.com/shader-slang/slang/releases/download/v${_ver}/slang-${_ver}-${_platform}.${_ext}")
        set(_archive "${_base}/slang-${_ver}-${_platform}.${_ext}")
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
        set(_cyngine_root "$ENV{CYNGINE_ROOT}")
        if(NOT _cyngine_root)
            get_filename_component(_cyngine_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../CyngineCore" ABSOLUTE)
        endif()
        find_program(CYNNL_SLANGC_SYSTEM
            NAMES slangc
            HINTS
                "${_cyngine_root}/Toolchains/slang/${CYNNL_SLANG_VERSION}/Win64/bin"
                "$ENV{HOME}/.cyngine/toolchains/slang/${CYNNL_SLANG_VERSION}/Linux64/bin"
                "$ENV{VULKAN_SDK}/Bin"
                "$ENV{VULKAN_SDK}/bin"
                "$ENV{SLANG_ROOT}/bin"
            DOC "slangc found on the system (used when CYNNL_SLANGC_PATH is empty)"
        )
        mark_as_advanced(CYNNL_SLANGC_SYSTEM)
        if(CYNNL_SLANGC_SYSTEM)
            set(_slangc "${CYNNL_SLANGC_SYSTEM}")
        elseif(CYNNL_FETCH_SLANG AND NOT FETCHCONTENT_FULLY_DISCONNECTED)
            _cynnl_fetch_slangc(_slangc)
            set(_fetched TRUE)
        else()
            message(FATAL_ERROR
                "CyNNL: slangc not found! Install Slang ${CYNNL_SLANG_VERSION}, pass -DCYNNL_SLANGC_PATH=..., "
                "or enable -DCYNNL_FETCH_SLANG=ON (not with FETCHCONTENT_FULLY_DISCONNECTED=ON).")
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


# ---------------------------------------------------------------------------
# CyNNL public Slang modules (import cynnl; import cynnl_coopvec;)
# ---------------------------------------------------------------------------
# Resolution order (works from CyNNL itself, add_subdirectory() and find_package() consumers):
#   1. CYNNL_PUBLIC_SLANG_DIR variable (cache or normal)
#   2. global property CYNNL_PUBLIC_SLANG_DIR (set by CyNNL's CMakeLists.txt / CyNNLConfig.cmake)
#   3. <dir of this file>/../shaders/public (source-tree layout)
function(cynnl_get_slang_include_dirs out_var)
    set(_dir "")
    if(CYNNL_PUBLIC_SLANG_DIR)
        set(_dir "${CYNNL_PUBLIC_SLANG_DIR}")
    else()
        get_property(_dir GLOBAL PROPERTY CYNNL_PUBLIC_SLANG_DIR)
    endif()
    if(NOT _dir AND EXISTS "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../shaders/public/cynnl.slang")
        get_filename_component(_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../shaders/public" ABSOLUTE)
    endif()
    if(NOT _dir OR NOT EXISTS "${_dir}/cynnl.slang")
        message(FATAL_ERROR
            "CyNNL: cannot locate the public Slang modules (cynnl.slang). Set CYNNL_PUBLIC_SLANG_DIR.")
    endif()
    set(${out_var} "${_dir}" PARENT_SCOPE)
endfunction()

# Returns every public module (*.slang) of CyNNL: explicit DEPENDS for generators without depfile.
function(cynnl_get_public_slang_deps out_var)
    get_property(_deps GLOBAL PROPERTY CYNNL_PUBLIC_SLANG_DEPS)
    if(NOT _deps)
        cynnl_get_slang_include_dirs(_dir)
        file(GLOB _deps CONFIGURE_DEPENDS "${_dir}/*.slang")
    endif()
    set(${out_var} "${_deps}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# cynnl_add_slang_shader
# ---------------------------------------------------------------------------
# Compiles one Slang entry point to SPIR-V and embeds it into a C++20 header
# (inline constexpr std::uint32_t k<SYMBOL>Spv[] + get<SYMBOL>Spv() -> std::span).
#
#   cynnl_add_slang_shader(
#       NAME <name>                    # required; output stem (<name>.spv, <name>_spv.hpp)
#       SOURCE <file.slang>            # required; relative to CMAKE_CURRENT_SOURCE_DIR
#       ENTRY <entryPoint>             # required
#       [STAGE <stage>]                # default: compute
#       [PROFILE <profile>]            # default: spirv_1_6
#       OUTPUT_DIR <dir> | OUTPUT_HEADER <file.hpp>
#                                      # one is required; relative to CMAKE_CURRENT_BINARY_DIR.
#                                      # OUTPUT_DIR -> <dir>/<name>.spv + <dir>/<name>_spv.hpp
#                                      # OUTPUT_HEADER -> that header; the .spv goes to OUTPUT_DIR
#                                      #   if given, else next to the header
#       [NAMESPACE <ns>]               # default: cynnl::shaders
#       [SYMBOL <Sym>]                 # default: PascalCase(<name>) -> k<Sym>Spv / get<Sym>Spv()
#       [INCLUDE_DIRS <dir>...]        # extra -I (CyNNL's public Slang dir is always added)
#       [DEFINES <NAME[=VALUE]>...]    # -D
#       [CAPABILITIES <cap>...]        # -capability
#       [DEPENDS <file>...]            # extra file dependencies
#       [EXTRA_ARGS <arg>...]          # raw extra slangc arguments
#       [TARGET <target>]              # add the header to <target> (PRIVATE source + include dir);
#                                      #   must be called in the directory that defines <target>
#   )
#
# Sets in the caller's scope: <name>_SPV_FILE and <name>_SPV_HEADER.
#
# Directory-scoped knobs (normal variables, read at call time):
#   CYNNL_SLANG_INCLUDE_DIRS          extra -I applied to every call
#   CYNNL_SLANG_WARNINGS_AS_ERRORS    TRUE -> slangc -warnings-as-errors all
#
# Dependencies: with Ninja / Makefile generators, slangc writes a depfile (-depfile) so every
# imported module (CyNNL's or yours) is tracked. Every CyNNL public module is also an explicit
# dependency, which is the only tracking available on other generators.
function(cynnl_add_slang_shader)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "NAME;SOURCE;ENTRY;STAGE;PROFILE;OUTPUT_DIR;OUTPUT_HEADER;NAMESPACE;SYMBOL;TARGET"
        "INCLUDE_DIRS;DEFINES;CAPABILITIES;DEPENDS;EXTRA_ARGS"
    )
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "cynnl_add_slang_shader: unknown arguments: ${ARG_UNPARSED_ARGUMENTS}")
    endif()
    foreach(_req NAME SOURCE ENTRY)
        if(NOT ARG_${_req})
            message(FATAL_ERROR "cynnl_add_slang_shader: ${_req} is required")
        endif()
    endforeach()
    if(NOT ARG_OUTPUT_DIR AND NOT ARG_OUTPUT_HEADER)
        message(FATAL_ERROR "cynnl_add_slang_shader(${ARG_NAME}): OUTPUT_DIR or OUTPUT_HEADER is required")
    endif()
    if(NOT ARG_STAGE)
        set(ARG_STAGE compute)
    endif()
    if(NOT ARG_PROFILE)
        set(ARG_PROFILE spirv_1_6)
    endif()
    if(NOT ARG_NAMESPACE)
        set(ARG_NAMESPACE "cynnl::shaders")
    endif()
    if(NOT ARG_SYMBOL)
        # snake_case NAME -> PascalCase symbol
        string(REPLACE "_" ";" _parts "${ARG_NAME}")
        set(ARG_SYMBOL "")
        foreach(_p IN LISTS _parts)
            string(SUBSTRING "${_p}" 0 1 _first)
            string(SUBSTRING "${_p}" 1 -1 _rest)
            string(TOUPPER "${_first}" _first_up)
            string(APPEND ARG_SYMBOL "${_first_up}${_rest}")
        endforeach()
    endif()

    cynnl_resolve_slangc()
    cynnl_get_slang_include_dirs(_cynnl_slang_dir)
    cynnl_get_public_slang_deps(_cynnl_slang_deps)

    get_filename_component(_source "${ARG_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(ARG_OUTPUT_HEADER)
        get_filename_component(_hpp_file "${ARG_OUTPUT_HEADER}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
        get_filename_component(_hpp_dir "${_hpp_file}" DIRECTORY)
        if(ARG_OUTPUT_DIR)
            get_filename_component(_spv_dir "${ARG_OUTPUT_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
        else()
            set(_spv_dir "${_hpp_dir}")
        endif()
    else()
        get_filename_component(_spv_dir "${ARG_OUTPUT_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
        set(_hpp_dir "${_spv_dir}")
        set(_hpp_file "${_hpp_dir}/${ARG_NAME}_spv.hpp")
    endif()
    set(_spv_file "${_spv_dir}/${ARG_NAME}.spv")
    file(MAKE_DIRECTORY "${_spv_dir}" "${_hpp_dir}")

    set(_slang_args
        "${_source}"
        -target spirv
        -profile "${ARG_PROFILE}"
        -entry "${ARG_ENTRY}"
        -stage "${ARG_STAGE}"
        -fvk-use-entrypoint-name
        -emit-spirv-directly
        -O2
    )
    foreach(_inc IN LISTS ARG_INCLUDE_DIRS CYNNL_SLANG_INCLUDE_DIRS)
        get_filename_component(_inc "${_inc}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        list(APPEND _slang_args -I "${_inc}")
    endforeach()
    list(APPEND _slang_args -I "${_cynnl_slang_dir}")
    foreach(_cap IN LISTS ARG_CAPABILITIES)
        list(APPEND _slang_args -capability "${_cap}")
    endforeach()
    foreach(_def IN LISTS ARG_DEFINES)
        list(APPEND _slang_args "-D${_def}")
    endforeach()
    if(CYNNL_SLANG_WARNINGS_AS_ERRORS)
        list(APPEND _slang_args -warnings-as-errors all)
    endif()
    list(APPEND _slang_args ${ARG_EXTRA_ARGS} -o "${_spv_file}")

    set(_depfile_args "")
    if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
        set(_depfile "${_spv_file}.d")
        list(APPEND _slang_args -depfile "${_depfile}")
        set(_depfile_args DEPFILE "${_depfile}")
    endif()

    add_custom_command(
        OUTPUT "${_spv_file}"
        COMMAND "${CYNNL_SLANGC}" ${_slang_args}
        DEPENDS "${_source}" ${ARG_DEPENDS} ${_cynnl_slang_deps} "${CYNNL_SLANGC}"
        ${_depfile_args}
        COMMENT "Compiling Slang shader ${ARG_NAME} (${ARG_ENTRY}) -> SPIR-V"
        VERBATIM
    )

    set(_embed_script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedSpv.cmake")
    add_custom_command(
        OUTPUT "${_hpp_file}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_SPV=${_spv_file}"
            "-DOUTPUT_HPP=${_hpp_file}"
            "-DSYMBOL_NAME=${ARG_SYMBOL}"
            "-DNAMESPACE=${ARG_NAMESPACE}"
            -P "${_embed_script}"
        DEPENDS "${_spv_file}" "${_embed_script}"
        COMMENT "Embedding SPIR-V ${ARG_NAME} -> ${ARG_NAMESPACE}::k${ARG_SYMBOL}Spv"
        VERBATIM
    )

    if(ARG_TARGET)
        target_sources(${ARG_TARGET} PRIVATE "${_hpp_file}")
        target_include_directories(${ARG_TARGET} PRIVATE "${_hpp_dir}")
    endif()

    set(${ARG_NAME}_SPV_FILE "${_spv_file}" PARENT_SCOPE)
    set(${ARG_NAME}_SPV_HEADER "${_hpp_file}" PARENT_SCOPE)
endfunction()
