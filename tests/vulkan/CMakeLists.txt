set(CYNNL_SLANG_WARNINGS_AS_ERRORS ${CYNNL_WARNINGS_AS_ERRORS})

set(_vk_test_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated_spv")
file(MAKE_DIRECTORY "${_vk_test_gen_dir}")

set(_vk_test_public_deps
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_common.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_encodings.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_mlp_inline.slang"
)

cynnl_add_slang_shader(
    NAME client_inline_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/client_inline_test.slang"
    ENTRY mainClientInline
    STAGE compute
    PROFILE spirv_1_6
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${_vk_test_public_deps}
)

# v0.3 inline inference contract (I6): client kernels over cynnl_inline_eval / cynnl_inline_eval_coopvec
cynnl_add_slang_shader(
    NAME inline_eval_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/inline_eval_test.slang"
    ENTRY mainInlineEvalFp16
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME inline_eval_dp4a_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/inline_eval_dp4a_test.slang"
    ENTRY mainInlineEvalDp4a
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES sm_6_4
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME inline_eval_coopvec_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/inline_eval_coopvec_test.slang"
    ENTRY mainInlineEvalCoopVec
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

# v0.3 fixed hidden width MLP evaluators (P1): dynamic vs width dispatcher in one client kernel
cynnl_add_slang_shader(
    NAME mlp_fixed_width_fp16_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mlp_fixed_width_fp16_test.slang"
    ENTRY mainFixedWidthFp16
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

# v0.4.1: the same client kernel with the FP16 dispatcher limited to width 64
# (CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT, cynnl_mlp_inline.slang)
cynnl_add_slang_shader(
    NAME mlp_fixed_width_fp16_limit64_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mlp_fixed_width_fp16_test.slang"
    ENTRY mainFixedWidthFp16
    STAGE compute
    PROFILE spirv_1_5
    DEFINES CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT=64
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_fixed_width_dp4a_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mlp_fixed_width_dp4a_test.slang"
    ENTRY mainFixedWidthDp4a
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES sm_6_4
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

# v0.3 public optimizer module (N1)
cynnl_add_slang_shader(
    NAME optim_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/optim_test.slang"
    ENTRY mainOptimTest
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

# v0.3 shader_types.hpp layout check (I17)
cynnl_add_slang_shader(
    NAME shader_types_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/shader_types_test.slang"
    ENTRY mainShaderTypes
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

# v0.4 one inline interface for both paths: the same source in Cyveyl's two variants
# (CYVEYL_COOPVEC), with Cyveyl's flags, through bound buffers or device addresses.
set(_cynnl_inline_common_variants "")
foreach(_coop IN ITEMS 0 1)
    foreach(_addr IN ITEMS 0 1)
        set(_name inline_common_test)
        set(_defs "")
        set(_caps "")
        if(_coop)
            string(APPEND _name "_coopvec")
            list(APPEND _defs CYVEYL_COOPVEC=1)
            set(_caps CAPABILITIES spvCooperativeVectorNV)
        endif()
        if(_addr)
            string(APPEND _name "_addr")
            list(APPEND _defs CYNNL_TEST_ADDRESSES=1)
        endif()
        set(_defargs "")
        if(_defs)
            set(_defargs DEFINES ${_defs})
        endif()
        cynnl_add_slang_shader(
            NAME ${_name}
            SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/inline_common_test.slang"
            ENTRY mainInlineCommon
            STAGE compute
            PROFILE spirv_1_6
            ${_caps}
            ${_defargs}
            EXTRA_ARGS -fvk-use-scalar-layout
            OUTPUT_DIR "${_vk_test_gen_dir}"
            DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
        )
        list(APPEND _cynnl_inline_common_variants "${_name}")
    endforeach()
endforeach()

# The test programs, read at run time by test_programs.cpp (testSpirv(name)) from
# CYNNL_TEST_PROGRAMS_DIR; docs/BuildManifest.md lists them ("Test programs").
set(_vk_test_programs
    client_inline_test
    inline_eval_test
    inline_eval_dp4a_test
    inline_eval_coopvec_test
    mlp_fixed_width_fp16_test
    mlp_fixed_width_fp16_limit64_test
    mlp_fixed_width_dp4a_test
    optim_test
    shader_types_test
    ${_cynnl_inline_common_variants}
)
set(_vk_test_spv "")
foreach(_program IN LISTS _vk_test_programs)
    list(APPEND _vk_test_spv "${_vk_test_gen_dir}/${_program}.spv")
endforeach()

add_executable(cynnl-tests-vulkan
    main.cpp
    vk_test_harness.cpp
    test_programs.cpp
    test_parity_encodings.cpp
    test_parity_mlp_backends.cpp
    test_parity_training.cpp
    test_parity_coop.cpp
    test_v02_fused_inline.cpp
    test_v03_contract.cpp
    test_v03_submit.cpp
    test_v03_inline_eval.cpp
    test_v03_optim_module.cpp
    test_v03_gather_kernel.cpp
    test_v03_shader_types.cpp
    test_v03_mlp_fixed_width.cpp
    test_v04_host.cpp
    test_v04_inline_common.cpp
    test_v04_record.cpp
    test_v04_images.cpp
    test_v041_pipelines.cpp
    test_v042_audit.cpp
    ${_vk_test_spv}
)

target_link_libraries(cynnl-tests-vulkan
    PRIVATE
        cynnl::vk
        cynnl::vk_headless
        doctest::doctest
)

# v0.4: the folder of the compiled programs, for SpirvLibrary::loadDirectory; v0.4.1: the folder of
# the test programs (test_programs.cpp only)
set_source_files_properties(test_programs.cpp PROPERTIES COMPILE_DEFINITIONS
    "CYNNL_TEST_SPIRV_DIR=\"${CYNNL_SPIRV_OUTPUT_DIR}\";CYNNL_TEST_PROGRAMS_DIR=\"${_vk_test_gen_dir}\"")

cynnl_configure_target(cynnl-tests-vulkan)
add_test(NAME cynnl-tests-vulkan COMMAND cynnl-tests-vulkan)
