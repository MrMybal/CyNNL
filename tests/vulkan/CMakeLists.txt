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

add_executable(cynnl-tests-vulkan
    main.cpp
    vk_test_harness.cpp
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
    "${_vk_test_gen_dir}/client_inline_test_spv.hpp"
    "${_vk_test_gen_dir}/inline_eval_test_spv.hpp"
    "${_vk_test_gen_dir}/inline_eval_dp4a_test_spv.hpp"
    "${_vk_test_gen_dir}/inline_eval_coopvec_test_spv.hpp"
    "${_vk_test_gen_dir}/optim_test_spv.hpp"
    "${_vk_test_gen_dir}/shader_types_test_spv.hpp"
    "${_vk_test_gen_dir}/mlp_fixed_width_fp16_test_spv.hpp"
    "${_vk_test_gen_dir}/mlp_fixed_width_dp4a_test_spv.hpp"
)

target_include_directories(cynnl-tests-vulkan
    PRIVATE
        "${_vk_test_gen_dir}"
)

target_link_libraries(cynnl-tests-vulkan
    PRIVATE
        cynnl::vk
        cynnl::vk_headless
        doctest::doctest
)

cynnl_configure_target(cynnl-tests-vulkan)
add_test(NAME cynnl-tests-vulkan COMMAND cynnl-tests-vulkan)
