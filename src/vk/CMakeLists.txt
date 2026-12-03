include(SlangCompile)

set(CYNNL_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${CYNNL_SHADER_GEN_DIR}")

set(CYNNL_PUBLIC_SLANG_DEPS
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_common.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_encodings.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_mlp_inline.slang"
)

set(CYNNL_COOPVEC_SLANG_DEPS
    ${CYNNL_PUBLIC_SLANG_DEPS}
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_coopvec.slang"
)

# ---------------------------------------------------------------------------
# Phase 2, Phase 3 & v0.2 Slang Compute Kernels -> Embedded SPIR-V headers
# ---------------------------------------------------------------------------
cynnl_add_slang_shader(
    NAME indirect_dispatch
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/indirect_dispatch.slang"
    ENTRY mainBuildIndirectDispatch
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
)

cynnl_add_slang_shader(
    NAME encode_forward
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/encode_kernels.slang"
    ENTRY mainEncodeForward
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME encode_backward
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/encode_backward.slang"
    ENTRY mainEncodeBackward
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME encode_backward_atomicf32
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/encode_backward.slang"
    ENTRY mainEncodeBackward
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvAtomicFloat32AddEXT
    DEFINES CYNNL_USE_HW_FLOAT_ATOMIC=1
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_fp16
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_kernels.slang"
    ENTRY mainInferFp16
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_dp4a
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_kernels.slang"
    ENTRY mainInferDp4a
    STAGE compute
    PROFILE spirv_1_6
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_fwd_fp16
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_train_fp16.slang"
    ENTRY mainTrainForward
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_bwd_fp16
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_train_fp16.slang"
    ENTRY mainTrainBackward
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME optim_adam_ema
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/optim_adam_ema.slang"
    ENTRY mainAdamEmaStep
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME optim_scan_nonfinite
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/optim_step.slang"
    ENTRY mainScanNonFinite
    STAGE compute
    PROFILE spirv_1_6
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME optim_begin_step
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/optim_step.slang"
    ENTRY mainBeginStep
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME quantize_int8
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/quantize_int8.slang"
    ENTRY mainQuantizeInt8
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

# CoopMat & CoopVec kernels (unfused + training)
cynnl_add_slang_shader(
    NAME sync_coop_weights
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/sync_coop_weights.slang"
    ENTRY mainSyncCoopWeights
    STAGE compute
    PROFILE spirv_1_6
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_coopmat
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainInferCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=128
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_coopmat_w64
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainInferCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=64
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_fwd_coopmat
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainTrainForwardCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=128
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_fwd_coopmat_w64
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainTrainForwardCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=64
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_bwd_dx_coopmat
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainTrainBackwardDxCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=128
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_bwd_dx_coopmat_w64
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainTrainBackwardDxCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=64
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_bwd_dw_coopmat
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainTrainBackwardDwCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_train_bwd_dw_coopmat_atomicf32
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_coopmat.slang"
    ENTRY mainTrainBackwardDwCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR spvAtomicFloat32AddEXT
    DEFINES CYNNL_USE_HW_FLOAT_ATOMIC=1
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_coopvec
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_coopvec.slang"
    ENTRY mainInferCoopVec
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_COOPVEC_SLANG_DEPS}
)

# v0.2: Single-pass FUSED Encoding (FP16 half2) + MLP Inference kernels
cynnl_add_slang_shader(
    NAME mlp_infer_fused_fp16
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_fused_fp16.slang"
    ENTRY mainInferFusedFp16
    STAGE compute
    PROFILE spirv_1_5
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_fused_dp4a
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_fused_fp16.slang"
    ENTRY mainInferFusedDp4a
    STAGE compute
    PROFILE spirv_1_6
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_fused_coopmat
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_fused_coopmat.slang"
    ENTRY mainInferFusedCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=128
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_fused_coopmat_w64
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_fused_coopmat.slang"
    ENTRY mainInferFusedCoopMat
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeMatrixKHR
    DEFINES CYNNL_COOP_MAX_W=64
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_fused_coopvec
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_fused_coopvec.slang"
    ENTRY mainInferFusedCoopVec
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    DEFINES CYNNL_FUSED_MAX_W=128
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_COOPVEC_SLANG_DEPS}
)

cynnl_add_slang_shader(
    NAME mlp_infer_fused_coopvec_w64
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/mlp_infer_fused_coopvec.slang"
    ENTRY mainInferFusedCoopVec
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    DEFINES CYNNL_FUSED_MAX_W=64
    OUTPUT_DIR "${CYNNL_SHADER_GEN_DIR}"
    DEPENDS ${CYNNL_COOPVEC_SLANG_DEPS}
)

set(CYNNL_GENERATED_SHADER_HEADERS
    "${CYNNL_SHADER_GEN_DIR}/indirect_dispatch_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/encode_forward_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/encode_backward_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/encode_backward_atomicf32_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_fp16_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_dp4a_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_fwd_fp16_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_bwd_fp16_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/optim_adam_ema_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/optim_scan_nonfinite_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/optim_begin_step_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/quantize_int8_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/sync_coop_weights_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_coopmat_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_coopmat_w64_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_fwd_coopmat_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_fwd_coopmat_w64_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_bwd_dx_coopmat_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_bwd_dx_coopmat_w64_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_bwd_dw_coopmat_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_train_bwd_dw_coopmat_atomicf32_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_coopvec_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_fused_fp16_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_fused_dp4a_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_fused_coopmat_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_fused_coopmat_w64_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_fused_coopvec_spv.hpp"
    "${CYNNL_SHADER_GEN_DIR}/mlp_infer_fused_coopvec_w64_spv.hpp"
)

add_library(cynnl_vk STATIC
    context.cpp
    buffer.cpp
    profiler.cpp
    compute_kernel.cpp
    network_vk.cpp
    ${CYNNL_GENERATED_SHADER_HEADERS}
)
add_library(cynnl::vk ALIAS cynnl_vk)

target_include_directories(cynnl_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CYNNL_SHADER_GEN_DIR}"
)

target_link_libraries(cynnl_vk
    PUBLIC
        cynnl::core
        volk
)

set_target_properties(cynnl_vk PROPERTIES
    CYNNL_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
)

cynnl_configure_target(cynnl_vk)

# Optional headless host (owns VkInstance/VkDevice) for tests, tools, benchmarks and consumer CI.
add_library(cynnl_vk_headless STATIC headless_host.cpp)
add_library(cynnl::vk_headless ALIAS cynnl_vk_headless)
target_link_libraries(cynnl_vk_headless PUBLIC cynnl::vk)
cynnl_configure_target(cynnl_vk_headless)
