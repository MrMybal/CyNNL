// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Every compute program cynnl_vk loads: the one list. src/vk/CMakeLists.txt reads it to compile the
// SPIR-V at build time, and cynnl::vk::spirvPrograms() (shader_source.hpp) exposes it at run time.
// docs/BuildManifest.md explains how a host compiles them itself.
//
// CYNNL_PROGRAM(name, source, entry point, profile, capabilities, defines)
//   name          SPIR-V file <name>.spv and the key of IShaderBinarySource::spirv()
//   source        file in shaders/kernels/
//   entry point   compute entry point (-entry, kept in the SPIR-V by -fvk-use-entrypoint-name)
//   profile       -profile
//   capabilities  -capability, space separated
//   defines       -D, space separated
// Every program: -target spirv -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2
// -I shaders/kernels -I shaders/public. Keep one entry per line (CMake parses this file).

CYNNL_PROGRAM(indirect_dispatch, "indirect_dispatch.slang", "mainBuildIndirectDispatch", "spirv_1_5", "", "")
CYNNL_PROGRAM(encode_forward, "encode_kernels.slang", "mainEncodeForward", "spirv_1_5", "", "")
CYNNL_PROGRAM(encode_backward, "encode_backward.slang", "mainEncodeBackward", "spirv_1_5", "", "")
CYNNL_PROGRAM(encode_backward_atomicf32, "encode_backward.slang", "mainEncodeBackward", "spirv_1_6", "spvAtomicFloat32AddEXT", "CYNNL_USE_HW_FLOAT_ATOMIC=1")
CYNNL_PROGRAM(mlp_infer_fp16, "mlp_infer_kernels.slang", "mainInferFp16", "spirv_1_5", "", "")
CYNNL_PROGRAM(mlp_infer_dp4a, "mlp_infer_kernels.slang", "mainInferDp4a", "spirv_1_6", "sm_6_4", "")
CYNNL_PROGRAM(mlp_train_fwd_fp16, "mlp_train_fp16.slang", "mainTrainForward", "spirv_1_5", "", "")
CYNNL_PROGRAM(mlp_train_bwd_fp16, "mlp_train_fp16.slang", "mainTrainBackward", "spirv_1_5", "", "")
CYNNL_PROGRAM(mlp_train_bwd_dw_fp16, "mlp_train_fp16.slang", "mainTrainBackwardDw", "spirv_1_5", "", "")
CYNNL_PROGRAM(optim_adam_ema, "optim_adam_ema.slang", "mainAdamEmaStep", "spirv_1_5", "", "")
CYNNL_PROGRAM(optim_scan_nonfinite, "optim_scan_nonfinite.slang", "mainScanNonFinite", "spirv_1_5", "", "")
CYNNL_PROGRAM(qat_fake_quant, "qat_fake_quant.slang", "mainFakeQuantWeights", "spirv_1_5", "", "")
CYNNL_PROGRAM(optim_reduce_grads, "optim_ordered_reduce.slang", "mainReduceGrads", "spirv_1_5", "", "")
CYNNL_PROGRAM(optim_reduce_loss, "optim_ordered_reduce.slang", "mainReduceLoss", "spirv_1_5", "", "")
CYNNL_PROGRAM(optim_begin_step, "optim_begin_step.slang", "mainBeginStep", "spirv_1_5", "", "")
CYNNL_PROGRAM(quantize_int8, "quantize_int8.slang", "mainQuantizeInt8", "spirv_1_5", "", "")
CYNNL_PROGRAM(sync_coop_weights, "sync_coop_weights.slang", "mainSyncCoopWeights", "spirv_1_6", "", "")
CYNNL_PROGRAM(mlp_infer_coopmat, "mlp_coopmat.slang", "mainInferCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "CYNNL_COOP_MAX_W=128")
CYNNL_PROGRAM(mlp_infer_coopmat_w64, "mlp_coopmat.slang", "mainInferCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "CYNNL_COOP_MAX_W=64")
CYNNL_PROGRAM(mlp_train_fwd_coopmat, "mlp_coopmat.slang", "mainTrainForwardCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "CYNNL_COOP_MAX_W=128")
CYNNL_PROGRAM(mlp_train_fwd_coopmat_w64, "mlp_coopmat.slang", "mainTrainForwardCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "CYNNL_COOP_MAX_W=64")
CYNNL_PROGRAM(mlp_train_bwd_dx_coopmat, "mlp_coopmat.slang", "mainTrainBackwardDxCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR spvGroupNonUniformArithmetic", "CYNNL_COOP_MAX_W=128")
CYNNL_PROGRAM(mlp_train_bwd_dx_coopmat_w64, "mlp_coopmat.slang", "mainTrainBackwardDxCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR spvGroupNonUniformArithmetic", "CYNNL_COOP_MAX_W=64")
CYNNL_PROGRAM(mlp_train_bwd_dw_coopmat, "mlp_coopmat.slang", "mainTrainBackwardDwCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "")
CYNNL_PROGRAM(mlp_train_bwd_dw_coopmat_atomicf32, "mlp_coopmat.slang", "mainTrainBackwardDwCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR spvAtomicFloat32AddEXT", "CYNNL_USE_HW_FLOAT_ATOMIC=1")
CYNNL_PROGRAM(mlp_infer_coopvec, "mlp_infer_coopvec.slang", "mainInferCoopVec", "spirv_1_6", "spvCooperativeVectorNV", "")
CYNNL_PROGRAM(mlp_infer_fused_fp16, "mlp_infer_fused_fp16.slang", "mainInferFusedFp16", "spirv_1_5", "", "")
CYNNL_PROGRAM(mlp_infer_fused_dp4a, "mlp_infer_fused_fp16.slang", "mainInferFusedDp4a", "spirv_1_6", "sm_6_4", "")
CYNNL_PROGRAM(mlp_infer_fused_coopmat, "mlp_infer_fused_coopmat.slang", "mainInferFusedCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "CYNNL_COOP_MAX_W=128")
CYNNL_PROGRAM(mlp_infer_fused_coopmat_w64, "mlp_infer_fused_coopmat.slang", "mainInferFusedCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "CYNNL_COOP_MAX_W=64")
CYNNL_PROGRAM(mlp_infer_fused_coopvec, "mlp_infer_fused_coopvec.slang", "mainInferFusedCoopVec", "spirv_1_6", "spvCooperativeVectorNV", "CYNNL_FUSED_MAX_W=128")
CYNNL_PROGRAM(mlp_infer_fused_coopvec_w64, "mlp_infer_fused_coopvec.slang", "mainInferFusedCoopVec", "spirv_1_6", "spvCooperativeVectorNV", "CYNNL_FUSED_MAX_W=64")
CYNNL_PROGRAM(gather_samples, "gather_samples.slang", "mainGatherSamples", "spirv_1_5", "", "")
CYNNL_PROGRAM(image_to_buffer, "image_to_buffer.slang", "mainImagesToBuffer", "spirv_1_5", "", "")
CYNNL_PROGRAM(buffer_to_image, "buffer_to_image.slang", "mainBufferToImage", "spirv_1_5", "", "")
