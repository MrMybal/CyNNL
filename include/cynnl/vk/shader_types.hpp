// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// C++ mirrors of the public Slang structs that live in CyNNL's GPU buffers. Use them when a host
// builds, patches or inspects these buffers itself (for example its own encoding descriptors for
// cynnlEncodeComposite*, or a CPU check of mlpLayerDescsBuffer()). VkNetwork fills its own buffers
// with exactly these types.
//
//   C++ (cynnl::vk)     Slang                        Module
//   EncodingSliceDesc   CynnlEncodingSliceDesc       cynnl_encodings
//   GridLevelDesc       CynnlGridLevelDesc           cynnl_encodings
//   LayerDesc           CynnlLayerDesc               cynnl_mlp_inline
//   CoopLayerMeta       CynnlCoopLayerMeta           cynnl_coopvec
//   InlineEvalDesc      CynnlInlineEvalDesc          cynnl_inline_eval (cynnl/vk/inline_eval.hpp)
//
// Every member is a 32-bit scalar, so the std430 (StructuredBuffer) layout is the C++ layout; the
// static_asserts below pin size and offsets, and tests/vulkan/test_v03_shader_types.cpp reads each
// field back through the Slang declarations.

#pragma once

#include <cstddef>
#include <cstdint>

namespace cynnl::vk {

// One encoding of a composite encoding (Slang CynnlEncodingSliceDesc).
// EncodingSliceDesc::gridFlags (Slang CYNNL_GRID_FLAG_PERIODIC): EncodingConfig::periodic
inline constexpr uint32_t kGridFlagPeriodic = 1u;

struct EncodingSliceDesc {
    uint32_t type = 0;              // cynnl::EncodingType
    uint32_t inputOffset = 0;
    uint32_t inputDim = 0;
    uint32_t outOffset = 0;
    uint32_t outDim = 0;
    uint32_t paramOffset = 0;       // float offset into the encoding parameters (within a network)
    uint32_t levelOffset = 0;       // first GridLevelDesc of this slice
    uint32_t numLevelsOrFreqs = 0;  // numFrequencies | numBins | shDegree | numLevels
    uint32_t auxFlagOrFeatures = 0; // includeIdentity | normalizeInput | featuresPerLevel
    uint32_t gridFlags = 0;         // Grid2D: kGridFlagPeriodic (v0.4.2; padding before)
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};

// One level of a grid encoding (Slang CynnlGridLevelDesc).
struct GridLevelDesc {
    uint32_t resolution = 0;
    uint32_t entryCount = 0;
    uint32_t paramOffset = 0; // float offset relative to EncodingSliceDesc::paramOffset
    uint32_t isDense = 1;
};

// One MLP layer (Slang CynnlLayerDesc).
struct LayerDesc {
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    uint32_t weightOffset = 0;       // element offset in the per-network FP32/FP16 parameters
    uint32_t biasOffset = 0;         // element offset in the per-network FP32/FP16 parameters
    uint32_t activation = 0;         // cynnl::Activation
    uint32_t useBias = 1;
    uint32_t quantWeightByteOff = 0; // byte offset in the INT8 weights (4-byte aligned rows)
    uint32_t quantScaleOffset = 0;   // float offset in the INT8 per-row scales
    uint32_t quantRowStride = 0;     // padded INT8 row stride in bytes (multiple of 4)
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};

// One MLP layer of the cooperative-vector weight layout (Slang CynnlCoopLayerMeta).
struct CoopLayerMeta {
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    uint32_t paddedIn = 0;
    uint32_t paddedOut = 0;
    uint32_t srcWeightOffset = 0;  // float offset in the FP32 master parameters
    uint32_t srcBiasOffset = 0;
    uint32_t dstWeightHalfOff = 0; // half offset in the row-major CoopVec weights
    uint32_t dstBiasHalfOff = 0;   // half offset in the CoopVec biases
    uint32_t optWeightByteOff = 0; // byte offset in the inference-optimal CoopVec weights
    uint32_t useBias = 1;
    uint32_t activation = 0;
    uint32_t pad0 = 0;
};

static_assert(sizeof(EncodingSliceDesc) == 48 && alignof(EncodingSliceDesc) == 4);
static_assert(offsetof(EncodingSliceDesc, paramOffset) == 20 && offsetof(EncodingSliceDesc, levelOffset) == 24);
static_assert(offsetof(EncodingSliceDesc, auxFlagOrFeatures) == 32);
static_assert(sizeof(GridLevelDesc) == 16 && alignof(GridLevelDesc) == 4);
static_assert(offsetof(GridLevelDesc, paramOffset) == 8 && offsetof(GridLevelDesc, isDense) == 12);
static_assert(sizeof(LayerDesc) == 48 && alignof(LayerDesc) == 4);
static_assert(offsetof(LayerDesc, activation) == 16 && offsetof(LayerDesc, quantWeightByteOff) == 24);
static_assert(offsetof(LayerDesc, quantRowStride) == 32);
static_assert(sizeof(CoopLayerMeta) == 48 && alignof(CoopLayerMeta) == 4);
static_assert(offsetof(CoopLayerMeta, srcWeightOffset) == 16 && offsetof(CoopLayerMeta, optWeightByteOff) == 32);
static_assert(offsetof(CoopLayerMeta, activation) == 40);

} // namespace cynnl::vk
