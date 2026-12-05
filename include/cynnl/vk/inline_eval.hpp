// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Inline inference contract (v0.3, roadmap I6 + I8), built only on VkNetwork's public API.
//
//   - InlineEvalDesc        : 128-byte POD block (std140 == std430: scalars only) mirrored by the
//                             Slang struct CynnlInlineEvalDesc (shaders/public/cynnl_inline_eval.slang).
//   - makeInlineEvalDesc()  : fills it from a VkNetwork (dims, per-network strides, CoopVec layout,
//                             activation parameters).
//   - inlineInferBindings() : the network buffers in the documented order (InlineBinding).
//   - InlineEvalDescBuffer  : small GPU buffer owning one InlineEvalDesc.
//   - queryInlineCompatibility() / supportsInlineBackend(): which inline evaluators
//     (cynnlEvalInlineFp16 / cynnlEvalInlineDp4a / cynnlEvalInlineCoopVec) a configuration can use.
//
// Freshness contract: every recordTrainStep* (and recordTrainBackward*) leaves the FP16 encoding and
// MLP buffers up to date (master and EMA) when it returns. The INT8 buffers are re-quantized only
// when activeInferBackend() == GpuDp4a, the CoopVec buffers only when the network keeps them in sync
// (activeInferBackend() is GpuCoopVec or GpuCoopMat, or activeTrainBackend() is GpuCoopMat); see the
// CYNNL_INLINE_FLAG_*_LIVE flags. uploadFromCpu() refreshes every format. Before an inline shader reads
// them in the same queue, the host records its own barrier: COMPUTE_SHADER / SHADER_STORAGE_WRITE ->
// <its shader stage> / SHADER_STORAGE_READ (VkContext::memoryBarrier, or barrierComputeToCompute for
// a compute consumer).
//
// Inputs and outputs of cynnlEvalInline follow the conventions written at the top of
// cynnl/vk/network.hpp (domain of each encoding, no unit or frame assumed, FP32 values): the inline
// path reads the same numbers as recordInfer, one sample per call.

#pragma once

#include "cynnl/core/config.hpp"
#include "cynnl/core/types.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cynnl::vk {

class VkNetwork;

inline constexpr uint32_t kInlineEvalDescVersion = 1u;

// InlineEvalDesc::flags (CYNNL_INLINE_FLAG_* in Slang)
inline constexpr uint32_t kInlineFlagUseEma = 1u;        // bound parameters are the EMA copy
inline constexpr uint32_t kInlineFlagDp4aLive = 2u;      // INT8 buffers re-quantized by every train step
inline constexpr uint32_t kInlineFlagCoopVecLive = 4u;   // CoopVec buffers re-synced by every train step
inline constexpr uint32_t kInlineFlagHasEncParams = 8u;  // the encoding has trainable grids
// v0.4: the CoopVec buffers hold the network (activeInferBackend() == GpuCoopVec): cynnlEvalInline
// of cynnl_inline_eval_coopvec takes the CoopVec path, the FP16 path otherwise.
inline constexpr uint32_t kInlineFlagCoopVecReady = 16u;

struct InlineEvalDesc {
    uint32_t version = kInlineEvalDescVersion;
    uint32_t inputDim = 0;
    uint32_t encodedDim = 0;
    uint32_t paddedEncodedDim = 0;
    uint32_t outputDim = 0;
    uint32_t hiddenWidth = 0;
    uint32_t numLayers = 0;              // hidden layers + 1
    uint32_t sliceCount = 0;
    uint32_t networkCount = 0;
    uint32_t encParamStride = 0;         // elements per network, encoding FP32 / FP16 buffers
    uint32_t mlpParamStride = 0;         // elements per network, MLP FP32 / FP16 buffers
    uint32_t int8WeightByteStride = 0;   // bytes per network, INT8 weights
    uint32_t int8ScaleStride = 0;        // floats per network, INT8 scales
    uint32_t coopVecWeightByteStride = 0;// bytes per network, CoopVec weights (layout below)
    uint32_t coopVecBiasHalfStride = 0;  // halves per network, CoopVec biases
    uint32_t coopVecOptimalLayout = 0;   // 1: InferencingOptimal, 0: row-major
    uint32_t flags = 0;                  // kInlineFlag*
    uint32_t activeInferBackend = 0;     // ExecutionBackend of the batch path (information)
    float leakyAlpha = 0.01f;
    float softplusBeta = 1.0f;
    float safeExpMaxLog = 10.0f;
    uint32_t reserved[11] = {};
};
static_assert(sizeof(InlineEvalDesc) == 128, "InlineEvalDesc must match CynnlInlineEvalDesc (128 bytes)");
static_assert(alignof(InlineEvalDesc) == 4, "InlineEvalDesc must stay a block of 32-bit scalars");

// Builds the descriptor. useEma selects the EMA parameters (ignored when EMA is disabled, exactly
// like VkNetwork's accessors). Fails when a per-network buffer size is not a multiple of
// networkCount (never for a network created by VkNetwork::create).
[[nodiscard]] Result<InlineEvalDesc> makeInlineEvalDesc(const VkNetwork& net, bool useEma);

// Indices into InlineInferBindings::slices (CYNNL_INLINE_BINDING_* in Slang).
enum class InlineBinding : uint32_t {
    EncodingSlices = 0,   // StructuredBuffer<CynnlEncodingSliceDesc>
    GridLevels = 1,       // StructuredBuffer<CynnlGridLevelDesc>
    EncodingParamsFp16 = 2, // ByteAddressBuffer
    MlpLayers = 3,        // StructuredBuffer<CynnlLayerDesc>
    MlpFp16 = 4,          // ByteAddressBuffer
    Int8Weights = 5,      // ByteAddressBuffer
    Int8Scales = 6,       // StructuredBuffer<float>
    MlpFp32 = 7,          // StructuredBuffer<float> (DP4a biases)
    CoopLayers = 8,       // StructuredBuffer<CynnlCoopLayerMeta>
    CoopWeights = 9,      // ByteAddressBuffer
    CoopBiases = 10,      // ByteAddressBuffer
    Count = 11
};

enum class InlinePath : uint32_t {
    Fp16 = 0,    // cynnlEvalInlineFp16
    Dp4a = 1,    // cynnlEvalInlineDp4a
    CoopVec = 2  // cynnlEvalInlineCoopVec
};

struct InlineInferBindings {
    std::array<BufferSlice, static_cast<size_t>(InlineBinding::Count)> slices{};

    [[nodiscard]] const BufferSlice& operator[](InlineBinding b) const noexcept {
        return slices[static_cast<size_t>(b)];
    }
    // The buffers one evaluator reads, in the order of its Slang parameters:
    //   Fp16    : EncodingSlices, GridLevels, EncodingParamsFp16, MlpLayers, MlpFp16
    //   Dp4a    : EncodingSlices, GridLevels, EncodingParamsFp16, MlpLayers, Int8Weights, Int8Scales, MlpFp32
    //   CoopVec : EncodingSlices, GridLevels, EncodingParamsFp16, CoopLayers, CoopWeights, CoopBiases
    [[nodiscard]] std::vector<BufferSlice> forPath(InlinePath path) const;
};

[[nodiscard]] InlineInferBindings inlineInferBindings(const VkNetwork& net, bool useEma);

// Device addresses of the same buffers (v0.4), in InlineBinding order: mirrors the Slang struct
// CynnlInlineAddresses (cynnl_inline_eval.slang) for a host that reaches the network through
// VK_KHR_buffer_device_address (Cyveyl's path hooks: PathHookContext::hostData), in push
// constants, a uniform or a storage buffer (88 bytes, 8-byte aligned; scalar and std430 alike).
struct InlineInferAddresses {
    VkDeviceAddress encodingSlices = 0;
    VkDeviceAddress gridLevels = 0;
    VkDeviceAddress encodingParamsFp16 = 0;
    VkDeviceAddress mlpLayers = 0;
    VkDeviceAddress mlpFp16 = 0;
    VkDeviceAddress int8Weights = 0;
    VkDeviceAddress int8Scales = 0;
    VkDeviceAddress mlpFp32 = 0;
    VkDeviceAddress coopLayers = 0;
    VkDeviceAddress coopWeights = 0;
    VkDeviceAddress coopBiases = 0;
};
static_assert(sizeof(InlineInferAddresses) == 88, "InlineInferAddresses must match CynnlInlineAddresses");

// Fails unless the network was created with VkNetworkCreateInfo::deviceAddressBuffers.
[[nodiscard]] Result<InlineInferAddresses> inlineInferAddresses(const VkNetwork& net, bool useEma);

// Host-visible storage + uniform buffer holding one InlineEvalDesc (bind it as a
// StructuredBuffer<CynnlInlineEvalDesc> or a ConstantBuffer<CynnlInlineEvalDesc>).
class InlineEvalDescBuffer {
public:
    InlineEvalDescBuffer() = default;

    static Result<InlineEvalDescBuffer> create(const VkContext& ctx, const VkNetwork& net, bool useEma);

    // Rewrites the descriptor (host write: do it while no submitted work reads the buffer).
    Status update(const VkNetwork& net, bool useEma);

    [[nodiscard]] const InlineEvalDesc& desc() const noexcept { return desc_; }
    [[nodiscard]] BufferSlice slice() const noexcept { return buffer_.slice(0, sizeof(InlineEvalDesc)); }
    [[nodiscard]] bool valid() const noexcept { return buffer_.valid(); }

private:
    GpuBuffer buffer_;
    InlineEvalDesc desc_{};
};

// ---------------------------------------------------------------------------------------------
// Compatibility query (roadmap I8)
// ---------------------------------------------------------------------------------------------
struct InlinePathSupport {
    bool supported = false;
    std::string reason; // empty when supported, otherwise the first limit that fails
};

struct InlineCompatibility {
    InlinePathSupport fp16;
    InlinePathSupport dp4a;
    InlinePathSupport coopVec;
    bool coopVecOptimalLayout = false; // the device can use the InferencingOptimal layout

    [[nodiscard]] const InlinePathSupport& path(InlinePath p) const noexcept {
        return p == InlinePath::Fp16 ? fp16 : (p == InlinePath::Dp4a ? dp4a : coopVec);
    }
};

// Static limits of the inline evaluators (per-thread register arrays of CYNNL_MAX_HIDDEN floats):
//   all paths : valid configuration, inputDim <= 128, encodedDim <= 128, hiddenWidth <= 128,
//               outputDim <= 128, hidden layers <= 6, device FP16 support
//   Dp4a      : + VK_KHR_shader_integer_dot_product
//   CoopVec   : + VK_NV_cooperative_vector, outputDim <= 64, align16(encodedDim) <= 128,
//               hiddenWidth in {16, 32, 64, 128} (instantiations of cynnlMlpEvalCoopVec)
[[nodiscard]] InlineCompatibility queryInlineCompatibility(const NetworkConfig& cfg,
                                                           const HardwareCapabilities& caps);

// True when the device can run an inline evaluator for this backend (GpuFp16, GpuDp4a, GpuCoopVec).
// GpuCoopMat, CpuRef and Auto have no inline evaluator: always false.
[[nodiscard]] bool supportsInlineBackend(ExecutionBackend backend, const HardwareCapabilities& caps) noexcept;

} // namespace cynnl::vk
