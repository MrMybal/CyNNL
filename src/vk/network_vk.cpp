// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/network.hpp"

#include "cynnl/vk/compute_kernel.hpp"

#include "encode_backward_atomicf32_spv.hpp"
#include "encode_backward_spv.hpp"
#include "encode_forward_spv.hpp"
#include "indirect_dispatch_spv.hpp"
#include "mlp_infer_coopmat_spv.hpp"
#include "mlp_infer_coopmat_w64_spv.hpp"
#include "mlp_infer_coopvec_spv.hpp"
#include "mlp_infer_dp4a_spv.hpp"
#include "mlp_infer_fp16_spv.hpp"
#include "mlp_infer_fused_coopmat_spv.hpp"
#include "mlp_infer_fused_coopmat_w64_spv.hpp"
#include "mlp_infer_fused_coopvec_spv.hpp"
#include "mlp_infer_fused_coopvec_w64_spv.hpp"
#include "mlp_infer_fused_dp4a_spv.hpp"
#include "mlp_infer_fused_fp16_spv.hpp"
#include "mlp_train_bwd_dw_coopmat_atomicf32_spv.hpp"
#include "mlp_train_bwd_dw_coopmat_spv.hpp"
#include "mlp_train_bwd_dw_fp16_spv.hpp"
#include "mlp_train_bwd_dx_coopmat_spv.hpp"
#include "mlp_train_bwd_dx_coopmat_w64_spv.hpp"
#include "mlp_train_bwd_fp16_spv.hpp"
#include "mlp_train_fwd_coopmat_spv.hpp"
#include "mlp_train_fwd_coopmat_w64_spv.hpp"
#include "mlp_train_fwd_fp16_spv.hpp"
#include "optim_adam_ema_spv.hpp"
#include "optim_begin_step_spv.hpp"
#include "optim_reduce_grads_spv.hpp"
#include "optim_reduce_loss_spv.hpp"
#include "optim_scan_nonfinite_spv.hpp"
#include "qat_fake_quant_spv.hpp"
#include "quantize_int8_spv.hpp"
#include "sync_coop_weights_spv.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace cynnl::vk {

namespace {

// Per-network GPU train state (uint32 words), mirrors CYNNL_TRAIN_STATE_* in cynnl_common.slang.
constexpr uint32_t kTrainStateLoss = 0u;
constexpr uint32_t kTrainStateLossScale = 1u;
constexpr uint32_t kTrainStateGoodSteps = 2u;
constexpr uint32_t kTrainStateMlpStep = 3u;
constexpr uint32_t kTrainStateEncStep = 4u;
constexpr uint32_t kTrainStateNonFinite = 5u;
constexpr uint32_t kTrainStateActive = 6u;
constexpr uint32_t kTrainStateInvScale = 7u;
constexpr uint32_t kTrainStateSamples = 8u;
constexpr uint32_t kTrainStateSkipped = 9u;
constexpr uint32_t kTrainStateStrideU32 = 64u;
constexpr uint32_t kLossExternal = 5u; // CYNNL_LOSS_EXTERNAL: host-supplied dL/dOutput // 256 bytes: satisfies every minStorageBufferOffsetAlignment

// ---------------------------------------------------------------------------
// GPU-side descriptor & push constant structs (exact match with Slang shaders)
// ---------------------------------------------------------------------------
struct alignas(4) GpuEncodingSliceDesc {
    uint32_t type = 0;
    uint32_t inputOffset = 0;
    uint32_t inputDim = 0;
    uint32_t outOffset = 0;
    uint32_t outDim = 0;
    uint32_t paramOffset = 0;
    uint32_t levelOffset = 0;
    uint32_t numLevelsOrFreqs = 0;
    uint32_t auxFlagOrFeatures = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(GpuEncodingSliceDesc) == 48);

struct alignas(4) GpuGridLevelDesc {
    uint32_t resolution = 0;
    uint32_t entryCount = 0;
    uint32_t paramOffset = 0;
    uint32_t isDense = 1;
};
static_assert(sizeof(GpuGridLevelDesc) == 16);

struct alignas(4) GpuLayerDesc {
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    uint32_t weightOffset = 0;
    uint32_t biasOffset = 0;
    uint32_t activation = 0;
    uint32_t useBias = 1;
    uint32_t quantWeightByteOff = 0;
    uint32_t quantScaleOffset = 0;
    uint32_t quantRowStride = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(GpuLayerDesc) == 48);

struct alignas(4) GpuCoopLayerMeta {
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    uint32_t paddedIn = 0;
    uint32_t paddedOut = 0;
    uint32_t srcWeightOffset = 0;
    uint32_t srcBiasOffset = 0;
    uint32_t dstWeightHalfOff = 0;
    uint32_t dstBiasHalfOff = 0;
    uint32_t optWeightByteOff = 0;
    uint32_t useBias = 1;
    uint32_t activation = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuCoopLayerMeta) == 48);

struct IndirectDispatchPC {
    uint32_t maxSamples;
    uint32_t countOffsetU32;
    uint32_t maxGroupsX;
    uint32_t levels;
};

struct EncodePC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t inputDim;
    uint32_t encodedDim;
    uint32_t sliceCount;
    uint32_t netEncBaseOffset;
    uint32_t indirectCountOffsetU32;
};

struct MlpInferPC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t inputDim;
    uint32_t outputDim;
    uint32_t numLayers;
    uint32_t netMlpParamOffset;
    uint32_t netQuantWeightByteOffset;
    uint32_t netQuantScaleOffset;
    uint32_t indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint32_t pad0;
};

struct TrainMlpPC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t inputDim;
    uint32_t hiddenWidth;
    uint32_t outputDim;
    uint32_t numLayers;
    uint32_t netMlpParamOffset;
    uint32_t lossType;
    uint32_t needDEncoded;
    uint32_t indirectCountOffsetU32;
    uint32_t deterministic; // deterministicReductions: partial stores instead of float atomics
    float lossEpsilon;
    float huberDelta;
    float gradScale; // LossType external (split train API) only
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint32_t partialStride;
    uint32_t lossSlots;
    uint32_t qatActivations; // QAT: fake-quantize every layer input per sample
    uint32_t pad1;
    uint32_t pad2;
    uint32_t pad3;
};
static_assert(sizeof(TrainMlpPC) == 96);

struct FakeQuantPC {
    uint32_t numLayers;
    uint32_t netParamOffset;
    uint32_t totalRows;
    uint32_t useBias;
};

struct OrderedReducePC {
    uint32_t paramCount;
    uint32_t netParamOffset;
    uint32_t splitK;
    uint32_t lossSlots;
    uint32_t partialStride;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct OptimStepPC {
    uint32_t paramCount;
    uint32_t netParamOffset;
    uint32_t optimizerType;
    uint32_t useWeightMask;
    uint32_t emaEnabled;
    uint32_t syncFp16;
    uint32_t stepSlot; // kTrainStateMlpStep / kTrainStateEncStep: the step count lives on the GPU
    uint32_t emaBiasWarmup;
    float learningRate;
    float beta1;
    float beta2;
    float epsilon;
    float momentum;
    float weightDecay;
    float pad0;
    float emaDecay;
};

struct ScanPC {
    uint32_t paramCount;
    uint32_t netParamOffset;
    uint32_t pad0;
    uint32_t pad1;
};

struct BeginStepPC {
    uint32_t useIndirectCount;
    uint32_t directCount;
    uint32_t maxSamples;
    uint32_t countOffsetU32;
    uint32_t dynamicLossScale;
    uint32_t hasEncodingParams;
    uint32_t pad0;
    uint32_t pad1;
};

struct QuantizeInt8PC {
    uint32_t numLayers;
    uint32_t netMlpParamOffset;
    uint32_t netQuantWeightByteOffset;
    uint32_t netQuantScaleOffset;
};

struct SyncCoopPC {
    uint32_t numLayers;
    uint32_t netSrcParamOffset;
    uint32_t netDstWeightHalfOffset;
    uint32_t netDstBiasHalfOffset;
    uint32_t totalPaddedWeightElems;
    uint32_t totalPaddedBiasElems;
    uint32_t pad0;
    uint32_t pad1;
};

struct CoopMatPC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t inputDim;
    uint32_t paddedInputDim;
    uint32_t hiddenWidth;
    uint32_t outputDim;
    uint32_t numLayers;
    uint32_t netWeightHalfOffset;
    uint32_t netBiasHalfOffset;
    uint32_t netMlpParamOffset;
    uint32_t lossType;
    uint32_t needDEncoded;
    uint32_t splitK;
    uint32_t indirectCountOffsetU32;
    uint32_t layerStrideSamples; // sample stride of the per-layer activation caches (coopMaxTrainSamples)
    float lossEpsilon;
    float huberDelta;
    uint32_t deterministic;      // deterministicReductions: partial stores instead of float atomics
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint32_t actStride;          // max(hidden, align16(outputDim), 16): row stride of the half caches
    float gradScale;             // external-gradient scale (LossType::External), else unused
    uint32_t partialStride;      // deterministic mode: floats per split-K slice
    uint32_t lossSlots;          // deterministic mode: loss partial slots before the first slice
};
static_assert(sizeof(CoopMatPC) == 104);

struct CoopVecInferPC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t inputDim;
    uint32_t paddedInputDim;
    uint32_t hiddenWidth;
    uint32_t outputDim;
    uint32_t numLayers;
    uint32_t netRowMajorWeightHalfOff;
    uint32_t netOptWeightByteOff;
    uint32_t netBiasHalfOff;
    uint32_t useOptimalLayout;
    uint32_t indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

struct FusedCoopVecPC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t rawInputDim;
    uint32_t encodedDim;
    uint32_t paddedInputDim;
    uint32_t sliceCount;
    uint32_t netEncBaseOffset;
    uint32_t hiddenWidth;
    uint32_t outputDim;
    uint32_t numLayers;
    uint32_t netRowMajorWeightHalfOff;
    uint32_t netOptWeightByteOff;
    uint32_t netBiasHalfOff;
    uint32_t useOptimalLayout;
    uint32_t indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint32_t pad0;
};

struct FusedCoopMatPC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t rawInputDim;
    uint32_t encodedDim;
    uint32_t paddedInputDim;
    uint32_t sliceCount;
    uint32_t netEncBaseOffset;
    uint32_t hiddenWidth;
    uint32_t outputDim;
    uint32_t numLayers;
    uint32_t netWeightHalfOffset;
    uint32_t netBiasHalfOffset;
    uint32_t indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint32_t actStride;
};

struct FusedUniversalPC {
    uint32_t sampleCount;
    uint32_t useIndirectCount;
    uint32_t maxSamples;
    uint32_t rawInputDim;
    uint32_t encodedDim;
    uint32_t sliceCount;
    uint32_t netEncBaseOffset;
    uint32_t outputDim;
    uint32_t numLayers;
    uint32_t netMlpParamOffset;
    uint32_t netQuantWeightByteOffset;
    uint32_t netQuantScaleOffset;
    uint32_t indirectCountOffsetU32;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

#define CYNNL_TRY(expr)                             do {                                                if (::cynnl::Status st_ = (expr); !st_.ok()) {             return st_;                                  }                                           } while (0)

Status flattenEncoding(const EncodingConfig& cfg,
                       uint32_t baseInputOffset,
                       uint32_t& curOutOffset,
                       uint64_t& curParamOffset,
                       std::vector<GpuEncodingSliceDesc>& outSlices,
                       std::vector<GpuGridLevelDesc>& outLevels) {
    if (cfg.type == EncodingType::Composite) {
        const uint32_t startOut = curOutOffset;
        for (const auto& sl : cfg.slices) {
            if (auto st = flattenEncoding(sl.config, baseInputOffset + sl.inputOffset,
                                          curOutOffset, curParamOffset, outSlices, outLevels); !st.ok()) {
                return st;
            }
        }
        const uint32_t rawSpan = curOutOffset - startOut;
        if (cfg.alignOutputTo16) {
            curOutOffset = startOut + alignUp16(rawSpan);
        }
        return Status::success();
    }

    auto encRes = createEncoding(cfg);
    if (!encRes.ok()) return encRes.status();
    const auto& enc = *encRes.value();

    GpuEncodingSliceDesc d{};
    d.type = static_cast<uint32_t>(cfg.type);
    d.inputOffset = baseInputOffset;
    d.inputDim = enc.inputDim();
    d.outOffset = curOutOffset;
    d.outDim = enc.outputDim();
    d.paramOffset = static_cast<uint32_t>(curParamOffset);
    d.levelOffset = static_cast<uint32_t>(outLevels.size());

    switch (cfg.type) {
    case EncodingType::Identity:
        break;
    case EncodingType::Frequency:
    case EncodingType::TriangleWave:
        d.numLevelsOrFreqs = cfg.numFrequencies;
        d.auxFlagOrFeatures = cfg.includeIdentity ? 1u : 0u;
        break;
    case EncodingType::OneBlob:
        d.numLevelsOrFreqs = cfg.numBins;
        break;
    case EncodingType::SphericalHarmonics:
        d.numLevelsOrFreqs = cfg.shDegree;
        d.auxFlagOrFeatures = cfg.normalizeInput ? 1u : 0u;
        break;
    case EncodingType::MultiResGrid2D:
    case EncodingType::MultiResHashGrid3D:
        d.numLevelsOrFreqs = cfg.numLevels;
        d.auxFlagOrFeatures = cfg.featuresPerLevel;
        for (const auto& lvl : enc.gridLevels()) {
            outLevels.push_back(GpuGridLevelDesc{
                .resolution = lvl.resolution,
                .entryCount = lvl.entryCount,
                .paramOffset = lvl.paramOffset,
                .isDense = lvl.isDense ? 1u : 0u
            });
        }
        break;
    default:
        break;
    }

    outSlices.push_back(d);
    curOutOffset += enc.outputDim();
    curParamOffset += enc.paramCount();
    return Status::success();
}

} // namespace

// ===========================================================================
// VkNetwork::Impl
// ===========================================================================
struct VkNetwork::Impl {
    VkContext ctxHandle{};         // shared handle (v0.3): no dangling pointer after a host move
    const VkContext* ctx = nullptr; // == &ctxHandle (Impl is heap-allocated and never moved)
    DescriptorArena arena;
    uint32_t maxFramesInFlight = 3;
    uint32_t countOffsetU32 = 0;    // uint32 index of the indirect count inside the bound count slice
    uint32_t lastTrainedNetwork = 0;
    SyncScope sync{};

    // Entry barrier of every public record*: the caller's scope plus CyNNL's own compute/transfer work.
    void entryBarrier(VkCommandBuffer cmd) const noexcept {
        ctx->memoryBarrier(cmd,
                           sync.entrySrcStage | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           sync.entrySrcAccess | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                               VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                           VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                               VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                               VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }
    // Optional exit barrier (SyncScope::emitExitBarrier), only after successfully recorded work.
    Status finish(VkCommandBuffer cmd, Status st) const noexcept {
        if (st.ok() && sync.emitExitBarrier) {
            ctx->memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                               VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               sync.exitDstStage, sync.exitDstAccess);
        }
        return st;
    }
    bool gradsNeedClear = true;     // gradients are cleared by the optimizer after the first step
    NetworkConfig cfg{};
    uint32_t maxInferBatchSize = 0;
    uint32_t maxTrainBatchSize = 0;
    uint32_t coopMaxTrainSamples = 0; // alignUp(maxTrainBatchSize, 32)
    bool enableTraining = true;
    bool enableFusedInference = true;
    ExecutionBackend inferBackend = ExecutionBackend::GpuFp16;
    ExecutionBackend trainBackend = ExecutionBackend::GpuFp16;
    bool useCoopVecOptimalLayout = false;
    uint64_t allocatedDeviceBytes = 0;

    uint32_t inputDim = 0;
    uint32_t encodedDim = 0;
    uint32_t paddedEncodedDim = 0;
    uint32_t outputDim = 0;
    uint32_t numLayers = 0;
    uint32_t sliceCount = 0;
    uint32_t totalMlpOutNeurons = 0;
    uint32_t maxCoopOutTiles = 1;
    uint32_t maxCoopInTiles = 1;
    uint32_t maxGridLevels = 1;

    uint32_t mlpParamsPerNet = 0;
    uint32_t mlpStrideFloats = 0;
    uint64_t encParamsPerNet = 0;
    uint64_t encStrideFloats = 0;

    uint32_t quantWeightStrideBytes = 0;
    uint32_t quantScaleStrideFloats = 0;

    uint32_t coopWeightHalfStride = 0;
    uint32_t coopBiasHalfStride = 0;
    uint32_t coopOptWeightByteStride = 0;
    std::vector<uint64_t> coopOptLayerSizes;

    std::vector<GpuLayerDesc> hostLayers;
    std::vector<GpuCoopLayerMeta> hostCoopLayers;

    ComputeKernel pipeIndirect;
    ComputeKernel pipeEncodeFwd;
    ComputeKernel pipeEncodeBwd;
    ComputeKernel pipeInferFp16;
    ComputeKernel pipeInferDp4a;
    ComputeKernel pipeTrainFwd;
    ComputeKernel pipeTrainBwd;
    ComputeKernel pipeTrainBwdDw;
    ComputeKernel pipeOptimAdamEma;
    ComputeKernel pipeScanNonFinite;
    ComputeKernel pipeBeginStep;
    ComputeKernel pipeReduceGrads;  // deterministicReductions
    ComputeKernel pipeFakeQuant;    // QAT: fake-quantized weight shadow
    ComputeKernel pipeReduceLoss;
    ComputeKernel pipeQuantizeInt8;
    ComputeKernel pipeSyncCoop;
    ComputeKernel pipeInferCoopMat;
    ComputeKernel pipeTrainFwdCoopMat;
    ComputeKernel pipeTrainBwdDxCoopMat;
    ComputeKernel pipeTrainBwdDwCoopMat;
    ComputeKernel pipeInferCoopVec;
    // v0.2 Fused single-pass inference pipelines
    ComputeKernel pipeInferFusedFp16;
    ComputeKernel pipeInferFusedDp4a;
    ComputeKernel pipeInferFusedCoopMat;
    ComputeKernel pipeInferFusedCoopVec;

    // Metadata buffers
    GpuBuffer slicesBuf;
    GpuBuffer gridLevelsBuf;
    GpuBuffer layersBuf;
    GpuBuffer coopLayersBuf;
    GpuBuffer weightMaskBuf;
    GpuBuffer dummyCountBuf;

    // MLP weight buffers
    GpuBuffer mlpMasterBuf;
    GpuBuffer mlpEmaBuf;
    GpuBuffer mlpFp16Buf;
    GpuBuffer mlpEmaFp16Buf;
    GpuBuffer mlpInt8WeightsBuf;
    GpuBuffer mlpInt8ScalesBuf;
    GpuBuffer mlpEmaInt8WeightsBuf;
    GpuBuffer mlpEmaInt8ScalesBuf;
    GpuBuffer mlpCoopWeightsBuf;
    GpuBuffer mlpEmaCoopWeightsBuf;
    GpuBuffer mlpCoopBiasesBuf;
    GpuBuffer mlpEmaCoopBiasesBuf;
    GpuBuffer mlpCoopVecOptBuf;
    GpuBuffer mlpEmaCoopVecOptBuf;

    // Encoding parameter buffers (FP32 master/EMA + v0.2 FP16 half2 packed for fast inference!)
    GpuBuffer encMasterBuf;
    GpuBuffer encEmaBuf;
    GpuBuffer encFp16Buf;
    GpuBuffer encEmaFp16Buf;

    // Optimizer & scratchpad buffers
    GpuBuffer mlpMomentMBuf;
    GpuBuffer mlpMomentVBuf;
    GpuBuffer encMomentMBuf;
    GpuBuffer encMomentVBuf;

    GpuBuffer encodedScratchBuf;
    GpuBuffer preActsBuf;
    GpuBuffer postActsBuf;
    GpuBuffer encodedHalfBuf;
    GpuBuffer preActsHalfBuf;
    GpuBuffer postActsHalfBuf;
    GpuBuffer dPreActsHalfBuf;
    GpuBuffer dEncodedBuf;
    GpuBuffer mlpGradsBuf;
    GpuBuffer encGradsBuf;
    GpuBuffer lossAccumBuf;     // per-network train state, kTrainStateStrideU32 words each
    bool deterministic = false;
    bool qat = false;           // cfg.qat.enabled on a training network (FP16 training backend)
    GpuBuffer mlpQatBuf;        // QAT: fake-quantized MLP weights + biases, same layout as mlpMasterBuf
    uint32_t lossSlots = 0;     // deterministic mode: loss partials per step (one per 32-sample group)
    GpuBuffer partialsBuf;      // deterministic mode: [lossSlots][64 x mlpStrideFloats] partials
    GpuBuffer trainOutputsBuf;  // compact FP32 [maxTrain][outputDim] forward outputs (external gradient API)
    GpuBuffer indirectCmdBuf;   // 64 bytes: [0]=wg64, [16]=wg32, [32]=wg16, [48]=wg64 x maxGridLevels

    template <size_t N, typename PC>
    Status bindKernel(ComputeKernel& k, VkCommandBuffer cmd, const std::array<BufferSlice, N>& bufs,
                      const PC& pc, BindingHint hint) {
        return k.bind(cmd, bufs, &pc, static_cast<uint32_t>(sizeof(PC)), &arena, hint);
    }

    [[nodiscard]] BufferSlice trainStateSlice(uint32_t networkId) const noexcept {
        return lossAccumBuf.slice(static_cast<VkDeviceSize>(networkId) * kTrainStateStrideU32 * sizeof(uint32_t),
                                  kTrainStateStrideU32 * sizeof(uint32_t));
    }

    Status checkNetworkId(uint32_t networkId) const;
    Status checkSlice(BufferSlice slice, uint64_t elems, const char* what) const;
    Status checkIo(BufferSlice in, uint32_t inDim, BufferSlice out, uint32_t outDim, uint32_t count,
                   uint32_t networkId) const;
    Status prepareCountSlice(BufferSlice& countBuf);
    Status recordInferChunk(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                            uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                            uint32_t maxSamples, bool useEmaWeights, uint32_t networkId);

    static void fillTrainStateWords(uint32_t* words, float lossScale, uint32_t goodSteps,
                                    uint32_t mlpStep, uint32_t encStep) noexcept {
        std::fill(words, words + kTrainStateStrideU32, 0u);
        const float scale = std::max(lossScale, 1e-12f);
        const float inv = 1.0f / scale;
        std::memcpy(&words[kTrainStateLossScale], &scale, sizeof(float));
        std::memcpy(&words[kTrainStateInvScale], &inv, sizeof(float));
        words[kTrainStateGoodSteps] = goodSteps;
        words[kTrainStateMlpStep] = mlpStep;
        words[kTrainStateEncStep] = encStep;
    }

    [[nodiscard]] uint32_t coopActStride() const noexcept {
        return std::max({cfg.mlp.hiddenWidth, alignUp16(outputDim), 16u});
    }

    // Builds the 4 indirect commands (wg64, wg32, wg16, wg64 x levels) in one dispatch.
    Status recordBuildIndirect(VkCommandBuffer cmd, BufferSlice countBuf, uint32_t maxSamples) {
        const std::array<BufferSlice, 2> bufs = {countBuf, indirectCmdBuf.slice(0, 64)};
        IndirectDispatchPC pc{maxSamples, countOffsetU32, effectiveMaxGroupCountX(ctx->limits()), maxGridLevels};
        CYNNL_TRY(bindKernel(pipeIndirect, cmd, bufs, pc, BindingHint::Transient));
        ctx->table().vkCmdDispatch(cmd, 1, 1, 1);
        return Status::success();
    }

    Status recordSyncCoopWeights(VkCommandBuffer cmd, uint32_t networkId, bool forEma) {
        if (!pipeSyncCoop.valid()) return Status::success();
        const std::array<BufferSlice, 4> bufs = {
            coopLayersBuf.slice(),
            forEma ? mlpEmaBuf.slice() : mlpMasterBuf.slice(),
            forEma ? mlpEmaCoopWeightsBuf.slice() : mlpCoopWeightsBuf.slice(),
            forEma ? mlpEmaCoopBiasesBuf.slice() : mlpCoopBiasesBuf.slice()
        };

        SyncCoopPC pc{};
        pc.numLayers = numLayers;
        pc.netSrcParamOffset = networkId * mlpStrideFloats;
        pc.netDstWeightHalfOffset = networkId * coopWeightHalfStride;
        pc.netDstBiasHalfOffset = networkId * coopBiasHalfStride;
        pc.totalPaddedWeightElems = coopWeightHalfStride;
        pc.totalPaddedBiasElems = coopBiasHalfStride;

        CYNNL_TRY(bindKernel(pipeSyncCoop, cmd, bufs, pc, BindingHint::Static));
        const uint32_t maxElems = std::max(coopWeightHalfStride, coopBiasHalfStride);
        cynnl::vk::dispatchLinear(*ctx, cmd, (maxElems + 63u) / 64u);
        return Status::success();
    }

    Status recordConvertCoopVecOptimal(VkCommandBuffer cmd, uint32_t networkId, bool forEma) {
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        if (!useCoopVecOptimalLayout || ctx->table().vkCmdConvertCooperativeVectorMatrixNV == nullptr) {
            return Status::success();
        }
        const GpuBuffer& srcBuf = forEma ? mlpEmaCoopWeightsBuf : mlpCoopWeightsBuf;
        const GpuBuffer& dstBuf = forEma ? mlpEmaCoopVecOptBuf : mlpCoopVecOptBuf;
        if (srcBuf.deviceAddress() == 0 || dstBuf.deviceAddress() == 0) {
            return Status::success();
        }

        std::vector<VkConvertCooperativeVectorMatrixInfoNV> infos(numLayers);
        std::vector<size_t> dstSizes(numLayers);
        for (uint32_t l = 0; l < numLayers; ++l) {
            const auto& m = hostCoopLayers[l];
            dstSizes[l] = static_cast<size_t>(coopOptLayerSizes[l]);

            VkConvertCooperativeVectorMatrixInfoNV ci{
                VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
            ci.srcSize = static_cast<size_t>(m.paddedOut) * m.paddedIn * sizeof(uint16_t);
            ci.srcData.deviceAddress = srcBuf.deviceAddress() +
                static_cast<VkDeviceAddress>(networkId * coopWeightHalfStride + m.dstWeightHalfOff) * sizeof(uint16_t);
            ci.pDstSize = &dstSizes[l];
            ci.dstData.deviceAddress = dstBuf.deviceAddress() +
                static_cast<VkDeviceAddress>(networkId * coopOptWeightByteStride + m.optWeightByteOff);
            ci.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            ci.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            ci.numRows = m.paddedOut;
            ci.numColumns = m.paddedIn;
            ci.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
            ci.srcStride = static_cast<size_t>(m.paddedIn) * sizeof(uint16_t);
            ci.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
            ci.dstStride = 0;
            infos[l] = ci;
        }

        // The conversion runs in its own pipeline stage (CONVERT_COOPERATIVE_VECTOR_MATRIX_NV): order it
        // after the compute writes of the row-major copy and before any later reader, whatever stage.
        ctx->memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        ctx->table().vkCmdConvertCooperativeVectorMatrixNV(cmd, numLayers, infos.data());
        ctx->memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
#else
        (void)cmd; (void)networkId; (void)forEma;
#endif
        return Status::success();
    }

    Status recordEncodeInternal(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                              uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                              uint32_t maxSamples, bool useEmaWeights, uint32_t networkId) {
        const auto& tbl = ctx->table();
        const bool useEma = useEmaWeights && cfg.ema.enabled;
        const std::array<BufferSlice, 6> bufs = {
            slicesBuf.slice(),
            gridLevelsBuf.slice(),
            inBuf,
            useEma ? encEmaBuf.slice() : encMasterBuf.slice(),
            outBuf,
            isIndirect ? countBuf : dummyCountBuf.slice()
        };

        EncodePC pc{};
        pc.sampleCount = sampleCount;
        pc.useIndirectCount = isIndirect ? 1u : 0u;
        pc.maxSamples = maxSamples;
        pc.inputDim = inputDim;
        pc.encodedDim = encodedDim;
        pc.sliceCount = sliceCount;
        pc.netEncBaseOffset = static_cast<uint32_t>(networkId * encStrideFloats);
        pc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;

        CYNNL_TRY(bindKernel(pipeEncodeFwd, cmd, bufs, pc, BindingHint::Transient));

        if (isIndirect) {
            tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
        } else {
            cynnl::vk::dispatchLinear(*ctx, cmd, (sampleCount + 63u) / 64u);
        }
        return Status::success();
    }

    // v0.2: Single-pass FUSED Encoding (FP16 half2) + MLP Inference (zero VRAM round-trip!)
    Status recordFusedInferInternal(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                                  uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                                  uint32_t maxSamples, bool useEmaWeights, uint32_t networkId) {
        const auto& tbl = ctx->table();
        const bool useEma = useEmaWeights && cfg.ema.enabled;
        const BufferSlice encFp16Slice = useEma ? encEmaFp16Buf.slice() : encFp16Buf.slice();

        if (inferBackend == ExecutionBackend::GpuCoopVec && pipeInferFusedCoopVec.valid()) {
            const BufferSlice wSlice = useCoopVecOptimalLayout
                ? (useEma ? mlpEmaCoopVecOptBuf.slice() : mlpCoopVecOptBuf.slice())
                : (useEma ? mlpEmaCoopWeightsBuf.slice() : mlpCoopWeightsBuf.slice());
            const std::array<BufferSlice, 9> bufs = {
                slicesBuf.slice(),
                gridLevelsBuf.slice(),
                encFp16Slice,
                coopLayersBuf.slice(),
                wSlice,
                useEma ? mlpEmaCoopBiasesBuf.slice() : mlpCoopBiasesBuf.slice(),
                inBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            FusedCoopVecPC pc{};
            pc.sampleCount = sampleCount;
            pc.useIndirectCount = isIndirect ? 1u : 0u;
            pc.maxSamples = maxSamples;
            pc.rawInputDim = inputDim;
            pc.encodedDim = encodedDim;
            pc.paddedInputDim = paddedEncodedDim;
            pc.sliceCount = sliceCount;
            pc.netEncBaseOffset = static_cast<uint32_t>(networkId * encStrideFloats);
            pc.hiddenWidth = cfg.mlp.hiddenWidth;
            pc.outputDim = outputDim;
            pc.numLayers = numLayers;
            pc.netRowMajorWeightHalfOff = networkId * coopWeightHalfStride;
            pc.netOptWeightByteOff = networkId * coopOptWeightByteStride;
            pc.netBiasHalfOff = networkId * coopBiasHalfStride;
            pc.useOptimalLayout = useCoopVecOptimalLayout ? 1u : 0u;
            pc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            CYNNL_TRY(bindKernel(pipeInferFusedCoopVec, cmd, bufs, pc, BindingHint::Transient));
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
            } else {
                cynnl::vk::dispatchLinear(*ctx, cmd, (sampleCount + 63u) / 64u);
            }
            return Status::success();
        }

        if (inferBackend == ExecutionBackend::GpuCoopMat && pipeInferFusedCoopMat.valid()) {
            const std::array<BufferSlice, 9> bufs = {
                slicesBuf.slice(),
                gridLevelsBuf.slice(),
                encFp16Slice,
                coopLayersBuf.slice(),
                useEma ? mlpEmaCoopWeightsBuf.slice() : mlpCoopWeightsBuf.slice(),
                useEma ? mlpEmaCoopBiasesBuf.slice() : mlpCoopBiasesBuf.slice(),
                inBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            FusedCoopMatPC pc{};
            pc.sampleCount = sampleCount;
            pc.useIndirectCount = isIndirect ? 1u : 0u;
            pc.maxSamples = maxSamples;
            pc.rawInputDim = inputDim;
            pc.encodedDim = encodedDim;
            pc.paddedInputDim = paddedEncodedDim;
            pc.sliceCount = sliceCount;
            pc.netEncBaseOffset = static_cast<uint32_t>(networkId * encStrideFloats);
            pc.hiddenWidth = cfg.mlp.hiddenWidth;
            pc.outputDim = outputDim;
            pc.numLayers = numLayers;
            pc.netWeightHalfOffset = networkId * coopWeightHalfStride;
            pc.netBiasHalfOffset = networkId * coopBiasHalfStride;
            pc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;
            pc.actStride = coopActStride();

            CYNNL_TRY(bindKernel(pipeInferFusedCoopMat, cmd, bufs, pc, BindingHint::Transient));
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16); // wgSize = 32
            } else {
                cynnl::vk::dispatchLinear(*ctx, cmd, (sampleCount + 31u) / 32u);
            }
            return Status::success();
        }

        // Universal Fused FP16 or DP4a
        FusedUniversalPC pc{};
        pc.sampleCount = sampleCount;
        pc.useIndirectCount = isIndirect ? 1u : 0u;
        pc.maxSamples = maxSamples;
        pc.rawInputDim = inputDim;
        pc.encodedDim = encodedDim;
        pc.sliceCount = sliceCount;
        pc.netEncBaseOffset = static_cast<uint32_t>(networkId * encStrideFloats);
        pc.outputDim = outputDim;
        pc.numLayers = numLayers;
        pc.netMlpParamOffset = networkId * mlpStrideFloats;
        pc.netQuantWeightByteOffset = networkId * quantWeightStrideBytes;
        pc.netQuantScaleOffset = networkId * quantScaleStrideFloats;
        pc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
        pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
        pc.softplusBeta = cfg.mlp.softplusBeta;
        pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

        if (inferBackend == ExecutionBackend::GpuDp4a && pipeInferFusedDp4a.valid()) {
            const std::array<BufferSlice, 11> bufs = {
                slicesBuf.slice(),
                gridLevelsBuf.slice(),
                encFp16Slice,
                layersBuf.slice(),
                useEma ? mlpEmaFp16Buf.slice() : mlpFp16Buf.slice(),
                inBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice(),
                useEma ? mlpEmaInt8WeightsBuf.slice() : mlpInt8WeightsBuf.slice(),
                useEma ? mlpEmaInt8ScalesBuf.slice() : mlpInt8ScalesBuf.slice(),
                useEma ? mlpEmaBuf.slice() : mlpMasterBuf.slice()
            };

            CYNNL_TRY(bindKernel(pipeInferFusedDp4a, cmd, bufs, pc, BindingHint::Transient));
        } else {
            const std::array<BufferSlice, 8> bufs = {
                slicesBuf.slice(),
                gridLevelsBuf.slice(),
                encFp16Slice,
                layersBuf.slice(),
                useEma ? mlpEmaFp16Buf.slice() : mlpFp16Buf.slice(),
                inBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            CYNNL_TRY(bindKernel(pipeInferFusedFp16, cmd, bufs, pc, BindingHint::Transient));
        }

        if (isIndirect) {
            tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
        } else {
            cynnl::vk::dispatchLinear(*ctx, cmd, (sampleCount + 63u) / 64u);
        }
        return Status::success();
    }

    Status recordMlpInferInternal(VkCommandBuffer cmd, BufferSlice encodedBuf, BufferSlice outBuf,
                                uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                                uint32_t maxSamples, bool useEmaWeights, uint32_t networkId) {
        const auto& tbl = ctx->table();
        const bool useEma = useEmaWeights && cfg.ema.enabled;

        if (inferBackend == ExecutionBackend::GpuCoopVec && pipeInferCoopVec.valid()) {
            const BufferSlice wSlice = useCoopVecOptimalLayout
                ? (useEma ? mlpEmaCoopVecOptBuf.slice() : mlpCoopVecOptBuf.slice())
                : (useEma ? mlpEmaCoopWeightsBuf.slice() : mlpCoopWeightsBuf.slice());
            const std::array<BufferSlice, 6> bufs = {
                coopLayersBuf.slice(),
                wSlice,
                useEma ? mlpEmaCoopBiasesBuf.slice() : mlpCoopBiasesBuf.slice(),
                encodedBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            CoopVecInferPC pc{};
            pc.sampleCount = sampleCount;
            pc.useIndirectCount = isIndirect ? 1u : 0u;
            pc.maxSamples = maxSamples;
            pc.inputDim = encodedDim;
            pc.paddedInputDim = paddedEncodedDim;
            pc.hiddenWidth = cfg.mlp.hiddenWidth;
            pc.outputDim = outputDim;
            pc.numLayers = numLayers;
            pc.netRowMajorWeightHalfOff = networkId * coopWeightHalfStride;
            pc.netOptWeightByteOff = networkId * coopOptWeightByteStride;
            pc.netBiasHalfOff = networkId * coopBiasHalfStride;
            pc.useOptimalLayout = useCoopVecOptimalLayout ? 1u : 0u;
            pc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            CYNNL_TRY(bindKernel(pipeInferCoopVec, cmd, bufs, pc, BindingHint::Transient));
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
            } else {
                cynnl::vk::dispatchLinear(*ctx, cmd, (sampleCount + 63u) / 64u);
            }
            return Status::success();
        }

        if (inferBackend == ExecutionBackend::GpuCoopMat && pipeInferCoopMat.valid()) {
            const std::array<BufferSlice, 13> bufs = {
                coopLayersBuf.slice(),
                useEma ? mlpEmaCoopWeightsBuf.slice() : mlpCoopWeightsBuf.slice(),
                useEma ? mlpEmaCoopBiasesBuf.slice() : mlpCoopBiasesBuf.slice(),
                encodedBuf,
                outBuf,
                dummyCountBuf.slice(),
                encodedHalfBuf.slice(),
                preActsHalfBuf.slice(),
                postActsHalfBuf.slice(),
                dPreActsHalfBuf.slice(),
                mlpGradsBuf.slice(),
                trainStateSlice(0),
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            CoopMatPC pc{};
            pc.sampleCount = sampleCount;
            pc.useIndirectCount = isIndirect ? 1u : 0u;
            pc.maxSamples = maxSamples;
            pc.inputDim = encodedDim;
            pc.paddedInputDim = paddedEncodedDim;
            pc.hiddenWidth = cfg.mlp.hiddenWidth;
            pc.outputDim = outputDim;
            pc.numLayers = numLayers;
            pc.netWeightHalfOffset = networkId * coopWeightHalfStride;
            pc.netBiasHalfOffset = networkId * coopBiasHalfStride;
            pc.netMlpParamOffset = networkId * mlpStrideFloats;
            pc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
            pc.layerStrideSamples = 0u;
            pc.actStride = coopActStride();
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            CYNNL_TRY(bindKernel(pipeInferCoopMat, cmd, bufs, pc, BindingHint::Transient));
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16); // wgSize = 32
            } else {
                cynnl::vk::dispatchLinear(*ctx, cmd, (sampleCount + 31u) / 32u);
            }
            return Status::success();
        }

        // Universal FP16 or DP4a
        MlpInferPC pc{};
        pc.sampleCount = sampleCount;
        pc.useIndirectCount = isIndirect ? 1u : 0u;
        pc.maxSamples = maxSamples;
        pc.inputDim = encodedDim;
        pc.outputDim = outputDim;
        pc.numLayers = numLayers;
        pc.netMlpParamOffset = networkId * mlpStrideFloats;
        pc.netQuantWeightByteOffset = networkId * quantWeightStrideBytes;
        pc.netQuantScaleOffset = networkId * quantScaleStrideFloats;
        pc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
        pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
        pc.softplusBeta = cfg.mlp.softplusBeta;
        pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

        if (inferBackend == ExecutionBackend::GpuDp4a && pipeInferDp4a.valid()) {
            const std::array<BufferSlice, 8> bufs = {
                layersBuf.slice(),
                useEma ? mlpEmaFp16Buf.slice() : mlpFp16Buf.slice(),
                encodedBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice(),
                useEma ? mlpEmaInt8WeightsBuf.slice() : mlpInt8WeightsBuf.slice(),
                useEma ? mlpEmaInt8ScalesBuf.slice() : mlpInt8ScalesBuf.slice(),
                useEma ? mlpEmaBuf.slice() : mlpMasterBuf.slice()
            };

            CYNNL_TRY(bindKernel(pipeInferDp4a, cmd, bufs, pc, BindingHint::Transient));
        } else {
            const std::array<BufferSlice, 5> bufs = {
                layersBuf.slice(),
                useEma ? mlpEmaFp16Buf.slice() : mlpFp16Buf.slice(),
                encodedBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            CYNNL_TRY(bindKernel(pipeInferFp16, cmd, bufs, pc, BindingHint::Transient));
        }

        if (isIndirect) {
            tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
        } else {
            cynnl::vk::dispatchLinear(*ctx, cmd, (sampleCount + 63u) / 64u);
        }
        return Status::success();
    }

    Status recordQuantizeInt8(VkCommandBuffer cmd, uint32_t networkId, bool forEma) {
        const std::array<BufferSlice, 4> bufs = {
            layersBuf.slice(),
            forEma ? mlpEmaBuf.slice() : mlpMasterBuf.slice(),
            forEma ? mlpEmaInt8WeightsBuf.slice() : mlpInt8WeightsBuf.slice(),
            forEma ? mlpEmaInt8ScalesBuf.slice() : mlpInt8ScalesBuf.slice()
        };

        QuantizeInt8PC pc{};
        pc.numLayers = numLayers;
        pc.netMlpParamOffset = networkId * mlpStrideFloats;
        pc.netQuantWeightByteOffset = networkId * quantWeightStrideBytes;
        pc.netQuantScaleOffset = networkId * quantScaleStrideFloats;

        CYNNL_TRY(bindKernel(pipeQuantizeInt8, cmd, bufs, pc, BindingHint::Static));
        cynnl::vk::dispatchLinear(*ctx, cmd, (totalMlpOutNeurons + 63u) / 64u);
        return Status::success();
    }

    // Full: forward + loss + backward + optimizer. Forward/Backward: the split train API (v0.3), where
    // the host supplies dL/dOutput (`targetBuf`) between the two phases and Forward writes the outputs
    // to `outputsBuf` (compact FP32 [count][outputDim]).
    enum class TrainPhase : uint32_t { Full, Forward, Backward };

    Status recordTrainInternal(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice targetBuf,
                               uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                               uint32_t maxSamples, uint32_t networkId,
                               TrainPhase phase = TrainPhase::Full, BufferSlice outputsBuf = {},
                               float gradScale = 1.0f) {
        if (!enableTraining || maxTrainBatchSize == 0u) return Status::success();
        const bool external = (phase != TrainPhase::Full);
        const bool doForward = (phase != TrainPhase::Backward);
        const bool doBackward = (phase != TrainPhase::Forward);
        const uint32_t lossType = external ? kLossExternal : static_cast<uint32_t>(cfg.loss);

        const auto& tbl = ctx->table();
        const uint32_t cappedMax = std::min(maxSamples, maxTrainBatchSize);
        const uint32_t effectiveDirectCount = std::min(sampleCount, maxTrainBatchSize);
        const bool useCoopMatTrain =
            (trainBackend == ExecutionBackend::GpuCoopMat) &&
            (pipeTrainFwdCoopMat.valid());

        const BufferSlice stateSlice = trainStateSlice(networkId);
        lastTrainedNetwork = networkId;

        // 1. Reset the loss word. Gradients are cleared by the optimizer pass of the previous step
        //    (only the very first step needs a full clear).
        if (doForward) {
            tbl.vkCmdFillBuffer(cmd, stateSlice.buffer, stateSlice.offset + kTrainStateLoss * sizeof(uint32_t),
                                sizeof(uint32_t), 0u);
        }
        if (deterministic && doBackward) {
            tbl.vkCmdFillBuffer(cmd, partialsBuf.handle(), 0, VK_WHOLE_SIZE, 0u); // empty splits read 0
        }
        if (gradsNeedClear) {
            tbl.vkCmdFillBuffer(cmd, mlpGradsBuf.handle(), 0, VK_WHOLE_SIZE, 0u);
            if (encParamsPerNet > 0) tbl.vkCmdFillBuffer(cmd, encGradsBuf.handle(), 0, VK_WHOLE_SIZE, 0u);
            gradsNeedClear = false;
        }

        if (isIndirect) {
            ctx->barrierAllComputeTransfer(cmd);
            CYNNL_TRY(recordBuildIndirect(cmd, countBuf, cappedMax));
        }
        ctx->barrierAllComputeTransfer(cmd);

        // 2. Encode forward (into train-sized encodedScratchBuf)
        if (doForward) {
            CYNNL_TRY(recordEncodeInternal(cmd, inBuf, encodedScratchBuf.slice(), effectiveDirectCount,
                                           isIndirect, countBuf, cappedMax, false, networkId));
            ctx->barrierComputeToCompute(cmd);
        }

        // 3 & 4. MLP Forward + Loss + Backward (CoopMat Tensor Cores OR universal FP16)
        uint32_t usedSplitK = 1u;
        if (useCoopMatTrain) {
            const uint32_t splitK = (effectiveDirectCount >= 8192u || isIndirect || deterministic) ? 64u
                                  : ((effectiveDirectCount >= 1024u) ? 16u : 1u);

            CoopMatPC cpc{};
            cpc.sampleCount = effectiveDirectCount;
            cpc.useIndirectCount = isIndirect ? 1u : 0u;
            cpc.maxSamples = cappedMax;
            cpc.layerStrideSamples = coopMaxTrainSamples;
            cpc.actStride = coopActStride();
            cpc.inputDim = encodedDim;
            cpc.paddedInputDim = paddedEncodedDim;
            cpc.hiddenWidth = cfg.mlp.hiddenWidth;
            cpc.outputDim = outputDim;
            cpc.numLayers = numLayers;
            cpc.netWeightHalfOffset = networkId * coopWeightHalfStride;
            cpc.netBiasHalfOffset = networkId * coopBiasHalfStride;
            cpc.netMlpParamOffset = networkId * mlpStrideFloats;
            cpc.lossType = lossType;
            cpc.gradScale = gradScale;
            cpc.needDEncoded = (encParamsPerNet > 0) ? 1u : 0u;
            cpc.splitK = splitK;
            cpc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
            cpc.lossEpsilon = cfg.lossEpsilon;
            cpc.huberDelta = cfg.huberDelta;
            cpc.deterministic = deterministic ? 1u : 0u;
            cpc.partialStride = mlpStrideFloats;
            cpc.lossSlots = lossSlots;
            cpc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            cpc.softplusBeta = cfg.mlp.softplusBeta;
            cpc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            const std::array<BufferSlice, 14> cmBufs = {
                coopLayersBuf.slice(),
                mlpCoopWeightsBuf.slice(),
                mlpCoopBiasesBuf.slice(),
                encodedScratchBuf.slice(),
                dEncodedBuf.slice(),
                targetBuf,
                encodedHalfBuf.slice(),
                preActsHalfBuf.slice(),
                postActsHalfBuf.slice(),
                dPreActsHalfBuf.slice(),
                mlpGradsBuf.slice(),
                stateSlice,
                isIndirect ? countBuf : dummyCountBuf.slice(),
                partialsBuf.slice()
            };
            usedSplitK = splitK;

            // 3a. CoopMat Fused Forward (binding 4 receives the outputs in the split API)
            if (doForward) {
                auto fwdBufs = cmBufs;
                if (external) fwdBufs[4] = outputsBuf;
                CYNNL_TRY(bindKernel(pipeTrainFwdCoopMat, cmd, fwdBufs, cpc, BindingHint::Transient));
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16);
                } else {
                    cynnl::vk::dispatchLinear(*ctx, cmd, (effectiveDirectCount + 31u) / 32u);
                }
                ctx->barrierComputeToCompute(cmd);
            }
            if (!doBackward) return Status::success();

            // 4a. CoopMat Fused Loss + Backward dX
            {
                CYNNL_TRY(bindKernel(pipeTrainBwdDxCoopMat, cmd, cmBufs, cpc, BindingHint::Transient));
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16);
                } else {
                    cynnl::vk::dispatchLinear(*ctx, cmd, (effectiveDirectCount + 31u) / 32u);
                }
            }
            ctx->barrierComputeToCompute(cmd);

            // 4b. CoopMat Split-K 32x32 Register-Tiled Backward dW & dB
            {
                CYNNL_TRY(bindKernel(pipeTrainBwdDwCoopMat, cmd, cmBufs, cpc, BindingHint::Transient));
                const uint32_t dwBlocksX = (maxCoopOutTiles + 1u) / 2u;
                const uint32_t dwBlocksY = (maxCoopInTiles + 1u) / 2u;
                tbl.vkCmdDispatch(cmd, dwBlocksX, dwBlocksY, numLayers * splitK);
            }
        } else {
            TrainMlpPC tpc{};
            tpc.sampleCount = effectiveDirectCount;
            tpc.useIndirectCount = isIndirect ? 1u : 0u;
            tpc.maxSamples = cappedMax;
            tpc.inputDim = encodedDim;
            tpc.hiddenWidth = cfg.mlp.hiddenWidth;
            tpc.outputDim = outputDim;
            tpc.numLayers = numLayers;
            tpc.netMlpParamOffset = networkId * mlpStrideFloats;
            tpc.lossType = lossType;
            tpc.needDEncoded = (encParamsPerNet > 0) ? 1u : 0u;
            tpc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;
            tpc.lossEpsilon = cfg.lossEpsilon;
            tpc.huberDelta = cfg.huberDelta;
            tpc.gradScale = gradScale;
            tpc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            tpc.softplusBeta = cfg.mlp.softplusBeta;
            tpc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;
            tpc.deterministic = deterministic ? 1u : 0u;
            tpc.partialStride = mlpStrideFloats;
            tpc.lossSlots = lossSlots;
            tpc.qatActivations = (qat && cfg.qat.quantizeHiddenActivations) ? 1u : 0u;

            const std::array<BufferSlice, 11> trainBufs = {
                layersBuf.slice(),
                qat ? mlpQatBuf.slice() : mlpMasterBuf.slice(), // QAT: forward and dIn use fq(W)
                encodedScratchBuf.slice(),
                targetBuf,
                preActsBuf.slice(),
                postActsBuf.slice(),
                mlpGradsBuf.slice(),
                dEncodedBuf.slice(),
                stateSlice,
                isIndirect ? countBuf : dummyCountBuf.slice(),
                partialsBuf.slice()
            };

            if (doForward && qat) { // per-row fake-quantized weights of this network (STE: dW is unchanged)
                const std::array<BufferSlice, 3> fqBufs = {layersBuf.slice(), mlpMasterBuf.slice(), mlpQatBuf.slice()};
                uint32_t totalRows = 0;
                for (const auto& lay : hostLayers) totalRows += lay.outDim;
                const FakeQuantPC fpc{numLayers, networkId * mlpStrideFloats, totalRows, cfg.mlp.useBias ? 1u : 0u};
                CYNNL_TRY(bindKernel(pipeFakeQuant, cmd, fqBufs, fpc, BindingHint::Transient));
                cynnl::vk::dispatchLinear(*ctx, cmd, (totalRows + 63u) / 64u);
                ctx->barrierComputeToCompute(cmd);
            }
            if (doForward) { // binding 7 receives the outputs in the split API
                auto fwdBufs = trainBufs;
                if (external) fwdBufs[7] = outputsBuf;
                CYNNL_TRY(bindKernel(pipeTrainFwd, cmd, fwdBufs, tpc, BindingHint::Transient));
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
                } else {
                    cynnl::vk::dispatchLinear(*ctx, cmd, (effectiveDirectCount + 63u) / 64u);
                }
                ctx->barrierComputeToCompute(cmd);
            }
            if (!doBackward) return Status::success();

            {
                CYNNL_TRY(bindKernel(pipeTrainBwd, cmd, trainBufs, tpc, BindingHint::Transient));
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16); // wgSize = 32
                } else {
                    cynnl::vk::dispatchLinear(*ctx, cmd, (effectiveDirectCount + 31u) / 32u);
                }
            }
            ctx->barrierComputeToCompute(cmd);
            { // Split-K dW & dB: 32x32 tiles x (layers * splitK), >= 256 samples per group
                CYNNL_TRY(bindKernel(pipeTrainBwdDw, cmd, trainBufs, tpc, BindingHint::Transient));
                const uint32_t splitK = (isIndirect || deterministic) ? 64u
                                      : std::clamp((effectiveDirectCount + 255u) / 256u, 1u, 64u);
                usedSplitK = splitK;
                const uint32_t maxOut = std::max(cfg.mlp.hiddenWidth, outputDim);
                const uint32_t maxIn = std::max(encodedDim, cfg.mlp.hiddenWidth);
                tbl.vkCmdDispatch(cmd, (maxOut + 31u) / 32u, (maxIn + 31u) / 32u, numLayers * splitK);
            }
            ctx->barrierComputeToCompute(cmd);
        }

        // 4c. Deterministic mode: ordered reduction of the MLP gradient and loss partials.
        if (deterministic) {
            ctx->barrierComputeToCompute(cmd);
            const std::array<BufferSlice, 3> redBufs = {partialsBuf.slice(), mlpGradsBuf.slice(), stateSlice};
            OrderedReducePC rpc{};
            rpc.paramCount = mlpParamsPerNet;
            rpc.netParamOffset = networkId * mlpStrideFloats;
            rpc.splitK = usedSplitK;
            rpc.lossSlots = lossSlots;
            rpc.partialStride = mlpStrideFloats;
            CYNNL_TRY(bindKernel(pipeReduceGrads, cmd, redBufs, rpc, BindingHint::Transient));
            cynnl::vk::dispatchLinear(*ctx, cmd, (mlpParamsPerNet + 63u) / 64u);
            CYNNL_TRY(bindKernel(pipeReduceLoss, cmd, redBufs, rpc, BindingHint::Transient));
            tbl.vkCmdDispatch(cmd, 1, 1, 1);
            ctx->barrierComputeToCompute(cmd);
        }

        // 5. Encoding Backward (overlaps with CoopMat dW on GPU!)
        if (encParamsPerNet > 0) {
            const std::array<BufferSlice, 6> bwdBufs = {
                slicesBuf.slice(),
                gridLevelsBuf.slice(),
                inBuf,
                dEncodedBuf.slice(),
                encGradsBuf.slice(),
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            EncodePC epc{};
            epc.sampleCount = effectiveDirectCount;
            epc.useIndirectCount = isIndirect ? 1u : 0u;
            epc.maxSamples = cappedMax;
            epc.inputDim = inputDim;
            epc.encodedDim = encodedDim;
            epc.sliceCount = sliceCount;
            epc.netEncBaseOffset = static_cast<uint32_t>(networkId * encStrideFloats);
            epc.indirectCountOffsetU32 = isIndirect ? countOffsetU32 : 0u;

            CYNNL_TRY(bindKernel(pipeEncodeBwd, cmd, bwdBufs, epc, BindingHint::Transient));
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 48);
            } else {
                cynnl::vk::dispatchLinear(*ctx, cmd, (effectiveDirectCount + 63u) / 64u, maxGridLevels);
            }
        }
        ctx->barrierComputeToCompute(cmd);

        // 6. Step decision on the GPU: non-finite scan, then begin-step (sample count, loss scale,
        //    step counters). Mirrors cynnl::stepOptimizer; see optim_scan_nonfinite.slang and optim_begin_step.slang.
        {
            const std::array<BufferSlice, 2> scanBufs = {mlpGradsBuf.slice(), stateSlice};
            ScanPC spc{mlpParamsPerNet, networkId * mlpStrideFloats, 0u, 0u};
            CYNNL_TRY(bindKernel(pipeScanNonFinite, cmd, scanBufs, spc, BindingHint::Static));
            cynnl::vk::dispatchLinear(*ctx, cmd, (mlpParamsPerNet + 63u) / 64u);
            if (encParamsPerNet > 0) {
                const std::array<BufferSlice, 2> encScanBufs = {encGradsBuf.slice(), stateSlice};
                ScanPC epc2{static_cast<uint32_t>(encParamsPerNet),
                            static_cast<uint32_t>(networkId * encStrideFloats), 0u, 0u};
                CYNNL_TRY(bindKernel(pipeScanNonFinite, cmd, encScanBufs, epc2, BindingHint::Static));
                cynnl::vk::dispatchLinear(*ctx, cmd, (encParamsPerNet + 63u) / 64u);
            }
            ctx->barrierComputeToCompute(cmd);

            const std::array<BufferSlice, 2> beginBufs = {stateSlice, isIndirect ? countBuf : dummyCountBuf.slice()};
            BeginStepPC bpc{};
            bpc.useIndirectCount = isIndirect ? 1u : 0u;
            bpc.directCount = effectiveDirectCount;
            bpc.maxSamples = cappedMax;
            bpc.countOffsetU32 = isIndirect ? countOffsetU32 : 0u;
            bpc.dynamicLossScale = cfg.optimizer.dynamicLossScale ? 1u : 0u;
            bpc.hasEncodingParams = (encParamsPerNet > 0) ? 1u : 0u;
            CYNNL_TRY(bindKernel(pipeBeginStep, cmd, beginBufs, bpc, BindingHint::Transient));
            ctx->table().vkCmdDispatch(cmd, 1, 1, 1);
            ctx->barrierComputeToCompute(cmd);
        }

        // 7. Adam/SGD + EMA + FP16 sync (MLP, then encoding). Also clears the gradients.
        {
            const std::array<BufferSlice, 9> optBufs = {
                mlpMasterBuf.slice(),
                mlpEmaBuf.slice(),
                mlpGradsBuf.slice(),
                mlpMomentMBuf.slice(),
                mlpMomentVBuf.slice(),
                weightMaskBuf.slice(),
                mlpFp16Buf.slice(),
                mlpEmaFp16Buf.slice(),
                stateSlice
            };

            OptimStepPC opc{};
            opc.paramCount = mlpParamsPerNet;
            opc.netParamOffset = networkId * mlpStrideFloats;
            opc.optimizerType = static_cast<uint32_t>(cfg.optimizer.type);
            opc.useWeightMask = 1u;
            opc.emaEnabled = cfg.ema.enabled ? 1u : 0u;
            opc.syncFp16 = 1u;
            opc.stepSlot = kTrainStateMlpStep;
            opc.emaBiasWarmup = cfg.ema.biasCorrectedWarmup ? 1u : 0u;
            opc.learningRate = cfg.optimizer.learningRate;
            opc.beta1 = cfg.optimizer.beta1;
            opc.beta2 = cfg.optimizer.beta2;
            opc.epsilon = cfg.optimizer.epsilon;
            opc.momentum = cfg.optimizer.momentum;
            opc.weightDecay = cfg.optimizer.weightDecay;
            opc.emaDecay = cfg.ema.decay;

            CYNNL_TRY(bindKernel(pipeOptimAdamEma, cmd, optBufs, opc, BindingHint::Static));
            const uint32_t pairs = (mlpParamsPerNet + 1u) / 2u;
            cynnl::vk::dispatchLinear(*ctx, cmd, (pairs + 63u) / 64u);
        }

        if (encParamsPerNet > 0) {
            const std::array<BufferSlice, 9> encOptBufs = {
                encMasterBuf.slice(),
                encEmaBuf.slice(),
                encGradsBuf.slice(),
                encMomentMBuf.slice(),
                encMomentVBuf.slice(),
                weightMaskBuf.slice(),
                encFp16Buf.slice(),
                encEmaFp16Buf.slice(),
                stateSlice
            };

            OptimStepPC opc{};
            opc.paramCount = static_cast<uint32_t>(encParamsPerNet);
            opc.netParamOffset = static_cast<uint32_t>(networkId * encStrideFloats);
            opc.optimizerType = static_cast<uint32_t>(cfg.optimizer.type);
            opc.useWeightMask = 0u;
            opc.emaEnabled = cfg.ema.enabled ? 1u : 0u;
            opc.syncFp16 = 1u; // compact FP16 half2 copy for fused inference & inline shaders
            opc.stepSlot = kTrainStateEncStep;
            opc.emaBiasWarmup = cfg.ema.biasCorrectedWarmup ? 1u : 0u;
            opc.learningRate = cfg.optimizer.encodingLearningRate;
            opc.beta1 = cfg.optimizer.beta1;
            opc.beta2 = cfg.optimizer.beta2;
            opc.epsilon = cfg.optimizer.epsilon;
            opc.momentum = cfg.optimizer.momentum;
            opc.weightDecay = 0.0f;
            opc.emaDecay = cfg.ema.decay;

            CYNNL_TRY(bindKernel(pipeOptimAdamEma, cmd, encOptBufs, opc, BindingHint::Static));
            const uint32_t pairs = (static_cast<uint32_t>(encParamsPerNet) + 1u) / 2u;
            cynnl::vk::dispatchLinear(*ctx, cmd, (pairs + 63u) / 64u);
        }

        ctx->barrierComputeToCompute(cmd);

        // 8. Sync derived CoopMat/CoopVec or DP4a weights on GPU
        const bool needCoopSync = useCoopMatTrain ||
                                  (inferBackend == ExecutionBackend::GpuCoopMat) ||
                                  (inferBackend == ExecutionBackend::GpuCoopVec);
        if (needCoopSync) {
            CYNNL_TRY(recordSyncCoopWeights(cmd, networkId, false));
            if (cfg.ema.enabled) {
                CYNNL_TRY(recordSyncCoopWeights(cmd, networkId, true));
            }
            ctx->barrierComputeToCompute(cmd);

            if (inferBackend == ExecutionBackend::GpuCoopVec && useCoopVecOptimalLayout) {
                CYNNL_TRY(recordConvertCoopVecOptimal(cmd, networkId, false));
                if (cfg.ema.enabled) {
                    CYNNL_TRY(recordConvertCoopVecOptimal(cmd, networkId, true));
                }
                ctx->barrierComputeToCompute(cmd);
            }
        }

        if (inferBackend == ExecutionBackend::GpuDp4a) {
            CYNNL_TRY(recordQuantizeInt8(cmd, networkId, false));
            if (cfg.ema.enabled) {
                CYNNL_TRY(recordQuantizeInt8(cmd, networkId, true));
            }
            ctx->barrierComputeToCompute(cmd);
        }
        return Status::success();
    }
};

// ===========================================================================
// VkNetwork public methods (out-of-line default ctor for clean pImpl usage)
// ===========================================================================
VkNetwork::VkNetwork() = default;
VkNetwork::~VkNetwork() = default;
VkNetwork::VkNetwork(VkNetwork&&) noexcept = default;
VkNetwork& VkNetwork::operator=(VkNetwork&&) noexcept = default;

Result<VkNetwork> VkNetwork::create(const VkContext& ctx, const VkNetworkCreateInfo& info) {
    if (auto st = validateNetworkConfig(info.config); !st.ok()) {
        return st;
    }

    auto encRes = createEncoding(info.config.encoding);
    if (!encRes.ok()) return encRes.status();
    const auto& enc = *encRes.value();

    auto mlpRes = CpuMlp::create(enc.outputDim(), info.config.mlp, info.config.networkCount);
    if (!mlpRes.ok()) return mlpRes.status();
    const auto& mlp = mlpRes.value();

    std::vector<GpuEncodingSliceDesc> slices;
    std::vector<GpuGridLevelDesc> levels;
    uint32_t curOut = 0;
    uint64_t curParam = 0;
    if (auto st = flattenEncoding(info.config.encoding, 0, curOut, curParam, slices, levels); !st.ok()) {
        return st;
    }
    if (levels.empty()) {
        levels.push_back(GpuGridLevelDesc{});
    }

    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNetwork::create: invalid VkContext");
    }
    if (!ctx.capabilities().supportsFp16) {
        return Status::error(StatusCode::Unsupported,
                             "VkNetwork requires shaderFloat16 + shaderInt16 (enable them on the VkDevice)");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctxHandle = ctx;
    impl->ctx = &impl->ctxHandle;
    impl->cfg = info.config;
    impl->enableTraining = info.enableTraining;
    impl->enableFusedInference = info.enableFusedInference;

    const uint32_t fallbackBatch = std::max(1u, info.maxBatchSize);
    impl->maxInferBatchSize = (info.maxInferBatchSize > 0u) ? info.maxInferBatchSize : fallbackBatch;
    impl->maxTrainBatchSize = info.enableTraining
        ? ((info.maxTrainBatchSize > 0u) ? info.maxTrainBatchSize : fallbackBatch)
        : 0u;
    impl->coopMaxTrainSamples = (impl->maxTrainBatchSize > 0u) ? alignUp(impl->maxTrainBatchSize, 32u) : 0u;

    impl->inputDim = enc.inputDim();
    impl->encodedDim = enc.outputDim();
    impl->paddedEncodedDim = alignUp16(impl->encodedDim);
    impl->outputDim = mlp.outputDim();
    impl->numLayers = static_cast<uint32_t>(mlp.layers().size());
    impl->sliceCount = static_cast<uint32_t>(slices.size());
    impl->maxGridLevels = 1u;
    for (const auto& sl : slices) {
        if (sl.type == static_cast<uint32_t>(EncodingType::MultiResGrid2D) ||
            sl.type == static_cast<uint32_t>(EncodingType::MultiResHashGrid3D)) {
            impl->maxGridLevels = std::max(impl->maxGridLevels, sl.numLevelsOrFreqs);
        }
    }

    const auto& caps = ctx.capabilities();
    const uint32_t hiddenW = info.config.mlp.hiddenWidth;
    const uint32_t paddedOut = alignUp16(impl->outputDim);
    // The CoopVec kernels are instantiated for hidden widths {16, 32, 64, 128} and padded output
    // widths {16, 32, 48, 64}; other shapes fall back to CoopMat / FP16.
    const bool coopVecHiddenOk = (hiddenW == 16u || hiddenW == 32u || hiddenW == 64u || hiddenW == 128u);
    const bool coopVecCompatible = caps.supportsCoopVec &&
                                   (paddedOut <= 64u) && coopVecHiddenOk &&
                                   (impl->paddedEncodedDim <= 128u);
    // The CoopMat kernels keep one row of max(hidden, align16(out)) halves per sample in shared memory.
    const bool coopMatCompatible = caps.canUseCoopMat16x16x16 &&
                                   (hiddenW <= 128u) &&
                                   (paddedOut <= 128u) &&
                                   (impl->paddedEncodedDim <= 128u);

    auto resolveInfer = [&]() -> ExecutionBackend {
        if (info.inferBackend == ExecutionBackend::GpuCoopVec) {
            if (coopVecCompatible) return ExecutionBackend::GpuCoopVec;
            if (coopMatCompatible) return ExecutionBackend::GpuCoopMat;
            return ExecutionBackend::GpuFp16;
        }
        if (info.inferBackend == ExecutionBackend::GpuCoopMat) {
            return coopMatCompatible ? ExecutionBackend::GpuCoopMat : ExecutionBackend::GpuFp16;
        }
        if (info.inferBackend == ExecutionBackend::GpuDp4a) {
            return caps.supportsDp4a ? ExecutionBackend::GpuDp4a : ExecutionBackend::GpuFp16;
        }
        if (info.inferBackend == ExecutionBackend::Auto) {
            if (coopVecCompatible) return ExecutionBackend::GpuCoopVec;
            if (coopMatCompatible) return ExecutionBackend::GpuCoopMat;
            return ExecutionBackend::GpuFp16;
        }
        return ExecutionBackend::GpuFp16;
    };
    impl->inferBackend = resolveInfer();

    auto resolveTrain = [&]() -> ExecutionBackend {
        // QAT (fake-quantized FP32 weights and activations) is implemented by the FP16 kernels.
        const bool cmTrainOk = coopMatCompatible && caps.coopMatSupportsFp32Accum && !info.config.qat.enabled;
        if (info.trainBackend == ExecutionBackend::GpuCoopMat ||
            info.trainBackend == ExecutionBackend::Auto) {
            return cmTrainOk ? ExecutionBackend::GpuCoopMat : ExecutionBackend::GpuFp16;
        }
        return ExecutionBackend::GpuFp16;
    };
    impl->trainBackend = resolveTrain();

    impl->mlpParamsPerNet = mlp.paramsPerNetwork();
    impl->mlpStrideFloats = alignUp16(impl->mlpParamsPerNet);
    impl->encParamsPerNet = enc.paramCount();
    impl->encStrideFloats = (impl->encParamsPerNet > 0) ? alignUp64(impl->encParamsPerNet, 16ull) : 0ull;

    // Build standard + CoopMat/CoopVec layer descriptors
    impl->hostLayers.resize(impl->numLayers);
    impl->hostCoopLayers.resize(impl->numLayers);
    impl->coopOptLayerSizes.assign(impl->numLayers, 0ull);

    uint32_t qWOff = 0, qSOff = 0, totalOutN = 0;
    uint32_t cWOff = 0, cBOff = 0, cOptByteOff = 0;
    uint32_t maxOutTiles = 1, maxInTiles = 1;

    impl->useCoopVecOptimalLayout = coopVecCompatible && caps.coopVecSupportsOptimalLayout;

    for (uint32_t l = 0; l < impl->numLayers; ++l) {
        const auto& lay = mlp.layers()[l];
        const uint32_t rowStride = alignUp(lay.inDim, 4u);
        const uint32_t padIn = alignUp16(lay.inDim);
        const uint32_t padOut = alignUp16(lay.outDim);

        impl->hostLayers[l] = GpuLayerDesc{
            .inDim = lay.inDim,
            .outDim = lay.outDim,
            .weightOffset = lay.weightOffset,
            .biasOffset = lay.biasOffset,
            .activation = static_cast<uint32_t>(lay.activation),
            .useBias = info.config.mlp.useBias ? 1u : 0u,
            .quantWeightByteOff = qWOff,
            .quantScaleOffset = qSOff,
            .quantRowStride = rowStride
        };
        qWOff += lay.outDim * rowStride;
        qSOff += lay.outDim;
        totalOutN += lay.outDim;

        uint64_t optSize = static_cast<uint64_t>(padOut) * padIn * sizeof(uint16_t);
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        if (impl->useCoopVecOptimalLayout && ctx.table().vkConvertCooperativeVectorMatrixNV != nullptr) {
            size_t queriedSize = 0;
            VkConvertCooperativeVectorMatrixInfoNV qi{
                VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
            qi.srcSize = static_cast<size_t>(padOut) * padIn * sizeof(uint16_t);
            qi.srcData.hostAddress = nullptr;
            qi.pDstSize = &queriedSize;
            qi.dstData.hostAddress = nullptr;
            qi.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            qi.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            qi.numRows = padOut;
            qi.numColumns = padIn;
            qi.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
            qi.srcStride = static_cast<size_t>(padIn) * sizeof(uint16_t);
            qi.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
            qi.dstStride = 0;

            if (ctx.table().vkConvertCooperativeVectorMatrixNV(ctx.device(), &qi) == VK_SUCCESS && queriedSize > 0) {
                optSize = static_cast<uint64_t>(queriedSize);
            } else {
                impl->useCoopVecOptimalLayout = false;
            }
        }
#endif
        impl->coopOptLayerSizes[l] = optSize;

        impl->hostCoopLayers[l] = GpuCoopLayerMeta{
            .inDim = lay.inDim,
            .outDim = lay.outDim,
            .paddedIn = padIn,
            .paddedOut = padOut,
            .srcWeightOffset = lay.weightOffset,
            .srcBiasOffset = lay.biasOffset,
            .dstWeightHalfOff = cWOff,
            .dstBiasHalfOff = cBOff,
            .optWeightByteOff = cOptByteOff,
            .useBias = info.config.mlp.useBias ? 1u : 0u,
            .activation = static_cast<uint32_t>(lay.activation)
        };
        cWOff += padOut * padIn;
        cBOff += padOut;
        cOptByteOff = static_cast<uint32_t>(alignUp64(cOptByteOff + optSize, 64ull));
        maxOutTiles = std::max(maxOutTiles, padOut / 16u);
        maxInTiles = std::max(maxInTiles, padIn / 16u);
    }

    impl->quantWeightStrideBytes = alignUp(qWOff, 16u);
    impl->quantScaleStrideFloats = alignUp(qSOff, 4u);
    impl->totalMlpOutNeurons = totalOutN;
    impl->coopWeightHalfStride = alignUp(cWOff, 32u);
    impl->coopBiasHalfStride = alignUp(cBOff, 32u);
    impl->coopOptWeightByteStride = static_cast<uint32_t>(alignUp64(std::max(cOptByteOff, 64u), 64ull));
    impl->maxCoopOutTiles = maxOutTiles;
    impl->maxCoopInTiles = maxInTiles;

    DescriptorArenaDesc arenaDesc{};
    if (info.maxFramesInFlight > 0u) arenaDesc.frameSlots = info.maxFramesInFlight;
    auto arenaRes = DescriptorArena::create(ctx, arenaDesc);
    if (!arenaRes.ok()) return arenaRes.status();
    impl->arena = std::move(arenaRes.value());
    impl->maxFramesInFlight = arenaDesc.frameSlots;

    auto build = [&](ComputeKernel& dst, std::span<const uint32_t> spv, const char* entry,
                     uint32_t bufferCount, uint32_t pcBytes, uint32_t subgroupSize = 0u) -> Status {
        ComputeKernelDesc kd{};
        kd.spirv = spv;
        kd.entryPoint = entry;
        kd.storageBufferCount = bufferCount;
        kd.pushConstantBytes = pcBytes;
        kd.requiredSubgroupSize = subgroupSize;
        kd.pipelineCache = info.pipelineCache;
        auto res = ComputeKernel::create(ctx, kd);
        if (!res.ok()) return res.status();
        dst = std::move(res.value());
        return Status::success();
    };

    // Required kernels: failure is an error.
    CYNNL_TRY(build(impl->pipeIndirect, shaders::getIndirectDispatchSpv(),
                    "mainBuildIndirectDispatch", 2, sizeof(IndirectDispatchPC)));
    CYNNL_TRY(build(impl->pipeEncodeFwd, shaders::getEncodeForwardSpv(),
                    "mainEncodeForward", 6, sizeof(EncodePC)));
    CYNNL_TRY(build(impl->pipeInferFp16, shaders::getMlpInferFp16Spv(),
                    "mainInferFp16", 5, sizeof(MlpInferPC)));
    CYNNL_TRY(build(impl->pipeInferFusedFp16, shaders::getMlpInferFusedFp16Spv(),
                    "mainInferFusedFp16", 8, sizeof(FusedUniversalPC)));
    CYNNL_TRY(build(impl->pipeQuantizeInt8, shaders::getQuantizeInt8Spv(),
                    "mainQuantizeInt8", 4, sizeof(QuantizeInt8PC)));
    if (info.enableTraining) {
        const auto encBwdSpv = caps.supportsFloat32AtomicAdd
            ? shaders::getEncodeBackwardAtomicf32Spv()
            : shaders::getEncodeBackwardSpv();
        CYNNL_TRY(build(impl->pipeEncodeBwd, encBwdSpv, "mainEncodeBackward", 6, sizeof(EncodePC)));
        CYNNL_TRY(build(impl->pipeTrainFwd, shaders::getMlpTrainFwdFp16Spv(),
                        "mainTrainForward", 11, sizeof(TrainMlpPC)));
        CYNNL_TRY(build(impl->pipeTrainBwd, shaders::getMlpTrainBwdFp16Spv(),
                        "mainTrainBackward", 11, sizeof(TrainMlpPC)));
        CYNNL_TRY(build(impl->pipeTrainBwdDw, shaders::getMlpTrainBwdDwFp16Spv(),
                        "mainTrainBackwardDw", 11, sizeof(TrainMlpPC)));
        CYNNL_TRY(build(impl->pipeOptimAdamEma, shaders::getOptimAdamEmaSpv(),
                        "mainAdamEmaStep", 9, sizeof(OptimStepPC)));
        CYNNL_TRY(build(impl->pipeScanNonFinite, shaders::getOptimScanNonfiniteSpv(),
                        "mainScanNonFinite", 2, sizeof(ScanPC)));
        CYNNL_TRY(build(impl->pipeBeginStep, shaders::getOptimBeginStepSpv(),
                        "mainBeginStep", 2, sizeof(BeginStepPC)));
        CYNNL_TRY(build(impl->pipeFakeQuant, shaders::getQatFakeQuantSpv(),
                        "mainFakeQuantWeights", 3, sizeof(FakeQuantPC)));
        CYNNL_TRY(build(impl->pipeReduceGrads, shaders::getOptimReduceGradsSpv(),
                        "mainReduceGrads", 3, sizeof(OrderedReducePC)));
        CYNNL_TRY(build(impl->pipeReduceLoss, shaders::getOptimReduceLossSpv(),
                        "mainReduceLoss", 3, sizeof(OrderedReducePC)));
    }

    // Optional kernels: a failure (driver bug, missing feature) only disables that backend.
    auto optional = [&](ComputeKernel& dst, std::span<const uint32_t> spv, const char* entry,
                        uint32_t bufferCount, uint32_t pcBytes, uint32_t subgroupSize = 0u) {
        if (!build(dst, spv, entry, bufferCount, pcBytes, subgroupSize).ok()) dst = ComputeKernel{};
    };

    if (caps.supportsDp4a) {
        optional(impl->pipeInferDp4a, shaders::getMlpInferDp4aSpv(), "mainInferDp4a", 8, sizeof(MlpInferPC));
        optional(impl->pipeInferFusedDp4a, shaders::getMlpInferFusedDp4aSpv(),
                 "mainInferFusedDp4a", 11, sizeof(FusedUniversalPC));
    }

    const bool useW64 = (hiddenW <= 64u) && (impl->paddedEncodedDim <= 64u) && (paddedOut <= 64u);
    if (coopMatCompatible || coopVecCompatible) {
        optional(impl->pipeSyncCoop, shaders::getSyncCoopWeightsSpv(),
                 "mainSyncCoopWeights", 4, sizeof(SyncCoopPC));
    }

    if (coopMatCompatible && impl->pipeSyncCoop.valid()) {
        const auto inferCmSpv = useW64 ? shaders::getMlpInferCoopmatW64Spv()
                                       : shaders::getMlpInferCoopmatSpv();
        const auto fusedCmSpv = useW64 ? shaders::getMlpInferFusedCoopmatW64Spv()
                                       : shaders::getMlpInferFusedCoopmatSpv();
        optional(impl->pipeInferCoopMat, inferCmSpv, "mainInferCoopMat", 13, sizeof(CoopMatPC), 32u);
        optional(impl->pipeInferFusedCoopMat, fusedCmSpv, "mainInferFusedCoopMat", 9,
                 sizeof(FusedCoopMatPC), 32u);

        if (info.enableTraining && caps.coopMatSupportsFp32Accum) {
            const auto fwdCmSpv = useW64 ? shaders::getMlpTrainFwdCoopmatW64Spv()
                                         : shaders::getMlpTrainFwdCoopmatSpv();
            const auto dxCmSpv  = useW64 ? shaders::getMlpTrainBwdDxCoopmatW64Spv()
                                         : shaders::getMlpTrainBwdDxCoopmatSpv();
            const auto dwCmSpv  = caps.supportsFloat32AtomicAdd
                ? shaders::getMlpTrainBwdDwCoopmatAtomicf32Spv()
                : shaders::getMlpTrainBwdDwCoopmatSpv();
            optional(impl->pipeTrainFwdCoopMat, fwdCmSpv, "mainTrainForwardCoopMat", 14, sizeof(CoopMatPC), 32u);
            optional(impl->pipeTrainBwdDxCoopMat, dxCmSpv, "mainTrainBackwardDxCoopMat", 14, sizeof(CoopMatPC), 32u);
            optional(impl->pipeTrainBwdDwCoopMat, dwCmSpv, "mainTrainBackwardDwCoopMat", 14, sizeof(CoopMatPC), 32u);
            if (!impl->pipeTrainFwdCoopMat.valid() || !impl->pipeTrainBwdDxCoopMat.valid() ||
                !impl->pipeTrainBwdDwCoopMat.valid()) {
                impl->pipeTrainFwdCoopMat = ComputeKernel{};
                impl->pipeTrainBwdDxCoopMat = ComputeKernel{};
                impl->pipeTrainBwdDwCoopMat = ComputeKernel{};
            }
        }
    }

    if (coopVecCompatible && impl->pipeSyncCoop.valid()) {
        optional(impl->pipeInferCoopVec, shaders::getMlpInferCoopvecSpv(),
                 "mainInferCoopVec", 6, sizeof(CoopVecInferPC));
        const auto fusedCvSpv = useW64 ? shaders::getMlpInferFusedCoopvecW64Spv()
                                       : shaders::getMlpInferFusedCoopvecSpv();
        optional(impl->pipeInferFusedCoopVec, fusedCvSpv, "mainInferFusedCoopVec", 9, sizeof(FusedCoopVecPC));
    }

    // Re-resolve the backends against the kernels that actually built.
    if (impl->inferBackend == ExecutionBackend::GpuCoopVec && !impl->pipeInferCoopVec.valid()) {
        impl->inferBackend = impl->pipeInferCoopMat.valid() ? ExecutionBackend::GpuCoopMat : ExecutionBackend::GpuFp16;
    }
    if (impl->inferBackend == ExecutionBackend::GpuCoopMat && !impl->pipeInferCoopMat.valid()) {
        impl->inferBackend = ExecutionBackend::GpuFp16;
    }
    if (impl->inferBackend == ExecutionBackend::GpuDp4a && !impl->pipeInferDp4a.valid()) {
        impl->inferBackend = ExecutionBackend::GpuFp16;
    }
    if (impl->trainBackend == ExecutionBackend::GpuCoopMat && !impl->pipeTrainFwdCoopMat.valid()) {
        impl->trainBackend = ExecutionBackend::GpuFp16;
    }
    if (impl->inferBackend != ExecutionBackend::GpuCoopVec) {
        impl->useCoopVecOptimalLayout = false;
    }

    // Allocate persistent GPU buffers (tracking total DEVICE_LOCAL VRAM footprint!)
    constexpr VkBufferUsageFlags kStorageUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkBufferUsageFlags kBdaUsage = caps.supportsBufferDeviceAddress
        ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) : VkBufferUsageFlags{0};
    constexpr VkMemoryPropertyFlags kDeviceMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags kHostMem =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto allocDev = [&](GpuBuffer& dst, VkDeviceSize bytes, VkBufferUsageFlags extra = 0) -> Status {
        const VkDeviceSize actual = std::max<VkDeviceSize>(16, bytes);
        auto res = GpuBuffer::create(ctx, actual, kStorageUsage | extra, kDeviceMem);
        if (!res.ok()) return res.status();
        dst = std::move(res.value());
        impl->allocatedDeviceBytes += actual;
        return Status::success();
    };
    // Read-only metadata (slices, grid levels, layer descs, weight mask, dummy count): written once
    // here, read by every dispatch. create() has no queue, so prefer device-local host-visible memory
    // (ReBAR / UMA / the 256 MB BAR heap) and fall back to plain host-visible memory.
    auto allocHostInit = [&](GpuBuffer& dst, const void* data, VkDeviceSize bytes) -> Status {
        const VkDeviceSize actual = std::max<VkDeviceSize>(16, bytes);
        auto res = GpuBuffer::create(ctx, actual, kStorageUsage, kDeviceMem | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (!res.ok()) res = GpuBuffer::create(ctx, actual, kStorageUsage, kHostMem);
        if (!res.ok()) return res.status();
        dst = std::move(res.value());
        return (data != nullptr && bytes > 0) ? dst.uploadHost(data, bytes) : Status::success();
    };

    if (auto st = allocHostInit(impl->slicesBuf, slices.data(), slices.size() * sizeof(GpuEncodingSliceDesc)); !st.ok()) return st;
    if (auto st = allocHostInit(impl->gridLevelsBuf, levels.data(), levels.size() * sizeof(GpuGridLevelDesc)); !st.ok()) return st;
    if (auto st = allocHostInit(impl->layersBuf, impl->hostLayers.data(), impl->hostLayers.size() * sizeof(GpuLayerDesc)); !st.ok()) return st;
    if (auto st = allocHostInit(impl->coopLayersBuf, impl->hostCoopLayers.data(), impl->hostCoopLayers.size() * sizeof(GpuCoopLayerMeta)); !st.ok()) return st;

    std::vector<uint32_t> maskU32(impl->mlpStrideFloats, 0u);
    const auto& maskU8 = mlp.weightDecayMask();
    for (size_t i = 0; i < maskU8.size(); ++i) maskU32[i] = maskU8[i];
    if (auto st = allocHostInit(impl->weightMaskBuf, maskU32.data(), maskU32.size() * sizeof(uint32_t)); !st.ok()) return st;

    const uint32_t dummyZero[4] = {0, 0, 0, 0};
    if (auto st = allocHostInit(impl->dummyCountBuf, dummyZero, sizeof(dummyZero)); !st.ok()) return st;

    const VkDeviceSize totalMlpFloats = static_cast<VkDeviceSize>(impl->mlpStrideFloats) * info.config.networkCount;
    const VkDeviceSize totalMlpBytes = totalMlpFloats * sizeof(float);
    const VkDeviceSize totalFp16Bytes = totalMlpFloats * sizeof(uint16_t);
    const VkDeviceSize totalQuantWBytes = static_cast<VkDeviceSize>(impl->quantWeightStrideBytes) * info.config.networkCount;
    const VkDeviceSize totalQuantSBytes = static_cast<VkDeviceSize>(impl->quantScaleStrideFloats) * info.config.networkCount * sizeof(float);

    if (auto st = allocDev(impl->mlpMasterBuf, totalMlpBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpEmaBuf, totalMlpBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpFp16Buf, totalFp16Bytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpEmaFp16Buf, totalFp16Bytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpInt8WeightsBuf, totalQuantWBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpInt8ScalesBuf, totalQuantSBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpEmaInt8WeightsBuf, totalQuantWBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpEmaInt8ScalesBuf, totalQuantSBytes); !st.ok()) return st;

    const VkDeviceSize totalCoopWBytes = static_cast<VkDeviceSize>(impl->coopWeightHalfStride) * info.config.networkCount * sizeof(uint16_t);
    const VkDeviceSize totalCoopBBytes = static_cast<VkDeviceSize>(impl->coopBiasHalfStride) * info.config.networkCount * sizeof(uint16_t);
    const VkDeviceSize totalCoopOptBytes = static_cast<VkDeviceSize>(impl->coopOptWeightByteStride) * info.config.networkCount;
    if (auto st = allocDev(impl->mlpCoopWeightsBuf, totalCoopWBytes, kBdaUsage); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpEmaCoopWeightsBuf, totalCoopWBytes, kBdaUsage); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpCoopBiasesBuf, totalCoopBBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpEmaCoopBiasesBuf, totalCoopBBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpCoopVecOptBuf, totalCoopOptBytes, kBdaUsage); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpEmaCoopVecOptBuf, totalCoopOptBytes, kBdaUsage); !st.ok()) return st;

    const VkDeviceSize totalEncFloats = static_cast<VkDeviceSize>(impl->encStrideFloats) * info.config.networkCount;
    const VkDeviceSize totalEncBytes = totalEncFloats * sizeof(float);
    const VkDeviceSize totalEncFp16Bytes = totalEncFloats * sizeof(uint16_t);
    if (auto st = allocDev(impl->encMasterBuf, totalEncBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->encEmaBuf, totalEncBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->encFp16Buf, totalEncFp16Bytes); !st.ok()) return st;
    if (auto st = allocDev(impl->encEmaFp16Buf, totalEncFp16Bytes); !st.ok()) return st;

    // Optimizer buffers (only allocated when training enabled)
    if (auto st = allocDev(impl->mlpMomentMBuf, info.enableTraining ? totalMlpBytes : 16); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpMomentVBuf, info.enableTraining ? totalMlpBytes : 16); !st.ok()) return st;
    if (auto st = allocDev(impl->mlpGradsBuf, info.enableTraining ? totalMlpBytes : 16); !st.ok()) return st;
    if (auto st = allocDev(impl->encMomentMBuf, info.enableTraining ? totalEncBytes : 16); !st.ok()) return st;
    if (auto st = allocDev(impl->encMomentVBuf, info.enableTraining ? totalEncBytes : 16); !st.ok()) return st;
    if (auto st = allocDev(impl->encGradsBuf, info.enableTraining ? totalEncBytes : 16); !st.ok()) return st;

    // v0.2 Split batch sizing:
    // - Training activation caches strictly follow maxTrainBatchSize (NOT maxInferBatchSize!).
    // - encodedScratchBuf strictly follows maxTrainBatchSize when enableFusedInference == true
    //   (zero huge 1440p/4K encoded scratch buffer!), or max(infer, train) when unfused!
    const uint32_t actStride = std::max(info.config.mlp.hiddenWidth, impl->outputDim);
    const uint32_t actHalfStride = impl->coopActStride();
    const bool useCoopMatTrain = info.enableTraining && (impl->trainBackend == ExecutionBackend::GpuCoopMat);
    const bool useFp16Train = info.enableTraining && !useCoopMatTrain;

    const uint32_t encodedScratchSamples = impl->enableFusedInference
        ? impl->maxTrainBatchSize
        : std::max(impl->maxInferBatchSize, impl->maxTrainBatchSize);
    const VkDeviceSize encodedScratchBytes =
        static_cast<VkDeviceSize>(encodedScratchSamples) * impl->encodedDim * sizeof(float);
    const VkDeviceSize trainEncodedBytes =
        static_cast<VkDeviceSize>(impl->maxTrainBatchSize) * impl->encodedDim * sizeof(float);

    const VkDeviceSize actsF32Bytes = useFp16Train
        ? (static_cast<VkDeviceSize>(impl->numLayers) * impl->maxTrainBatchSize * actStride * sizeof(float))
        : 16;
    const VkDeviceSize encHalfBytes = useCoopMatTrain
        ? (static_cast<VkDeviceSize>(impl->coopMaxTrainSamples) * impl->paddedEncodedDim * sizeof(uint16_t))
        : 16;
    const VkDeviceSize actsHalfBytes = useCoopMatTrain
        ? (static_cast<VkDeviceSize>(impl->numLayers) * impl->coopMaxTrainSamples * actHalfStride * sizeof(uint16_t))
        : 16;

    if (auto st = allocDev(impl->encodedScratchBuf, encodedScratchBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->preActsBuf, actsF32Bytes); !st.ok()) return st;
    if (auto st = allocDev(impl->postActsBuf, actsF32Bytes); !st.ok()) return st;
    if (auto st = allocDev(impl->encodedHalfBuf, encHalfBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->preActsHalfBuf, actsHalfBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->postActsHalfBuf, actsHalfBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->dPreActsHalfBuf, actsHalfBytes); !st.ok()) return st;
    if (auto st = allocDev(impl->dEncodedBuf, (info.enableTraining && impl->encParamsPerNet > 0) ? trainEncodedBytes : 16); !st.ok()) return st;
    // Per-network train state: tiny, host-visible (device-local BAR memory when available) so it can be
    // initialised and read back without a queue.
    {
        const VkDeviceSize stateBytes =
            static_cast<VkDeviceSize>(info.config.networkCount) * kTrainStateStrideU32 * sizeof(uint32_t);
        auto res = GpuBuffer::create(ctx, stateBytes, kStorageUsage,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (!res.ok()) {
            res = GpuBuffer::create(ctx, stateBytes, kStorageUsage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        }
        if (!res.ok()) return res.status();
        impl->lossAccumBuf = std::move(res.value());
        std::vector<uint32_t> state(static_cast<size_t>(info.config.networkCount) * kTrainStateStrideU32, 0u);
        for (uint32_t n = 0; n < info.config.networkCount; ++n) {
            impl->fillTrainStateWords(state.data() + static_cast<size_t>(n) * kTrainStateStrideU32,
                                      info.config.optimizer.lossScale, 0u, 0u, 0u);
        }
        CYNNL_TRY(impl->lossAccumBuf.uploadHost(state.data(), stateBytes));
    }
    impl->deterministic = info.enableTraining && info.deterministicReductions;
    impl->qat = info.enableTraining && info.config.qat.enabled;
    CYNNL_TRY(allocDev(impl->mlpQatBuf, impl->qat ? totalMlpBytes : 16));
    {
        VkDeviceSize partialBytes = 16;
        if (impl->deterministic) {
            const uint32_t maxRows = std::max(impl->maxTrainBatchSize, impl->coopMaxTrainSamples);
            impl->lossSlots = alignUp((maxRows + 31u) / 32u, 16u);
            partialBytes = (static_cast<VkDeviceSize>(impl->lossSlots) +
                            64ull * static_cast<VkDeviceSize>(impl->mlpStrideFloats)) * sizeof(float);
        }
        CYNNL_TRY(allocDev(impl->partialsBuf, partialBytes));
    }
    if (info.enableTraining) {
        CYNNL_TRY(allocDev(impl->trainOutputsBuf,
                           static_cast<VkDeviceSize>(impl->maxTrainBatchSize) * impl->outputDim * sizeof(float)));
    }
    if (auto st = allocDev(impl->indirectCmdBuf, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); !st.ok()) return st;

    VkNetwork net;
    net.impl_ = std::move(impl);
    return net;
}

// ---------------------------------------------------------------------------
// Recording API. Every public record* call starts with an entry barrier (all prior compute/transfer
// writes -> compute/transfer/indirect reads+writes), so successive calls on one queue are safe without
// host barriers. The host still owns synchronisation of CyNNL outputs with its own later passes.
// ---------------------------------------------------------------------------
Status VkNetwork::Impl::checkNetworkId(uint32_t networkId) const {
    if (networkId >= cfg.networkCount) {
        return Status::error(StatusCode::InvalidArgument, "networkId out of range");
    }
    return Status::success();
}

Status VkNetwork::Impl::checkSlice(BufferSlice slice, uint64_t elems, const char* what) const {
    const auto& lim = ctx->limits();
    const VkDeviceSize bytes = elems * sizeof(float);
    if (!slice.valid()) {
        return Status::error(StatusCode::InvalidArgument, std::string(what) + ": empty buffer slice");
    }
    if (slice.size < bytes) {
        return Status::error(StatusCode::InvalidArgument, std::string(what) + ": slice smaller than sampleCount * dim * 4 bytes");
    }
    const VkDeviceSize align = std::max<VkDeviceSize>(lim.minStorageBufferOffsetAlignment, 1u);
    if ((slice.offset % align) != 0u) {
        return Status::error(StatusCode::InvalidArgument, std::string(what) + ": offset not aligned to minStorageBufferOffsetAlignment");
    }
    if (lim.maxStorageBufferRange != 0u && bytes > lim.maxStorageBufferRange) {
        return Status::error(StatusCode::InvalidArgument, std::string(what) + ": range exceeds maxStorageBufferRange (split the batch)");
    }
    return Status::success();
}

Status VkNetwork::Impl::checkIo(BufferSlice in, uint32_t inDim, BufferSlice out, uint32_t outDim, uint32_t count,
                                uint32_t networkId) const {
    CYNNL_TRY(checkNetworkId(networkId));
    if (count == 0u) return Status::success();
    CYNNL_TRY(checkSlice(in, static_cast<uint64_t>(count) * inDim, "input"));
    CYNNL_TRY(checkSlice(out, static_cast<uint64_t>(count) * outDim, "output/target"));
    if (in.buffer == out.buffer) {
        const VkDeviceSize inEnd = in.offset + static_cast<VkDeviceSize>(count) * inDim * sizeof(float);
        const VkDeviceSize outEnd = out.offset + static_cast<VkDeviceSize>(count) * outDim * sizeof(float);
        if (in.offset < outEnd && out.offset < inEnd) {
            return Status::error(StatusCode::InvalidArgument, "input and output/target ranges overlap");
        }
    }
    return Status::success();
}

Status VkNetwork::validateInfer(BufferSlice inBuf, BufferSlice outBuf, uint32_t sampleCount, uint32_t networkId) const {
    return impl_->checkIo(inBuf, impl_->inputDim, outBuf, impl_->outputDim, sampleCount, networkId);
}

Status VkNetwork::validateTrainStep(BufferSlice trainInBuf, BufferSlice trainTargetBuf, uint32_t sampleCount,
                                    uint32_t networkId) const {
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "network created with enableTraining = false");
    }
    if (sampleCount > impl_->maxTrainBatchSize) {
        return Status::error(StatusCode::InvalidArgument, "sampleCount exceeds maxTrainBatchSize");
    }
    return impl_->checkIo(trainInBuf, impl_->inputDim, trainTargetBuf, impl_->outputDim, sampleCount, networkId);
}

Result<VkNetworkRequirements> VkNetwork::queryRequirements(const VkContext& ctx, const VkNetworkCreateInfo& info) {
    auto net = VkNetwork::create(ctx, info); // builds and releases a temporary network
    if (!net.ok()) return net.status();
    const auto& im = *net.value().impl_;
    VkNetworkRequirements r{};
    r.inferBackend = im.inferBackend;
    r.trainBackend = im.trainBackend;
    r.coopVecOptimalLayout = im.useCoopVecOptimalLayout;
    r.usesPushDescriptors = ctx.capabilities().supportsPushDescriptor;
    r.deviceBytes = im.allocatedDeviceBytes;
    r.inputBytesPerSample = im.inputDim * sizeof(float);
    r.outputBytesPerSample = im.outputDim * sizeof(float);
    r.encodedBytesPerSample = im.encodedDim * sizeof(float);
    r.maxInferChunkSamples = im.enableFusedInference
        ? UINT32_MAX
        : static_cast<uint32_t>(im.encodedScratchBuf.size() / std::max<uint64_t>(1u, r.encodedBytesPerSample));
    r.maxTrainBatchSize = im.maxTrainBatchSize;
    const uint64_t range = ctx.limits().maxStorageBufferRange;
    r.maxSamplesPerRange = (range == 0u) ? UINT32_MAX
        : static_cast<uint32_t>(std::min<uint64_t>(UINT32_MAX,
              range / std::max<uint64_t>(1u, std::max(r.inputBytesPerSample, r.outputBytesPerSample))));
    return r;
}

Status VkNetwork::Impl::prepareCountSlice(BufferSlice& countBuf) {
    if (!countBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "indirect count slice is empty");
    }
    if ((countBuf.offset % sizeof(uint32_t)) != 0u) {
        return Status::error(StatusCode::InvalidArgument, "indirect count offset must be 4-byte aligned");
    }
    const VkDeviceSize align = std::max<VkDeviceSize>(ctx->limits().minStorageBufferOffsetAlignment, 4u);
    const VkDeviceSize aligned = (countBuf.offset / align) * align;
    const VkDeviceSize delta = countBuf.offset - aligned;
    countOffsetU32 = static_cast<uint32_t>(delta / sizeof(uint32_t));
    countBuf.offset = aligned;
    countBuf.size += delta;
    return Status::success();
}

Status VkNetwork::Impl::recordInferChunk(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                                         uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                                         uint32_t maxSamples, bool useEmaWeights, uint32_t networkId) {
    if (enableFusedInference) {
        return recordFusedInferInternal(cmd, inBuf, outBuf, sampleCount, isIndirect, countBuf,
                                        maxSamples, useEmaWeights, networkId);
    }
    CYNNL_TRY(recordEncodeInternal(cmd, inBuf, encodedScratchBuf.slice(), sampleCount, isIndirect,
                                   countBuf, maxSamples, useEmaWeights, networkId));
    ctx->barrierComputeToCompute(cmd);
    return recordMlpInferInternal(cmd, encodedScratchBuf.slice(), outBuf, sampleCount, isIndirect,
                                  countBuf, maxSamples, useEmaWeights, networkId);
}

void VkNetwork::beginFrame(uint32_t frameSlot) noexcept {
    impl_->arena.beginFrame(frameSlot % std::max(1u, impl_->arena.frameSlotCount()));
}

uint32_t VkNetwork::maxFramesInFlight() const noexcept { return impl_->maxFramesInFlight; }
void VkNetwork::setSyncScope(const SyncScope& scope) noexcept { impl_->sync = scope; }
SyncScope VkNetwork::syncScope() const noexcept { return impl_->sync; }

Status VkNetwork::recordEncode(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice encodedOutBuf,
                               uint32_t sampleCount, bool useEmaWeights, uint32_t networkId) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (sampleCount == 0u) return Status::success();
    impl_->entryBarrier(cmd);
    return impl_->finish(cmd, impl_->recordEncodeInternal(cmd, inBuf, encodedOutBuf, sampleCount, false, {}, sampleCount,
                                       useEmaWeights, networkId));
}

Status VkNetwork::recordInferMlpOnly(VkCommandBuffer cmd, BufferSlice encodedInBuf, BufferSlice outBuf,
                                     uint32_t sampleCount, bool useEmaWeights, uint32_t networkId) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (sampleCount == 0u) return Status::success();
    impl_->entryBarrier(cmd);
    return impl_->finish(cmd, impl_->recordMlpInferInternal(cmd, encodedInBuf, outBuf, sampleCount, false, {}, sampleCount,
                                         useEmaWeights, networkId));
}

Status VkNetwork::recordInfer(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                              uint32_t sampleCount, bool useEmaWeights, uint32_t networkId) {
    CYNNL_TRY(validateInfer(inBuf, outBuf, sampleCount, networkId));
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (sampleCount == 0u) return Status::success();
    impl_->entryBarrier(cmd);

    // The fused path has no intermediate buffer. The unfused path goes through encodedScratchBuf and
    // is chunked by its capacity (chunks are multiples of 256 samples so every slice offset satisfies
    // minStorageBufferOffsetAlignment).
    const uint64_t scratchSamples = (impl_->encodedDim > 0u)
        ? impl_->encodedScratchBuf.size() / (static_cast<uint64_t>(impl_->encodedDim) * sizeof(float))
        : sampleCount;
    if (impl_->enableFusedInference || sampleCount <= scratchSamples) {
        return impl_->finish(cmd, impl_->recordInferChunk(cmd, inBuf, outBuf, sampleCount, false, {}, sampleCount,
                                       useEmaWeights, networkId));
    }
    const uint32_t chunk = static_cast<uint32_t>((scratchSamples / 256u) * 256u);
    if (chunk == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordInfer: sampleCount exceeds the unfused scratch capacity");
    }
    const VkDeviceSize inStride = static_cast<VkDeviceSize>(impl_->inputDim) * sizeof(float);
    const VkDeviceSize outStride = static_cast<VkDeviceSize>(impl_->outputDim) * sizeof(float);
    for (uint32_t first = 0; first < sampleCount; first += chunk) {
        const uint32_t n = std::min(chunk, sampleCount - first);
        const BufferSlice in{inBuf.buffer, inBuf.offset + first * inStride, n * inStride};
        const BufferSlice out{outBuf.buffer, outBuf.offset + first * outStride, n * outStride};
        if (first != 0u) impl_->ctx->barrierComputeToCompute(cmd); // encodedScratchBuf reuse (WAR)
        CYNNL_TRY(impl_->recordInferChunk(cmd, in, out, n, false, {}, n, useEmaWeights, networkId));
    }
    return impl_->finish(cmd, Status::success());
}

Status VkNetwork::recordInferIndirect(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                                      BufferSlice indirectCountBuf, uint32_t maxSamples,
                                      bool useEmaWeights, uint32_t networkId) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    CYNNL_TRY(impl_->prepareCountSlice(indirectCountBuf));
    uint32_t capped = std::min(maxSamples, impl_->maxInferBatchSize);
    if (!impl_->enableFusedInference && impl_->encodedDim > 0u) {
        const uint64_t scratchSamples =
            impl_->encodedScratchBuf.size() / (static_cast<uint64_t>(impl_->encodedDim) * sizeof(float));
        capped = static_cast<uint32_t>(std::min<uint64_t>(capped, scratchSamples));
    }
    if (capped == 0u) return Status::success();
    impl_->entryBarrier(cmd);
    CYNNL_TRY(impl_->recordBuildIndirect(cmd, indirectCountBuf, capped));
    impl_->ctx->barrierComputeToIndirectAndCompute(cmd);
    return impl_->finish(cmd, impl_->recordInferChunk(cmd, inBuf, outBuf, capped, true, indirectCountBuf, capped,
                                   useEmaWeights, networkId));
}

Status VkNetwork::recordTrainStep(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice trainTargetBuf,
                                  uint32_t sampleCount, uint32_t networkId) {
    CYNNL_TRY(validateTrainStep(trainInBuf, trainTargetBuf, sampleCount, networkId));
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainStep: network created with enableTraining = false");
    }
    if (impl_->cfg.loss == LossType::External) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordTrainStep: LossType::External needs recordTrainForward/recordTrainBackward");
    }
    impl_->entryBarrier(cmd);
    // A zero-sample step is still recorded: the GPU step decision turns it into a no-op (no step,
    // no weight change), exactly like the CPU reference.
    return impl_->finish(cmd, impl_->recordTrainInternal(cmd, trainInBuf, trainTargetBuf, sampleCount, false, {},
                                      std::max(sampleCount, 1u), networkId));
}

Status VkNetwork::recordTrainStepIndirect(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice trainTargetBuf,
                                          BufferSlice indirectCountBuf, uint32_t maxSamples, uint32_t networkId) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainStepIndirect: network created with enableTraining = false");
    }
    if (impl_->cfg.loss == LossType::External) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordTrainStepIndirect: LossType::External needs the split train API");
    }
    CYNNL_TRY(impl_->prepareCountSlice(indirectCountBuf));
    impl_->entryBarrier(cmd);
    return impl_->finish(cmd, impl_->recordTrainInternal(cmd, trainInBuf, trainTargetBuf, maxSamples, true, indirectCountBuf,
                                      maxSamples, networkId));
}

// Split train API (external loss): forward writes the outputs, the host computes dL/dOutput, backward
// consumes it and runs the optimizer. No other training call may be recorded between the two phases
// (the activation caches are shared by all networks of this VkNetwork).
Status VkNetwork::recordTrainForward(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice outputsBuf,
                                     uint32_t sampleCount, uint32_t networkId) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainForward: network created with enableTraining = false");
    }
    if (!outputsBuf.valid()) outputsBuf = impl_->trainOutputsBuf.slice();
    impl_->entryBarrier(cmd);
    return impl_->finish(cmd, impl_->recordTrainInternal(cmd, trainInBuf, impl_->dummyCountBuf.slice(), sampleCount, false, {},
                                      std::max(sampleCount, 1u), networkId, Impl::TrainPhase::Forward, outputsBuf));
}

Status VkNetwork::recordTrainBackward(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice dLdOutputBuf,
                                      uint32_t sampleCount, uint32_t networkId, float gradScale) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainBackward: network created with enableTraining = false");
    }
    if (!dLdOutputBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainBackward: empty dL/dOutput slice");
    }
    impl_->entryBarrier(cmd);
    return impl_->finish(cmd, impl_->recordTrainInternal(cmd, trainInBuf, dLdOutputBuf, sampleCount, false, {},
                                      std::max(sampleCount, 1u), networkId, Impl::TrainPhase::Backward, {},
                                      gradScale));
}

Status VkNetwork::recordTrainForwardIndirect(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice outputsBuf,
                                             BufferSlice indirectCountBuf, uint32_t maxSamples, uint32_t networkId) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainForwardIndirect: network created with enableTraining = false");
    }
    CYNNL_TRY(impl_->prepareCountSlice(indirectCountBuf));
    if (!outputsBuf.valid()) outputsBuf = impl_->trainOutputsBuf.slice();
    impl_->entryBarrier(cmd);
    return impl_->finish(cmd, impl_->recordTrainInternal(cmd, trainInBuf, impl_->dummyCountBuf.slice(), maxSamples, true,
                                      indirectCountBuf, maxSamples, networkId, Impl::TrainPhase::Forward, outputsBuf));
}

Status VkNetwork::recordTrainBackwardIndirect(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice dLdOutputBuf,
                                              BufferSlice indirectCountBuf, uint32_t maxSamples, uint32_t networkId,
                                              float gradScale) {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainBackwardIndirect: network created with enableTraining = false");
    }
    if (!dLdOutputBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainBackwardIndirect: empty dL/dOutput slice");
    }
    CYNNL_TRY(impl_->prepareCountSlice(indirectCountBuf));
    impl_->entryBarrier(cmd);
    return impl_->finish(cmd, impl_->recordTrainInternal(cmd, trainInBuf, dLdOutputBuf, maxSamples, true, indirectCountBuf,
                                      maxSamples, networkId, Impl::TrainPhase::Backward, {}, gradScale));
}

BufferSlice VkNetwork::trainOutputsBuffer() const noexcept { return impl_->trainOutputsBuf.slice(); }

// ---------------------------------------------------------------------------
// CPU <-> GPU transfers: one staging buffer and one submission each way, optimizer state included.
// ---------------------------------------------------------------------------
namespace {
struct StagedCopy {
    VkBuffer gpu;
    VkDeviceSize gpuOffset;
    void* host;            // download destination
    const void* hostSrc;   // upload source
    VkDeviceSize bytes;
    VkDeviceSize stagingOffset;
};

Result<GpuBuffer> makeStaging(const VkContext& ctx, std::vector<StagedCopy>& copies, VkBufferUsageFlags usage) {
    VkDeviceSize total = 0;
    for (auto& c : copies) {
        c.stagingOffset = total;
        total += (c.bytes + 15u) & ~VkDeviceSize(15u);
    }
    return GpuBuffer::create(ctx, std::max<VkDeviceSize>(total, 16u), usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
}
} // namespace

Status VkNetwork::uploadFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuNetwork& cpuNet) {
    auto& im = *impl_;
    const uint32_t netCount = im.cfg.networkCount;
    CYNNL_TRY(checkCompatible(im.cfg, cpuNet.config()));
    if (cpuNet.mlpMasterParams().size() < static_cast<size_t>(im.mlpParamsPerNet) * netCount ||
        cpuNet.encMasterParams().size() < static_cast<size_t>(im.encParamsPerNet) * netCount) {
        return Status::error(StatusCode::InvalidArgument, "uploadFromCpu: CpuNetwork layout does not match");
    }
    const size_t totalMlpFloats = static_cast<size_t>(im.mlpStrideFloats) * netCount;

    std::vector<float> mlpMasterPadded(totalMlpFloats, 0.0f);
    std::vector<float> mlpEmaPadded(totalMlpFloats, 0.0f);
    std::vector<float> mlpMPadded(totalMlpFloats, 0.0f);
    std::vector<float> mlpVPadded(totalMlpFloats, 0.0f);
    std::vector<uint32_t> state(static_cast<size_t>(netCount) * kTrainStateStrideU32, 0u);

    for (uint32_t n = 0; n < netCount; ++n) {
        const size_t srcOff = static_cast<size_t>(n) * im.mlpParamsPerNet;
        const size_t dstOff = static_cast<size_t>(n) * im.mlpStrideFloats;
        std::memcpy(mlpMasterPadded.data() + dstOff, cpuNet.mlpMasterParams().data() + srcOff,
                    im.mlpParamsPerNet * sizeof(float));
        std::memcpy(mlpEmaPadded.data() + dstOff, cpuNet.mlpEmaParams().data() + srcOff,
                    im.mlpParamsPerNet * sizeof(float));

        const auto& optSt = cpuNet.mlpOptimStates()[n];
        if (optSt.m.size() == im.mlpParamsPerNet) {
            std::memcpy(mlpMPadded.data() + dstOff, optSt.m.data(), im.mlpParamsPerNet * sizeof(float));
        }
        if (optSt.v.size() == im.mlpParamsPerNet) {
            std::memcpy(mlpVPadded.data() + dstOff, optSt.v.data(), im.mlpParamsPerNet * sizeof(float));
        }
        const uint32_t encStep = (im.encParamsPerNet > 0 && n < cpuNet.encOptimStates().size())
            ? static_cast<uint32_t>(cpuNet.encOptimStates()[n].step) : 0u;
        const float scale = im.cfg.optimizer.dynamicLossScale ? optSt.currentLossScale : im.cfg.optimizer.lossScale;
        Impl::fillTrainStateWords(state.data() + static_cast<size_t>(n) * kTrainStateStrideU32, scale,
                                  optSt.goodStepsSinceOverflow, static_cast<uint32_t>(optSt.step), encStep);
    }

    std::vector<uint16_t> mlpFp16Padded(totalMlpFloats, 0u);
    std::vector<uint16_t> mlpEmaFp16Padded(totalMlpFloats, 0u);
    floatToHalfBuffer(mlpMasterPadded, mlpFp16Padded);
    floatToHalfBuffer(mlpEmaPadded, mlpEmaFp16Padded);

    const size_t totalEncFloats = static_cast<size_t>(im.encStrideFloats) * netCount;
    std::vector<float> encMasterPadded(totalEncFloats, 0.0f);
    std::vector<float> encEmaPadded(totalEncFloats, 0.0f);
    std::vector<float> encMPadded(totalEncFloats, 0.0f);
    std::vector<float> encVPadded(totalEncFloats, 0.0f);
    std::vector<uint16_t> encFp16Padded(totalEncFloats, 0u);
    std::vector<uint16_t> encEmaFp16Padded(totalEncFloats, 0u);

    if (im.encParamsPerNet > 0) {
        const size_t encN = static_cast<size_t>(im.encParamsPerNet);
        for (uint32_t n = 0; n < netCount; ++n) {
            const size_t srcOff = static_cast<size_t>(n) * encN;
            const size_t dstOff = static_cast<size_t>(n) * static_cast<size_t>(im.encStrideFloats);
            std::memcpy(encMasterPadded.data() + dstOff, cpuNet.encMasterParams().data() + srcOff, encN * sizeof(float));
            std::memcpy(encEmaPadded.data() + dstOff, cpuNet.encEmaParams().data() + srcOff, encN * sizeof(float));

            const auto& optSt = cpuNet.encOptimStates()[n];
            if (optSt.m.size() == encN) std::memcpy(encMPadded.data() + dstOff, optSt.m.data(), encN * sizeof(float));
            if (optSt.v.size() == encN) std::memcpy(encVPadded.data() + dstOff, optSt.v.data(), encN * sizeof(float));
        }
        floatToHalfBuffer(encMasterPadded, encFp16Padded);
        floatToHalfBuffer(encEmaPadded, encEmaFp16Padded);
    }

    std::vector<StagedCopy> copies;
    auto add = [&](const GpuBuffer& dst, const void* src, VkDeviceSize bytes) {
        if (bytes > 0) copies.push_back({dst.handle(), 0, nullptr, src, bytes, 0});
    };
    add(im.mlpMasterBuf, mlpMasterPadded.data(), totalMlpFloats * sizeof(float));
    add(im.mlpEmaBuf, mlpEmaPadded.data(), totalMlpFloats * sizeof(float));
    add(im.mlpFp16Buf, mlpFp16Padded.data(), totalMlpFloats * sizeof(uint16_t));
    add(im.mlpEmaFp16Buf, mlpEmaFp16Padded.data(), totalMlpFloats * sizeof(uint16_t));
    if (im.enableTraining) {
        add(im.mlpMomentMBuf, mlpMPadded.data(), totalMlpFloats * sizeof(float));
        add(im.mlpMomentVBuf, mlpVPadded.data(), totalMlpFloats * sizeof(float));
    }
    if (im.encParamsPerNet > 0) {
        add(im.encMasterBuf, encMasterPadded.data(), totalEncFloats * sizeof(float));
        add(im.encEmaBuf, encEmaPadded.data(), totalEncFloats * sizeof(float));
        add(im.encFp16Buf, encFp16Padded.data(), totalEncFloats * sizeof(uint16_t));
        add(im.encEmaFp16Buf, encEmaFp16Padded.data(), totalEncFloats * sizeof(uint16_t));
        if (im.enableTraining) {
            add(im.encMomentMBuf, encMPadded.data(), totalEncFloats * sizeof(float));
            add(im.encMomentVBuf, encVPadded.data(), totalEncFloats * sizeof(float));
        }
    }

    auto stgRes = makeStaging(*im.ctx, copies, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    if (!stgRes.ok()) return stgRes.status();
    auto stg = std::move(stgRes.value());
    for (const auto& c : copies) CYNNL_TRY(stg.uploadHost(c.hostSrc, c.bytes, c.stagingOffset));

    // The train state is host-visible: written directly (the submission below makes it visible).
    CYNNL_TRY(im.lossAccumBuf.uploadHost(state.data(), state.size() * sizeof(uint32_t)));

    Status recordStatus = Status::success();
    CYNNL_TRY(submitOneShot(*im.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        const auto& tbl = im.ctx->table();
        im.ctx->barrierAllComputeTransfer(cmd); // previous GPU work on these buffers
        for (const auto& c : copies) {
            VkBufferCopy cp{c.stagingOffset, c.gpuOffset, c.bytes};
            tbl.vkCmdCopyBuffer(cmd, stg.handle(), c.gpu, 1, &cp);
        }
        if (im.enableTraining) {
            tbl.vkCmdFillBuffer(cmd, im.mlpGradsBuf.handle(), 0, VK_WHOLE_SIZE, 0u);
            if (im.encParamsPerNet > 0) tbl.vkCmdFillBuffer(cmd, im.encGradsBuf.handle(), 0, VK_WHOLE_SIZE, 0u);
        }
        im.ctx->barrierHostToCompute(cmd);
        im.ctx->barrierAllComputeTransfer(cmd);
        auto run = [&](Status st) { if (recordStatus.ok() && !st.ok()) recordStatus = st; };
        for (uint32_t n = 0; n < netCount; ++n) {
            run(im.recordQuantizeInt8(cmd, n, false));
            run(im.recordQuantizeInt8(cmd, n, true));
            run(im.recordSyncCoopWeights(cmd, n, false));
            run(im.recordSyncCoopWeights(cmd, n, true));
        }
        if (im.useCoopVecOptimalLayout) {
            im.ctx->barrierComputeToCompute(cmd);
            for (uint32_t n = 0; n < netCount; ++n) {
                run(im.recordConvertCoopVecOptimal(cmd, n, false));
                run(im.recordConvertCoopVecOptimal(cmd, n, true));
            }
        }
    }));
    if (recordStatus.ok() && im.enableTraining) im.gradsNeedClear = false;
    return recordStatus;
}

Status VkNetwork::downloadToCpu(VkQueue queue, VkCommandPool cmdPool, CpuNetwork& cpuNet) const {
    auto& im = *impl_;
    const uint32_t netCount = im.cfg.networkCount;
    CYNNL_TRY(checkCompatible(im.cfg, cpuNet.config()));
    if (cpuNet.mlpMasterParams().size() < static_cast<size_t>(im.mlpParamsPerNet) * netCount ||
        cpuNet.encMasterParams().size() < static_cast<size_t>(im.encParamsPerNet) * netCount) {
        return Status::error(StatusCode::InvalidArgument, "downloadToCpu: CpuNetwork layout does not match");
    }
    const size_t totalMlpFloats = static_cast<size_t>(im.mlpStrideFloats) * netCount;
    const size_t totalEncFloats = static_cast<size_t>(im.encStrideFloats) * netCount;
    std::vector<float> mlpMaster(totalMlpFloats), mlpEma(totalMlpFloats), mlpM, mlpV;
    std::vector<float> encMaster(totalEncFloats), encEma(totalEncFloats), encM, encV;

    std::vector<StagedCopy> copies;
    auto add = [&](const GpuBuffer& src, void* dst, VkDeviceSize bytes) {
        if (bytes > 0) copies.push_back({src.handle(), 0, dst, nullptr, bytes, 0});
    };
    add(im.mlpMasterBuf, mlpMaster.data(), totalMlpFloats * sizeof(float));
    add(im.mlpEmaBuf, mlpEma.data(), totalMlpFloats * sizeof(float));
    if (im.enableTraining) {
        mlpM.resize(totalMlpFloats);
        mlpV.resize(totalMlpFloats);
        add(im.mlpMomentMBuf, mlpM.data(), totalMlpFloats * sizeof(float));
        add(im.mlpMomentVBuf, mlpV.data(), totalMlpFloats * sizeof(float));
    }
    if (im.encParamsPerNet > 0) {
        add(im.encMasterBuf, encMaster.data(), totalEncFloats * sizeof(float));
        add(im.encEmaBuf, encEma.data(), totalEncFloats * sizeof(float));
        if (im.enableTraining) {
            encM.resize(totalEncFloats);
            encV.resize(totalEncFloats);
            add(im.encMomentMBuf, encM.data(), totalEncFloats * sizeof(float));
            add(im.encMomentVBuf, encV.data(), totalEncFloats * sizeof(float));
        }
    }

    auto stgRes = makeStaging(*im.ctx, copies, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!stgRes.ok()) return stgRes.status();
    auto stg = std::move(stgRes.value());

    CYNNL_TRY(submitOneShot(*im.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        im.ctx->barrierAllComputeTransfer(cmd);
        for (const auto& c : copies) {
            VkBufferCopy cp{c.gpuOffset, c.stagingOffset, c.bytes};
            im.ctx->table().vkCmdCopyBuffer(cmd, c.gpu, stg.handle(), 1, &cp);
        }
        im.ctx->barrierToHost(cmd);
    }));
    for (const auto& c : copies) CYNNL_TRY(stg.downloadHost(c.host, c.bytes, c.stagingOffset));

    std::vector<uint32_t> state(static_cast<size_t>(netCount) * kTrainStateStrideU32, 0u);
    CYNNL_TRY(im.lossAccumBuf.downloadHost(state.data(), state.size() * sizeof(uint32_t)));

    const size_t mlpN = im.mlpParamsPerNet;
    const size_t encN = static_cast<size_t>(im.encParamsPerNet);
    for (uint32_t n = 0; n < netCount; ++n) {
        const size_t gOff = static_cast<size_t>(n) * im.mlpStrideFloats;
        const size_t cOff = static_cast<size_t>(n) * mlpN;
        std::memcpy(cpuNet.mlpMasterParams().data() + cOff, mlpMaster.data() + gOff, mlpN * sizeof(float));
        std::memcpy(cpuNet.mlpEmaParams().data() + cOff, mlpEma.data() + gOff, mlpN * sizeof(float));

        const uint32_t* words = state.data() + static_cast<size_t>(n) * kTrainStateStrideU32;
        if (n < cpuNet.mlpOptimStates().size()) {
            auto& os = cpuNet.mlpOptimStates()[n];
            if (im.enableTraining) {
                os.m.assign(mlpM.begin() + gOff, mlpM.begin() + gOff + mlpN);
                os.v.assign(mlpV.begin() + gOff, mlpV.begin() + gOff + mlpN);
                os.step = words[kTrainStateMlpStep];
                os.goodStepsSinceOverflow = words[kTrainStateGoodSteps];
                std::memcpy(&os.currentLossScale, &words[kTrainStateLossScale], sizeof(float));
            }
        }
        if (encN > 0) {
            const size_t geOff = static_cast<size_t>(n) * static_cast<size_t>(im.encStrideFloats);
            const size_t ceOff = static_cast<size_t>(n) * encN;
            std::memcpy(cpuNet.encMasterParams().data() + ceOff, encMaster.data() + geOff, encN * sizeof(float));
            std::memcpy(cpuNet.encEmaParams().data() + ceOff, encEma.data() + geOff, encN * sizeof(float));
            if (im.enableTraining && n < cpuNet.encOptimStates().size()) {
                auto& os = cpuNet.encOptimStates()[n];
                os.m.assign(encM.begin() + geOff, encM.begin() + geOff + encN);
                os.v.assign(encV.begin() + geOff, encV.begin() + geOff + encN);
                os.step = words[kTrainStateEncStep];
                os.goodStepsSinceOverflow = words[kTrainStateGoodSteps];
                std::memcpy(&os.currentLossScale, &words[kTrainStateLossScale], sizeof(float));
            }
        }
    }

    cpuNet.syncDerivedWeights();
    return Status::success();
}

// ---------------------------------------------------------------------------
// Non-blocking weight readback (I10) and partial updates (I12)
// Readback layout, per selected set in the order Master then Ema:
//   MLP  : networkCount * mlpStride floats (each network padded to a multiple of 16 floats)
//   Enc. : networkCount * encStride floats (absent when the encoding has no parameters)
// ---------------------------------------------------------------------------
namespace {
uint32_t weightSetCount(WeightSet set) noexcept {
    return ((static_cast<uint32_t>(set) & 1u) ? 1u : 0u) + ((static_cast<uint32_t>(set) & 2u) ? 1u : 0u);
}
} // namespace

uint64_t VkNetwork::weightsReadbackBytes(WeightSet set) const noexcept {
    const uint64_t perSet = (static_cast<uint64_t>(impl_->mlpStrideFloats) + impl_->encStrideFloats) *
                            impl_->cfg.networkCount * sizeof(float);
    return perSet * weightSetCount(set);
}

Status VkNetwork::recordWeightsReadback(VkCommandBuffer cmd, BufferSlice dst, WeightSet set) const {
    auto& im = *impl_;
    if (weightSetCount(set) == 0u) return Status::error(StatusCode::InvalidArgument, "recordWeightsReadback: empty WeightSet");
    if (!dst.valid() || dst.size < weightsReadbackBytes(set)) {
        return Status::error(StatusCode::InvalidArgument, "recordWeightsReadback: destination smaller than weightsReadbackBytes()");
    }
    const VkDeviceSize mlpBytes = static_cast<VkDeviceSize>(im.mlpStrideFloats) * im.cfg.networkCount * sizeof(float);
    const VkDeviceSize encBytes = static_cast<VkDeviceSize>(im.encStrideFloats) * im.cfg.networkCount * sizeof(float);
    im.entryBarrier(cmd);
    VkDeviceSize off = dst.offset;
    auto copy = [&](const GpuBuffer& src, VkDeviceSize bytes) {
        if (bytes == 0) return;
        VkBufferCopy cp{0, off, bytes};
        im.ctx->table().vkCmdCopyBuffer(cmd, src.handle(), dst.buffer, 1, &cp);
        off += bytes;
    };
    if (static_cast<uint32_t>(set) & 1u) { copy(im.mlpMasterBuf, mlpBytes); copy(im.encMasterBuf, encBytes); }
    if (static_cast<uint32_t>(set) & 2u) {
        const bool ema = im.cfg.ema.enabled;
        copy(ema ? im.mlpEmaBuf : im.mlpMasterBuf, mlpBytes);
        copy(ema ? im.encEmaBuf : im.encMasterBuf, encBytes);
    }
    im.ctx->barrierToHost(cmd);
    return Status::success();
}

Status VkNetwork::applyWeightsReadback(const void* data, uint64_t bytes, CpuNetwork& cpuNet, WeightSet set) const {
    auto& im = *impl_;
    CYNNL_TRY(checkCompatible(im.cfg, cpuNet.config()));
    if (data == nullptr || weightSetCount(set) == 0u || bytes < weightsReadbackBytes(set)) {
        return Status::error(StatusCode::InvalidArgument, "applyWeightsReadback: buffer smaller than weightsReadbackBytes()");
    }
    const float* src = static_cast<const float*>(data);
    const uint32_t netCount = im.cfg.networkCount;
    const size_t mlpN = im.mlpParamsPerNet;
    const size_t encN = static_cast<size_t>(im.encParamsPerNet);
    auto unpack = [&](std::vector<float>& mlpDst, std::vector<float>& encDst) {
        for (uint32_t n = 0; n < netCount; ++n) {
            std::memcpy(mlpDst.data() + n * mlpN, src + static_cast<size_t>(n) * im.mlpStrideFloats, mlpN * sizeof(float));
        }
        src += static_cast<size_t>(im.mlpStrideFloats) * netCount;
        for (uint32_t n = 0; n < netCount && encN > 0; ++n) {
            std::memcpy(encDst.data() + n * encN, src + static_cast<size_t>(n) * im.encStrideFloats, encN * sizeof(float));
        }
        src += static_cast<size_t>(im.encStrideFloats) * netCount;
    };
    if (static_cast<uint32_t>(set) & 1u) unpack(cpuNet.mlpMasterParams(), cpuNet.encMasterParams());
    if (static_cast<uint32_t>(set) & 2u) unpack(cpuNet.mlpEmaParams(), cpuNet.encEmaParams());
    cpuNet.syncDerivedWeights();
    return Status::success();
}

BufferSlice VkNetwork::mlpFloatParamsSlice(uint32_t networkId, bool useEma) const noexcept {
    const BufferSlice all = mlpFloatParamsBuffer(useEma);
    const uint32_t n = std::min(networkId, impl_->cfg.networkCount - 1u);
    return {all.buffer, static_cast<VkDeviceSize>(n) * impl_->mlpStrideFloats * sizeof(float),
            static_cast<VkDeviceSize>(impl_->mlpParamsPerNet) * sizeof(float)};
}

BufferSlice VkNetwork::encodingParamsSlice(uint32_t networkId, bool useEma) const noexcept {
    if (impl_->encParamsPerNet == 0) return {};
    const BufferSlice all = encodingParamsBuffer(useEma);
    const uint32_t n = std::min(networkId, impl_->cfg.networkCount - 1u);
    return {all.buffer, static_cast<VkDeviceSize>(n) * impl_->encStrideFloats * sizeof(float),
            static_cast<VkDeviceSize>(impl_->encParamsPerNet) * sizeof(float)};
}

Status VkNetwork::uploadMlpLayer(VkQueue queue, VkCommandPool cmdPool, uint32_t networkId, uint32_t layer,
                                 std::span<const float> weights, std::span<const float> bias, bool updateEma) {
    auto& im = *impl_;
    CYNNL_TRY(im.checkNetworkId(networkId));
    if (layer >= im.numLayers) return Status::error(StatusCode::InvalidArgument, "uploadMlpLayer: layer out of range");
    const GpuLayerDesc& L = im.hostLayers[layer];
    if (weights.size() != static_cast<size_t>(L.inDim) * L.outDim) {
        return Status::error(StatusCode::InvalidArgument, "uploadMlpLayer: weights must hold outDim * inDim floats (row-major [out][in])");
    }
    if (L.useBias != 0u ? (bias.size() != L.outDim) : !bias.empty()) {
        return Status::error(StatusCode::InvalidArgument, "uploadMlpLayer: bias size does not match the layer");
    }
    for (float v : weights) if (!std::isfinite(v)) return Status::error(StatusCode::InvalidArgument, "uploadMlpLayer: non-finite weight");
    for (float v : bias) if (!std::isfinite(v)) return Status::error(StatusCode::InvalidArgument, "uploadMlpLayer: non-finite bias");

    std::vector<uint16_t> wHalf(weights.size()), bHalf(bias.size());
    floatToHalfBuffer(weights, wHalf);
    floatToHalfBuffer(bias, bHalf);

    std::vector<StagedCopy> copies;
    const VkDeviceSize netBase = static_cast<VkDeviceSize>(networkId) * im.mlpStrideFloats;
    auto add = [&](const GpuBuffer& dst, VkDeviceSize elemOff, VkDeviceSize elemSize, const void* src, VkDeviceSize n) {
        if (n > 0) copies.push_back({dst.handle(), elemOff * elemSize, nullptr, src, n * elemSize, 0});
    };
    auto addSet = [&](const GpuBuffer& f32, const GpuBuffer& f16) {
        add(f32, netBase + L.weightOffset, sizeof(float), weights.data(), weights.size());
        add(f16, netBase + L.weightOffset, sizeof(uint16_t), wHalf.data(), wHalf.size());
        add(f32, netBase + L.biasOffset, sizeof(float), bias.data(), bias.size());
        add(f16, netBase + L.biasOffset, sizeof(uint16_t), bHalf.data(), bHalf.size());
    };
    addSet(im.mlpMasterBuf, im.mlpFp16Buf);
    if (updateEma && im.cfg.ema.enabled) addSet(im.mlpEmaBuf, im.mlpEmaFp16Buf);

    auto stgRes = makeStaging(*im.ctx, copies, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    if (!stgRes.ok()) return stgRes.status();
    auto stg = std::move(stgRes.value());
    for (const auto& c : copies) CYNNL_TRY(stg.uploadHost(c.hostSrc, c.bytes, c.stagingOffset));

    Status recordStatus = Status::success();
    CYNNL_TRY(submitOneShot(*im.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        im.ctx->barrierAllComputeTransfer(cmd);
        for (const auto& c : copies) {
            VkBufferCopy cp{c.stagingOffset, c.gpuOffset, c.bytes};
            im.ctx->table().vkCmdCopyBuffer(cmd, stg.handle(), c.gpu, 1, &cp);
        }
        im.ctx->barrierAllComputeTransfer(cmd);
        auto run = [&](Status st) { if (recordStatus.ok() && !st.ok()) recordStatus = st; };
        for (bool ema : {false, true}) {
            run(im.recordQuantizeInt8(cmd, networkId, ema));
            run(im.recordSyncCoopWeights(cmd, networkId, ema));
        }
        if (im.useCoopVecOptimalLayout) {
            im.ctx->barrierComputeToCompute(cmd);
            run(im.recordConvertCoopVecOptimal(cmd, networkId, false));
            run(im.recordConvertCoopVecOptimal(cmd, networkId, true));
        }
    }));
    return recordStatus;
}

Status VkNetwork::reinitialize(VkQueue queue, VkCommandPool cmdPool, uint64_t seed) {
    NetworkConfig cfg = impl_->cfg;
    cfg.seed = seed;
    auto cpu = CpuNetwork::create(cfg);
    if (!cpu.ok()) return cpu.status();
    // Weights, EMA, moments, step counters and loss scale exactly as a fresh CpuNetwork with `seed`.
    return uploadFromCpu(queue, cmdPool, cpu.value());
}

// ---------------------------------------------------------------------------
// Train state / loss readback
// ---------------------------------------------------------------------------
Status VkNetwork::recordLossReadback(VkCommandBuffer cmd, BufferSlice dst, uint32_t networkId) const {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    if (!dst.valid() || dst.size < sizeof(float)) {
        return Status::error(StatusCode::InvalidArgument, "recordLossReadback: destination too small");
    }
    impl_->entryBarrier(cmd);
    const BufferSlice src = impl_->trainStateSlice(networkId);
    VkBufferCopy cp{src.offset + kTrainStateLoss * sizeof(uint32_t), dst.offset, sizeof(float)};
    impl_->ctx->table().vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, &cp);
    impl_->ctx->barrierAllComputeTransfer(cmd);
    return Status::success();
}

Result<VkNetwork::TrainState> VkNetwork::readTrainState(VkQueue queue, VkCommandPool cmdPool,
                                                        uint32_t networkId) const {
    CYNNL_TRY(impl_->checkNetworkId(networkId));
    CYNNL_TRY(submitOneShot(*impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        impl_->ctx->barrierToHost(cmd);
    }));
    std::array<uint32_t, kTrainStateStrideU32> w{};
    CYNNL_TRY(impl_->lossAccumBuf.downloadHost(
        w.data(), sizeof(w), static_cast<VkDeviceSize>(networkId) * kTrainStateStrideU32 * sizeof(uint32_t)));
    TrainState ts{};
    std::memcpy(&ts.loss, &w[kTrainStateLoss], sizeof(float));
    std::memcpy(&ts.lossScale, &w[kTrainStateLossScale], sizeof(float));
    ts.goodSteps = w[kTrainStateGoodSteps];
    ts.mlpStep = w[kTrainStateMlpStep];
    ts.encodingStep = w[kTrainStateEncStep];
    ts.lastSampleCount = w[kTrainStateSamples];
    ts.skippedSteps = w[kTrainStateSkipped];
    ts.lastStepApplied = w[kTrainStateActive] != 0u;
    return ts;
}

Result<uint64_t> VkNetwork::readStepCount(VkQueue queue, VkCommandPool cmdPool, uint32_t networkId) const {
    auto res = readTrainState(queue, cmdPool, networkId);
    if (!res.ok()) return res.status();
    return res.value().mlpStep;
}

Result<float> VkNetwork::readLastLoss(VkQueue queue, VkCommandPool cmdPool) const {
    auto res = readTrainState(queue, cmdPool, impl_->lastTrainedNetwork);
    if (!res.ok()) return res.status();
    return res.value().loss;
}

// ---------------------------------------------------------------------------
// Read-only BufferSlice accessors (zero-copy inline Slang integration)
// ---------------------------------------------------------------------------
BufferSlice VkNetwork::encodingSlicesBuffer() const noexcept { return impl_->slicesBuf.slice(); }
BufferSlice VkNetwork::gridLevelsBuffer() const noexcept { return impl_->gridLevelsBuf.slice(); }

BufferSlice VkNetwork::encodingParamsBuffer(bool useEma) const noexcept {
    return (useEma && impl_->cfg.ema.enabled) ? impl_->encEmaBuf.slice() : impl_->encMasterBuf.slice();
}

BufferSlice VkNetwork::encodingParamsHalfBuffer(bool useEma) const noexcept {
    return (useEma && impl_->cfg.ema.enabled) ? impl_->encEmaFp16Buf.slice() : impl_->encFp16Buf.slice();
}

BufferSlice VkNetwork::mlpLayerDescsBuffer() const noexcept { return impl_->layersBuf.slice(); }

BufferSlice VkNetwork::mlpFp16WeightsBuffer(bool useEma) const noexcept {
    return (useEma && impl_->cfg.ema.enabled) ? impl_->mlpEmaFp16Buf.slice() : impl_->mlpFp16Buf.slice();
}

BufferSlice VkNetwork::mlpInt8WeightsBuffer(bool useEma) const noexcept {
    return (useEma && impl_->cfg.ema.enabled) ? impl_->mlpEmaInt8WeightsBuf.slice() : impl_->mlpInt8WeightsBuf.slice();
}

BufferSlice VkNetwork::mlpInt8ScalesBuffer(bool useEma) const noexcept {
    return (useEma && impl_->cfg.ema.enabled) ? impl_->mlpEmaInt8ScalesBuf.slice() : impl_->mlpInt8ScalesBuf.slice();
}

BufferSlice VkNetwork::mlpFloatParamsBuffer(bool useEma) const noexcept {
    return (useEma && impl_->cfg.ema.enabled) ? impl_->mlpEmaBuf.slice() : impl_->mlpMasterBuf.slice();
}

BufferSlice VkNetwork::mlpCoopVecLayerDescsBuffer() const noexcept { return impl_->coopLayersBuf.slice(); }

BufferSlice VkNetwork::mlpCoopVecWeightsBuffer(bool useEma) const noexcept {
    const bool ema = useEma && impl_->cfg.ema.enabled;
    if (impl_->useCoopVecOptimalLayout) {
        return ema ? impl_->mlpEmaCoopVecOptBuf.slice() : impl_->mlpCoopVecOptBuf.slice();
    }
    return ema ? impl_->mlpEmaCoopWeightsBuf.slice() : impl_->mlpCoopWeightsBuf.slice();
}

BufferSlice VkNetwork::mlpCoopVecBiasesBuffer(bool useEma) const noexcept {
    return (useEma && impl_->cfg.ema.enabled) ? impl_->mlpEmaCoopBiasesBuf.slice() : impl_->mlpCoopBiasesBuf.slice();
}

// ---------------------------------------------------------------------------
// Inspection getters
// ---------------------------------------------------------------------------
const NetworkConfig& VkNetwork::config() const noexcept { return impl_->cfg; }
ExecutionBackend VkNetwork::activeInferBackend() const noexcept { return impl_->inferBackend; }
ExecutionBackend VkNetwork::activeTrainBackend() const noexcept { return impl_->trainBackend; }
bool VkNetwork::isCoopVecOptimalLayoutActive() const noexcept { return impl_->useCoopVecOptimalLayout; }
bool VkNetwork::isFusedInferenceActive() const noexcept { return impl_->enableFusedInference; }
uint32_t VkNetwork::inputDim() const noexcept { return impl_->inputDim; }
uint32_t VkNetwork::encodedDim() const noexcept { return impl_->encodedDim; }
uint32_t VkNetwork::outputDim() const noexcept { return impl_->outputDim; }
uint32_t VkNetwork::maxBatchSize() const noexcept { return std::max(impl_->maxInferBatchSize, impl_->maxTrainBatchSize); }
uint32_t VkNetwork::maxInferBatchSize() const noexcept { return impl_->maxInferBatchSize; }
uint32_t VkNetwork::maxTrainBatchSize() const noexcept { return impl_->maxTrainBatchSize; }
uint64_t VkNetwork::allocatedDeviceMemoryBytes() const noexcept { return impl_->allocatedDeviceBytes; }
BufferSlice VkNetwork::lossBuffer(uint32_t networkId) const noexcept {
    const uint32_t n = std::min(networkId, impl_->cfg.networkCount - 1u);
    const BufferSlice st = impl_->trainStateSlice(n);
    return {st.buffer, st.offset + kTrainStateLoss * sizeof(uint32_t), sizeof(float)};
}
BufferSlice VkNetwork::trainStateBuffer(uint32_t networkId) const noexcept {
    return impl_->trainStateSlice(std::min(networkId, impl_->cfg.networkCount - 1u));
}

} // namespace cynnl::vk
