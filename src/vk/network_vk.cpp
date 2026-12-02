// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/network.hpp"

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
#include "mlp_train_bwd_dx_coopmat_spv.hpp"
#include "mlp_train_bwd_dx_coopmat_w64_spv.hpp"
#include "mlp_train_bwd_fp16_spv.hpp"
#include "mlp_train_fwd_coopmat_spv.hpp"
#include "mlp_train_fwd_coopmat_w64_spv.hpp"
#include "mlp_train_fwd_fp16_spv.hpp"
#include "optim_adam_ema_spv.hpp"
#include "quantize_int8_spv.hpp"
#include "sync_coop_weights_spv.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace cynnl::vk {

namespace {

constexpr uint32_t kDescRingSize = 256u;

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
    uint32_t workgroupSize;
    uint32_t countOffsetU32;
    uint32_t groupsY;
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
    uint32_t pad0;
    float lossEpsilon;
    float huberDelta;
    float lossScale;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

struct OptimStepPC {
    uint32_t paramCount;
    uint32_t netParamOffset;
    uint32_t optimizerType;
    uint32_t useWeightMask;
    uint32_t emaEnabled;
    uint32_t syncFp16;
    uint32_t stepIndex;
    uint32_t emaBiasWarmup;
    float learningRate;
    float beta1;
    float beta2;
    float epsilon;
    float momentum;
    float weightDecay;
    float invLossScale;
    float emaDecay;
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
    uint32_t pad0;
    float lossEpsilon;
    float huberDelta;
    float lossScale;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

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
    uint32_t pad0;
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

struct ComputePipelineBundle {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ring;
    uint32_t ringCursor = 0;

    VkDescriptorSet nextSet() noexcept {
        VkDescriptorSet s = ring[ringCursor];
        ringCursor = (ringCursor + 1u) % static_cast<uint32_t>(ring.size());
        return s;
    }

    void destroy(const VkContext& ctx) noexcept {
        const auto& tbl = ctx.table();
        if (pipeline != VK_NULL_HANDLE) tbl.vkDestroyPipeline(ctx.device(), pipeline, nullptr);
        if (pipelineLayout != VK_NULL_HANDLE) tbl.vkDestroyPipelineLayout(ctx.device(), pipelineLayout, nullptr);
        if (setLayout != VK_NULL_HANDLE) tbl.vkDestroyDescriptorSetLayout(ctx.device(), setLayout, nullptr);
        pipeline = VK_NULL_HANDLE;
        pipelineLayout = VK_NULL_HANDLE;
        setLayout = VK_NULL_HANDLE;
        ring.clear();
        ringCursor = 0;
    }
};

Status buildComputePipeline(const VkContext& ctx,
                            VkDescriptorPool pool,
                            std::span<const uint32_t> spv,
                            const char* entryName,
                            uint32_t storageBufferCount,
                            uint32_t pushConstantBytes,
                            ComputePipelineBundle& out,
                            uint32_t requiredSubgroupSize = 0) {
    const auto& tbl = ctx.table();

    std::vector<VkDescriptorSetLayoutBinding> bindings(storageBufferCount);
    for (uint32_t i = 0; i < storageBufferCount; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = storageBufferCount;
    dslci.pBindings = bindings.data();
    if (tbl.vkCreateDescriptorSetLayout(ctx.device(), &dslci, nullptr, &out.setLayout) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateDescriptorSetLayout failed");
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = pushConstantBytes;

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out.setLayout;
    plci.pushConstantRangeCount = (pushConstantBytes > 0u) ? 1u : 0u;
    plci.pPushConstantRanges = (pushConstantBytes > 0u) ? &pcr : nullptr;
    if (tbl.vkCreatePipelineLayout(ctx.device(), &plci, nullptr, &out.pipelineLayout) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreatePipelineLayout failed");
    }

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (tbl.vkCreateShaderModule(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateShaderModule failed");
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgReq{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    sgReq.requiredSubgroupSize = requiredSubgroupSize;

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = entryName;

    const auto& caps = ctx.capabilities();
    if (requiredSubgroupSize > 0u && caps.supportsSubgroupSizeControl &&
        requiredSubgroupSize >= caps.minSubgroupSize &&
        requiredSubgroupSize <= caps.maxSubgroupSize) {
        stage.pNext = &sgReq;
    }

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stage;
    cpci.layout = out.pipelineLayout;

    const VkResult pr = tbl.vkCreateComputePipelines(ctx.device(), VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipeline);
    tbl.vkDestroyShaderModule(ctx.device(), mod, nullptr);
    if (pr != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, std::string("vkCreateComputePipelines failed for ") + entryName);
    }

    std::vector<VkDescriptorSetLayout> layouts(kDescRingSize, out.setLayout);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = kDescRingSize;
    dsai.pSetLayouts = layouts.data();
    out.ring.resize(kDescRingSize, VK_NULL_HANDLE);
    if (tbl.vkAllocateDescriptorSets(ctx.device(), &dsai, out.ring.data()) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkAllocateDescriptorSets failed");
    }

    return Status::success();
}

void writeStorageDescriptors(const VkContext& ctx, VkDescriptorSet set,
                             std::span<const BufferSlice> slices) {
    std::vector<VkDescriptorBufferInfo> infos(slices.size());
    std::vector<VkWriteDescriptorSet> writes(slices.size());
    for (size_t i = 0; i < slices.size(); ++i) {
        infos[i].buffer = slices[i].buffer;
        infos[i].offset = slices[i].offset;
        infos[i].range = slices[i].size;

        writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    ctx.table().vkUpdateDescriptorSets(ctx.device(), static_cast<uint32_t>(writes.size()),
                                       writes.data(), 0, nullptr);
}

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
    const VkContext* ctx = nullptr;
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
    std::vector<uint32_t> mlpStepCounts;
    std::vector<uint32_t> encStepCounts;

    VkDescriptorPool descPool = VK_NULL_HANDLE;
    ComputePipelineBundle pipeIndirect;
    ComputePipelineBundle pipeEncodeFwd;
    ComputePipelineBundle pipeEncodeBwd;
    ComputePipelineBundle pipeInferFp16;
    ComputePipelineBundle pipeInferDp4a;
    ComputePipelineBundle pipeTrainFwd;
    ComputePipelineBundle pipeTrainBwd;
    ComputePipelineBundle pipeOptimAdamEma;
    ComputePipelineBundle pipeQuantizeInt8;
    ComputePipelineBundle pipeSyncCoop;
    ComputePipelineBundle pipeInferCoopMat;
    ComputePipelineBundle pipeTrainFwdCoopMat;
    ComputePipelineBundle pipeTrainBwdDxCoopMat;
    ComputePipelineBundle pipeTrainBwdDwCoopMat;
    ComputePipelineBundle pipeInferCoopVec;
    // v0.2 Fused single-pass inference pipelines
    ComputePipelineBundle pipeInferFusedFp16;
    ComputePipelineBundle pipeInferFusedDp4a;
    ComputePipelineBundle pipeInferFusedCoopMat;
    ComputePipelineBundle pipeInferFusedCoopVec;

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
    GpuBuffer lossAccumBuf;
    GpuBuffer indirectCmdBuf; // 64 bytes: [0]=wg64, [16]=wg32, [32]=wg16, [48]=wg64 x maxGridLevels

    ~Impl() {
        if (ctx != nullptr) {
            pipeIndirect.destroy(*ctx);
            pipeEncodeFwd.destroy(*ctx);
            pipeEncodeBwd.destroy(*ctx);
            pipeInferFp16.destroy(*ctx);
            pipeInferDp4a.destroy(*ctx);
            pipeTrainFwd.destroy(*ctx);
            pipeTrainBwd.destroy(*ctx);
            pipeOptimAdamEma.destroy(*ctx);
            pipeQuantizeInt8.destroy(*ctx);
            pipeSyncCoop.destroy(*ctx);
            pipeInferCoopMat.destroy(*ctx);
            pipeTrainFwdCoopMat.destroy(*ctx);
            pipeTrainBwdDxCoopMat.destroy(*ctx);
            pipeTrainBwdDwCoopMat.destroy(*ctx);
            pipeInferCoopVec.destroy(*ctx);
            pipeInferFusedFp16.destroy(*ctx);
            pipeInferFusedDp4a.destroy(*ctx);
            pipeInferFusedCoopMat.destroy(*ctx);
            pipeInferFusedCoopVec.destroy(*ctx);
            if (descPool != VK_NULL_HANDLE) {
                ctx->table().vkDestroyDescriptorPool(ctx->device(), descPool, nullptr);
            }
        }
    }

    void recordBuildIndirect(VkCommandBuffer cmd, BufferSlice countBuf, uint32_t maxSamples,
                             uint32_t wgSize, VkDeviceSize dstCmdOffset, uint32_t groupsY = 1u) {
        const auto& tbl = ctx->table();
        VkDescriptorSet ds = pipeIndirect.nextSet();
        const std::array<BufferSlice, 2> bufs = {
            countBuf,
            indirectCmdBuf.slice(dstCmdOffset, 16)
        };
        writeStorageDescriptors(*ctx, ds, bufs);

        IndirectDispatchPC pc{maxSamples, wgSize, 0u, groupsY};
        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeIndirect.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeIndirect.pipelineLayout,
                                    0, 1, &ds, 0, nullptr);
        tbl.vkCmdPushConstants(cmd, pipeIndirect.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, 1, 1, 1);
    }

    void recordSyncCoopWeights(VkCommandBuffer cmd, uint32_t networkId, bool forEma) {
        if (pipeSyncCoop.pipeline == VK_NULL_HANDLE) return;
        const auto& tbl = ctx->table();
        VkDescriptorSet ds = pipeSyncCoop.nextSet();
        const std::array<BufferSlice, 4> bufs = {
            coopLayersBuf.slice(),
            forEma ? mlpEmaBuf.slice() : mlpMasterBuf.slice(),
            forEma ? mlpEmaCoopWeightsBuf.slice() : mlpCoopWeightsBuf.slice(),
            forEma ? mlpEmaCoopBiasesBuf.slice() : mlpCoopBiasesBuf.slice()
        };
        writeStorageDescriptors(*ctx, ds, bufs);

        SyncCoopPC pc{};
        pc.numLayers = numLayers;
        pc.netSrcParamOffset = networkId * mlpStrideFloats;
        pc.netDstWeightHalfOffset = networkId * coopWeightHalfStride;
        pc.netDstBiasHalfOffset = networkId * coopBiasHalfStride;
        pc.totalPaddedWeightElems = coopWeightHalfStride;
        pc.totalPaddedBiasElems = coopBiasHalfStride;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSyncCoop.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSyncCoop.pipelineLayout,
                                    0, 1, &ds, 0, nullptr);
        tbl.vkCmdPushConstants(cmd, pipeSyncCoop.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
        const uint32_t maxElems = std::max(coopWeightHalfStride, coopBiasHalfStride);
        tbl.vkCmdDispatch(cmd, (maxElems + 63u) / 64u, 1, 1);
    }

    void recordConvertCoopVecOptimal(VkCommandBuffer cmd, uint32_t networkId, bool forEma) {
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        if (!useCoopVecOptimalLayout || ctx->table().vkCmdConvertCooperativeVectorMatrixNV == nullptr) {
            return;
        }
        const GpuBuffer& srcBuf = forEma ? mlpEmaCoopWeightsBuf : mlpCoopWeightsBuf;
        const GpuBuffer& dstBuf = forEma ? mlpEmaCoopVecOptBuf : mlpCoopVecOptBuf;
        if (srcBuf.deviceAddress() == 0 || dstBuf.deviceAddress() == 0) {
            return;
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

        ctx->table().vkCmdConvertCooperativeVectorMatrixNV(cmd, numLayers, infos.data());
#else
        (void)cmd; (void)networkId; (void)forEma;
#endif
    }

    void recordEncodeInternal(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                              uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                              uint32_t maxSamples, bool useEmaWeights, uint32_t networkId) {
        const auto& tbl = ctx->table();
        const bool useEma = useEmaWeights && cfg.ema.enabled;
        VkDescriptorSet ds = pipeEncodeFwd.nextSet();
        const std::array<BufferSlice, 6> bufs = {
            slicesBuf.slice(),
            gridLevelsBuf.slice(),
            inBuf,
            useEma ? encEmaBuf.slice() : encMasterBuf.slice(),
            outBuf,
            isIndirect ? countBuf : dummyCountBuf.slice()
        };
        writeStorageDescriptors(*ctx, ds, bufs);

        EncodePC pc{};
        pc.sampleCount = sampleCount;
        pc.useIndirectCount = isIndirect ? 1u : 0u;
        pc.maxSamples = maxSamples;
        pc.inputDim = inputDim;
        pc.encodedDim = encodedDim;
        pc.sliceCount = sliceCount;
        pc.netEncBaseOffset = static_cast<uint32_t>(networkId * encStrideFloats);
        pc.indirectCountOffsetU32 = 0u;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeEncodeFwd.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeEncodeFwd.pipelineLayout,
                                    0, 1, &ds, 0, nullptr);
        tbl.vkCmdPushConstants(cmd, pipeEncodeFwd.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);

        if (isIndirect) {
            tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
        } else {
            tbl.vkCmdDispatch(cmd, (sampleCount + 63u) / 64u, 1, 1);
        }
    }

    // v0.2: Single-pass FUSED Encoding (FP16 half2) + MLP Inference (zero VRAM round-trip!)
    void recordFusedInferInternal(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                                  uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                                  uint32_t maxSamples, bool useEmaWeights, uint32_t networkId) {
        const auto& tbl = ctx->table();
        const bool useEma = useEmaWeights && cfg.ema.enabled;
        const BufferSlice encFp16Slice = useEma ? encEmaFp16Buf.slice() : encFp16Buf.slice();

        if (inferBackend == ExecutionBackend::GpuCoopVec && pipeInferFusedCoopVec.pipeline != VK_NULL_HANDLE) {
            VkDescriptorSet ds = pipeInferFusedCoopVec.nextSet();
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
            writeStorageDescriptors(*ctx, ds, bufs);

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
            pc.indirectCountOffsetU32 = 0u;
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedCoopVec.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedCoopVec.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferFusedCoopVec.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
            } else {
                tbl.vkCmdDispatch(cmd, (sampleCount + 63u) / 64u, 1, 1);
            }
            return;
        }

        if (inferBackend == ExecutionBackend::GpuCoopMat && pipeInferFusedCoopMat.pipeline != VK_NULL_HANDLE) {
            VkDescriptorSet ds = pipeInferFusedCoopMat.nextSet();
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
            writeStorageDescriptors(*ctx, ds, bufs);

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
            pc.indirectCountOffsetU32 = 0u;
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedCoopMat.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedCoopMat.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferFusedCoopMat.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16); // wgSize = 32
            } else {
                tbl.vkCmdDispatch(cmd, (sampleCount + 31u) / 32u, 1, 1);
            }
            return;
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
        pc.indirectCountOffsetU32 = 0u;
        pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
        pc.softplusBeta = cfg.mlp.softplusBeta;
        pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

        if (inferBackend == ExecutionBackend::GpuDp4a && pipeInferFusedDp4a.pipeline != VK_NULL_HANDLE) {
            VkDescriptorSet ds = pipeInferFusedDp4a.nextSet();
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
            writeStorageDescriptors(*ctx, ds, bufs);

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedDp4a.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedDp4a.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferFusedDp4a.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
        } else {
            VkDescriptorSet ds = pipeInferFusedFp16.nextSet();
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
            writeStorageDescriptors(*ctx, ds, bufs);

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedFp16.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFusedFp16.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferFusedFp16.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
        }

        if (isIndirect) {
            tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
        } else {
            tbl.vkCmdDispatch(cmd, (sampleCount + 63u) / 64u, 1, 1);
        }
    }

    void recordMlpInferInternal(VkCommandBuffer cmd, BufferSlice encodedBuf, BufferSlice outBuf,
                                uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                                uint32_t maxSamples, bool useEmaWeights, uint32_t networkId) {
        const auto& tbl = ctx->table();
        const bool useEma = useEmaWeights && cfg.ema.enabled;

        if (inferBackend == ExecutionBackend::GpuCoopVec && pipeInferCoopVec.pipeline != VK_NULL_HANDLE) {
            VkDescriptorSet ds = pipeInferCoopVec.nextSet();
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
            writeStorageDescriptors(*ctx, ds, bufs);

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
            pc.indirectCountOffsetU32 = 0u;
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferCoopVec.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferCoopVec.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferCoopVec.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
            } else {
                tbl.vkCmdDispatch(cmd, (sampleCount + 63u) / 64u, 1, 1);
            }
            return;
        }

        if (inferBackend == ExecutionBackend::GpuCoopMat && pipeInferCoopMat.pipeline != VK_NULL_HANDLE) {
            VkDescriptorSet ds = pipeInferCoopMat.nextSet();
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
                lossAccumBuf.slice(),
                isIndirect ? countBuf : dummyCountBuf.slice()
            };
            writeStorageDescriptors(*ctx, ds, bufs);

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
            pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            pc.softplusBeta = cfg.mlp.softplusBeta;
            pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferCoopMat.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferCoopMat.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferCoopMat.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16); // wgSize = 32
            } else {
                tbl.vkCmdDispatch(cmd, (sampleCount + 31u) / 32u, 1, 1);
            }
            return;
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
        pc.indirectCountOffsetU32 = 0u;
        pc.leakyAlpha = cfg.mlp.leakyReluAlpha;
        pc.softplusBeta = cfg.mlp.softplusBeta;
        pc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

        if (inferBackend == ExecutionBackend::GpuDp4a && pipeInferDp4a.pipeline != VK_NULL_HANDLE) {
            VkDescriptorSet ds = pipeInferDp4a.nextSet();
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
            writeStorageDescriptors(*ctx, ds, bufs);

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferDp4a.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferDp4a.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferDp4a.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
        } else {
            VkDescriptorSet ds = pipeInferFp16.nextSet();
            const std::array<BufferSlice, 5> bufs = {
                layersBuf.slice(),
                useEma ? mlpEmaFp16Buf.slice() : mlpFp16Buf.slice(),
                encodedBuf,
                outBuf,
                isIndirect ? countBuf : dummyCountBuf.slice()
            };
            writeStorageDescriptors(*ctx, ds, bufs);

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFp16.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeInferFp16.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeInferFp16.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
        }

        if (isIndirect) {
            tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
        } else {
            tbl.vkCmdDispatch(cmd, (sampleCount + 63u) / 64u, 1, 1);
        }
    }

    void recordQuantizeInt8(VkCommandBuffer cmd, uint32_t networkId, bool forEma) {
        const auto& tbl = ctx->table();
        VkDescriptorSet ds = pipeQuantizeInt8.nextSet();
        const std::array<BufferSlice, 4> bufs = {
            layersBuf.slice(),
            forEma ? mlpEmaBuf.slice() : mlpMasterBuf.slice(),
            forEma ? mlpEmaInt8WeightsBuf.slice() : mlpInt8WeightsBuf.slice(),
            forEma ? mlpEmaInt8ScalesBuf.slice() : mlpInt8ScalesBuf.slice()
        };
        writeStorageDescriptors(*ctx, ds, bufs);

        QuantizeInt8PC pc{};
        pc.numLayers = numLayers;
        pc.netMlpParamOffset = networkId * mlpStrideFloats;
        pc.netQuantWeightByteOffset = networkId * quantWeightStrideBytes;
        pc.netQuantScaleOffset = networkId * quantScaleStrideFloats;

        tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeQuantizeInt8.pipeline);
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeQuantizeInt8.pipelineLayout,
                                    0, 1, &ds, 0, nullptr);
        tbl.vkCmdPushConstants(cmd, pipeQuantizeInt8.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
        tbl.vkCmdDispatch(cmd, (totalMlpOutNeurons + 63u) / 64u, 1, 1);
    }

    void recordTrainInternal(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice targetBuf,
                             uint32_t sampleCount, bool isIndirect, BufferSlice countBuf,
                             uint32_t maxSamples, uint32_t networkId) {
        if (!enableTraining || maxTrainBatchSize == 0u) return;

        const auto& tbl = ctx->table();
        const uint32_t cappedMax = std::min(maxSamples, maxTrainBatchSize);
        const uint32_t effectiveDirectCount = std::min(sampleCount, maxTrainBatchSize);
        const bool useCoopMatTrain =
            (trainBackend == ExecutionBackend::GpuCoopMat) &&
            (pipeTrainFwdCoopMat.pipeline != VK_NULL_HANDLE);

        // 1. Zero gradients & loss accumulator
        tbl.vkCmdFillBuffer(cmd, mlpGradsBuf.handle(),
                            static_cast<VkDeviceSize>(networkId * mlpStrideFloats) * sizeof(uint32_t),
                            static_cast<VkDeviceSize>(mlpStrideFloats) * sizeof(uint32_t), 0u);
        if (encParamsPerNet > 0) {
            tbl.vkCmdFillBuffer(cmd, encGradsBuf.handle(),
                                static_cast<VkDeviceSize>(networkId * encStrideFloats) * sizeof(uint32_t),
                                static_cast<VkDeviceSize>(encStrideFloats) * sizeof(uint32_t), 0u);
        }
        tbl.vkCmdFillBuffer(cmd, lossAccumBuf.handle(), 0, sizeof(uint32_t), 0u);

        if (isIndirect) {
            recordBuildIndirect(cmd, countBuf, cappedMax, 64u, 0, 1u);
            recordBuildIndirect(cmd, countBuf, cappedMax, 32u, 16, 1u);
            recordBuildIndirect(cmd, countBuf, cappedMax, 16u, 32, 1u);
            recordBuildIndirect(cmd, countBuf, cappedMax, 64u, 48, maxGridLevels);
            ctx->barrierComputeToIndirectAndCompute(cmd);
        } else {
            ctx->barrierTransferToCompute(cmd);
        }

        // 2. Encode forward (into train-sized encodedScratchBuf)
        recordEncodeInternal(cmd, inBuf, encodedScratchBuf.slice(), effectiveDirectCount,
                             isIndirect, countBuf, cappedMax, false, networkId);
        ctx->barrierComputeToCompute(cmd);

        // 3 & 4. MLP Forward + Loss + Backward (CoopMat Tensor Cores OR universal FP16)
        if (useCoopMatTrain) {
            const uint32_t splitK = (effectiveDirectCount >= 8192u || isIndirect) ? 64u
                                  : ((effectiveDirectCount >= 1024u) ? 16u : 1u);

            CoopMatPC cpc{};
            cpc.sampleCount = effectiveDirectCount;
            cpc.useIndirectCount = isIndirect ? 1u : 0u;
            cpc.maxSamples = coopMaxTrainSamples;
            cpc.inputDim = encodedDim;
            cpc.paddedInputDim = paddedEncodedDim;
            cpc.hiddenWidth = cfg.mlp.hiddenWidth;
            cpc.outputDim = outputDim;
            cpc.numLayers = numLayers;
            cpc.netWeightHalfOffset = networkId * coopWeightHalfStride;
            cpc.netBiasHalfOffset = networkId * coopBiasHalfStride;
            cpc.netMlpParamOffset = networkId * mlpStrideFloats;
            cpc.lossType = static_cast<uint32_t>(cfg.loss);
            cpc.needDEncoded = (encParamsPerNet > 0) ? 1u : 0u;
            cpc.splitK = splitK;
            cpc.indirectCountOffsetU32 = 0u;
            cpc.lossEpsilon = cfg.lossEpsilon;
            cpc.huberDelta = cfg.huberDelta;
            cpc.lossScale = cfg.optimizer.lossScale;
            cpc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            cpc.softplusBeta = cfg.mlp.softplusBeta;
            cpc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            const std::array<BufferSlice, 13> cmBufs = {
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
                lossAccumBuf.slice(),
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            // 3a. CoopMat Fused Forward
            {
                VkDescriptorSet ds = pipeTrainFwdCoopMat.nextSet();
                writeStorageDescriptors(*ctx, ds, cmBufs);
                tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainFwdCoopMat.pipeline);
                tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainFwdCoopMat.pipelineLayout,
                                            0, 1, &ds, 0, nullptr);
                tbl.vkCmdPushConstants(cmd, pipeTrainFwdCoopMat.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(cpc), &cpc);
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16);
                } else {
                    tbl.vkCmdDispatch(cmd, (effectiveDirectCount + 31u) / 32u, 1, 1);
                }
            }
            ctx->barrierComputeToCompute(cmd);

            // 4a. CoopMat Fused Loss + Backward dX
            {
                VkDescriptorSet ds = pipeTrainBwdDxCoopMat.nextSet();
                writeStorageDescriptors(*ctx, ds, cmBufs);
                tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainBwdDxCoopMat.pipeline);
                tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainBwdDxCoopMat.pipelineLayout,
                                            0, 1, &ds, 0, nullptr);
                tbl.vkCmdPushConstants(cmd, pipeTrainBwdDxCoopMat.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(cpc), &cpc);
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 16);
                } else {
                    tbl.vkCmdDispatch(cmd, (effectiveDirectCount + 31u) / 32u, 1, 1);
                }
            }
            ctx->barrierComputeToCompute(cmd);

            // 4b. CoopMat Split-K 32x32 Register-Tiled Backward dW & dB
            {
                VkDescriptorSet ds = pipeTrainBwdDwCoopMat.nextSet();
                writeStorageDescriptors(*ctx, ds, cmBufs);
                tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainBwdDwCoopMat.pipeline);
                tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainBwdDwCoopMat.pipelineLayout,
                                            0, 1, &ds, 0, nullptr);
                tbl.vkCmdPushConstants(cmd, pipeTrainBwdDwCoopMat.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(cpc), &cpc);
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
            tpc.lossType = static_cast<uint32_t>(cfg.loss);
            tpc.needDEncoded = (encParamsPerNet > 0) ? 1u : 0u;
            tpc.indirectCountOffsetU32 = 0u;
            tpc.lossEpsilon = cfg.lossEpsilon;
            tpc.huberDelta = cfg.huberDelta;
            tpc.lossScale = cfg.optimizer.lossScale;
            tpc.leakyAlpha = cfg.mlp.leakyReluAlpha;
            tpc.softplusBeta = cfg.mlp.softplusBeta;
            tpc.safeExpMaxLog = cfg.mlp.safeExpMaxLog;

            const std::array<BufferSlice, 10> trainBufs = {
                layersBuf.slice(),
                mlpMasterBuf.slice(),
                encodedScratchBuf.slice(),
                targetBuf,
                preActsBuf.slice(),
                postActsBuf.slice(),
                mlpGradsBuf.slice(),
                dEncodedBuf.slice(),
                lossAccumBuf.slice(),
                isIndirect ? countBuf : dummyCountBuf.slice()
            };

            {
                VkDescriptorSet ds = pipeTrainFwd.nextSet();
                writeStorageDescriptors(*ctx, ds, trainBufs);
                tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainFwd.pipeline);
                tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainFwd.pipelineLayout,
                                            0, 1, &ds, 0, nullptr);
                tbl.vkCmdPushConstants(cmd, pipeTrainFwd.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(tpc), &tpc);
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 0);
                } else {
                    tbl.vkCmdDispatch(cmd, (effectiveDirectCount + 63u) / 64u, 1, 1);
                }
            }
            ctx->barrierComputeToCompute(cmd);

            {
                VkDescriptorSet ds = pipeTrainBwd.nextSet();
                writeStorageDescriptors(*ctx, ds, trainBufs);
                tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainBwd.pipeline);
                tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeTrainBwd.pipelineLayout,
                                            0, 1, &ds, 0, nullptr);
                tbl.vkCmdPushConstants(cmd, pipeTrainBwd.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(tpc), &tpc);
                if (isIndirect) {
                    tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 32);
                } else {
                    tbl.vkCmdDispatch(cmd, (effectiveDirectCount + 15u) / 16u, 1, 1);
                }
            }
            ctx->barrierComputeToCompute(cmd);
        }

        // 5. Encoding Backward (overlaps with CoopMat dW on GPU!)
        if (encParamsPerNet > 0) {
            VkDescriptorSet ds = pipeEncodeBwd.nextSet();
            const std::array<BufferSlice, 6> bwdBufs = {
                slicesBuf.slice(),
                gridLevelsBuf.slice(),
                inBuf,
                dEncodedBuf.slice(),
                encGradsBuf.slice(),
                isIndirect ? countBuf : dummyCountBuf.slice()
            };
            writeStorageDescriptors(*ctx, ds, bwdBufs);

            EncodePC epc{};
            epc.sampleCount = effectiveDirectCount;
            epc.useIndirectCount = isIndirect ? 1u : 0u;
            epc.maxSamples = cappedMax;
            epc.inputDim = inputDim;
            epc.encodedDim = encodedDim;
            epc.sliceCount = sliceCount;
            epc.netEncBaseOffset = static_cast<uint32_t>(networkId * encStrideFloats);
            epc.indirectCountOffsetU32 = 0u;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeEncodeBwd.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeEncodeBwd.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeEncodeBwd.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(epc), &epc);
            if (isIndirect) {
                tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), 48);
            } else {
                tbl.vkCmdDispatch(cmd, (effectiveDirectCount + 63u) / 64u, maxGridLevels, 1);
            }
        }
        ctx->barrierComputeToCompute(cmd);

        // 6. Adam/SGD + EMA + FP16 sync for MLP
        {
            ++mlpStepCounts[networkId];
            VkDescriptorSet ds = pipeOptimAdamEma.nextSet();
            const std::array<BufferSlice, 8> optBufs = {
                mlpMasterBuf.slice(),
                mlpEmaBuf.slice(),
                mlpGradsBuf.slice(),
                mlpMomentMBuf.slice(),
                mlpMomentVBuf.slice(),
                weightMaskBuf.slice(),
                mlpFp16Buf.slice(),
                mlpEmaFp16Buf.slice()
            };
            writeStorageDescriptors(*ctx, ds, optBufs);

            OptimStepPC opc{};
            opc.paramCount = mlpParamsPerNet;
            opc.netParamOffset = networkId * mlpStrideFloats;
            opc.optimizerType = static_cast<uint32_t>(cfg.optimizer.type);
            opc.useWeightMask = 1u;
            opc.emaEnabled = cfg.ema.enabled ? 1u : 0u;
            opc.syncFp16 = 1u;
            opc.stepIndex = mlpStepCounts[networkId];
            opc.emaBiasWarmup = cfg.ema.biasCorrectedWarmup ? 1u : 0u;
            opc.learningRate = cfg.optimizer.learningRate;
            opc.beta1 = cfg.optimizer.beta1;
            opc.beta2 = cfg.optimizer.beta2;
            opc.epsilon = cfg.optimizer.epsilon;
            opc.momentum = cfg.optimizer.momentum;
            opc.weightDecay = cfg.optimizer.weightDecay;
            opc.invLossScale = 1.0f / std::max(cfg.optimizer.lossScale, 1e-12f);
            opc.emaDecay = cfg.ema.decay;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeOptimAdamEma.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeOptimAdamEma.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeOptimAdamEma.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(opc), &opc);
            const uint32_t pairs = (mlpParamsPerNet + 1u) / 2u;
            tbl.vkCmdDispatch(cmd, (pairs + 63u) / 64u, 1, 1);
        }

        // 7. Dedicated Adam/SGD + EMA + FP16 (half2) sync for Encoding parameters!
        if (encParamsPerNet > 0) {
            ++encStepCounts[networkId];
            VkDescriptorSet ds = pipeOptimAdamEma.nextSet();
            const std::array<BufferSlice, 8> encOptBufs = {
                encMasterBuf.slice(),
                encEmaBuf.slice(),
                encGradsBuf.slice(),
                encMomentMBuf.slice(),
                encMomentVBuf.slice(),
                weightMaskBuf.slice(),
                encFp16Buf.slice(),
                encEmaFp16Buf.slice()
            };
            writeStorageDescriptors(*ctx, ds, encOptBufs);

            OptimStepPC opc{};
            opc.paramCount = static_cast<uint32_t>(encParamsPerNet);
            opc.netParamOffset = static_cast<uint32_t>(networkId * encStrideFloats);
            opc.optimizerType = static_cast<uint32_t>(cfg.optimizer.type);
            opc.useWeightMask = 0u;
            opc.emaEnabled = cfg.ema.enabled ? 1u : 0u;
            opc.syncFp16 = 1u; // Sync compact FP16 half2 copy for fused inference & inline shaders!
            opc.stepIndex = encStepCounts[networkId];
            opc.emaBiasWarmup = cfg.ema.biasCorrectedWarmup ? 1u : 0u;
            opc.learningRate = cfg.optimizer.encodingLearningRate;
            opc.beta1 = cfg.optimizer.beta1;
            opc.beta2 = cfg.optimizer.beta2;
            opc.epsilon = cfg.optimizer.epsilon;
            opc.momentum = cfg.optimizer.momentum;
            opc.weightDecay = 0.0f;
            opc.invLossScale = 1.0f / std::max(cfg.optimizer.lossScale, 1e-12f);
            opc.emaDecay = cfg.ema.decay;

            tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeOptimAdamEma.pipeline);
            tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeOptimAdamEma.pipelineLayout,
                                        0, 1, &ds, 0, nullptr);
            tbl.vkCmdPushConstants(cmd, pipeOptimAdamEma.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(opc), &opc);
            const uint32_t pairs = (static_cast<uint32_t>(encParamsPerNet) + 1u) / 2u;
            tbl.vkCmdDispatch(cmd, (pairs + 63u) / 64u, 1, 1);
        }

        ctx->barrierComputeToCompute(cmd);

        // 8. Sync derived CoopMat/CoopVec or DP4a weights on GPU
        const bool needCoopSync = useCoopMatTrain ||
                                  (inferBackend == ExecutionBackend::GpuCoopMat) ||
                                  (inferBackend == ExecutionBackend::GpuCoopVec);
        if (needCoopSync) {
            recordSyncCoopWeights(cmd, networkId, false);
            if (cfg.ema.enabled) {
                recordSyncCoopWeights(cmd, networkId, true);
            }
            ctx->barrierComputeToCompute(cmd);

            if (inferBackend == ExecutionBackend::GpuCoopVec && useCoopVecOptimalLayout) {
                recordConvertCoopVecOptimal(cmd, networkId, false);
                if (cfg.ema.enabled) {
                    recordConvertCoopVecOptimal(cmd, networkId, true);
                }
                ctx->barrierComputeToCompute(cmd);
            }
        }

        if (inferBackend == ExecutionBackend::GpuDp4a) {
            recordQuantizeInt8(cmd, networkId, false);
            if (cfg.ema.enabled) {
                recordQuantizeInt8(cmd, networkId, true);
            }
            ctx->barrierComputeToCompute(cmd);
        }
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

    auto impl = std::make_unique<Impl>();
    impl->ctx = &ctx;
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
    const bool coopVecCompatible = caps.supportsCoopVec &&
                                   (impl->outputDim <= 16u) &&
                                   (impl->paddedEncodedDim <= 128u);
    const bool coopMatCompatible = caps.canUseCoopMat16x16x16 &&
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
        const bool cmTrainOk = coopMatCompatible && caps.coopMatSupportsFp32Accum;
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

    impl->mlpStepCounts.assign(info.config.networkCount, 0u);
    impl->encStepCounts.assign(info.config.networkCount, 0u);

    // Descriptor pool sized for up to 19 pipelines * kDescRingSize
    const uint32_t maxSets = 19u * kDescRingSize;
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = maxSets * 13u;

    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = maxSets;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    if (ctx.table().vkCreateDescriptorPool(ctx.device(), &dpci, nullptr, &impl->descPool) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateDescriptorPool failed");
    }

    auto checkSt = [](const Status& st) { return !st.ok(); };
    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getIndirectDispatchSpv(),
            "mainBuildIndirectDispatch", 2, sizeof(IndirectDispatchPC), impl->pipeIndirect); checkSt(st)) return st;
    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getEncodeForwardSpv(),
            "mainEncodeForward", 6, sizeof(EncodePC), impl->pipeEncodeFwd); checkSt(st)) return st;

    const auto encBwdSpv = caps.supportsFloat32AtomicAdd
        ? shaders::getEncodeBackwardAtomicf32Spv()
        : shaders::getEncodeBackwardSpv();
    if (auto st = buildComputePipeline(ctx, impl->descPool, encBwdSpv,
            "mainEncodeBackward", 6, sizeof(EncodePC), impl->pipeEncodeBwd); checkSt(st)) return st;

    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getMlpInferFp16Spv(),
            "mainInferFp16", 5, sizeof(MlpInferPC), impl->pipeInferFp16); checkSt(st)) return st;
    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getMlpInferFusedFp16Spv(),
            "mainInferFusedFp16", 8, sizeof(FusedUniversalPC), impl->pipeInferFusedFp16); checkSt(st)) return st;

    if (caps.supportsDp4a) {
        if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getMlpInferDp4aSpv(),
                "mainInferDp4a", 8, sizeof(MlpInferPC), impl->pipeInferDp4a); checkSt(st)) return st;
        if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getMlpInferFusedDp4aSpv(),
                "mainInferFusedDp4a", 11, sizeof(FusedUniversalPC), impl->pipeInferFusedDp4a); checkSt(st)) return st;
    }

    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getMlpTrainFwdFp16Spv(),
            "mainTrainForward", 10, sizeof(TrainMlpPC), impl->pipeTrainFwd); checkSt(st)) return st;
    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getMlpTrainBwdFp16Spv(),
            "mainTrainBackward", 10, sizeof(TrainMlpPC), impl->pipeTrainBwd); checkSt(st)) return st;
    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getOptimAdamEmaSpv(),
            "mainAdamEmaStep", 8, sizeof(OptimStepPC), impl->pipeOptimAdamEma); checkSt(st)) return st;
    if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getQuantizeInt8Spv(),
            "mainQuantizeInt8", 4, sizeof(QuantizeInt8PC), impl->pipeQuantizeInt8); checkSt(st)) return st;

    const bool useW64 = (info.config.mlp.hiddenWidth <= 64u) && (impl->paddedEncodedDim <= 64u);
    const bool needCoopPipelines = coopMatCompatible || coopVecCompatible;
    if (needCoopPipelines) {
        if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getSyncCoopWeightsSpv(),
                "mainSyncCoopWeights", 4, sizeof(SyncCoopPC), impl->pipeSyncCoop); checkSt(st)) return st;
    }

    if (coopMatCompatible) {
        const auto inferCmSpv = useW64 ? shaders::getMlpInferCoopmatW64Spv()
                                       : shaders::getMlpInferCoopmatSpv();
        const auto fusedCmSpv = useW64 ? shaders::getMlpInferFusedCoopmatW64Spv()
                                       : shaders::getMlpInferFusedCoopmatSpv();
        if (auto st = buildComputePipeline(ctx, impl->descPool, inferCmSpv,
                "mainInferCoopMat", 13, sizeof(CoopMatPC), impl->pipeInferCoopMat, 32u); checkSt(st)) return st;
        if (auto st = buildComputePipeline(ctx, impl->descPool, fusedCmSpv,
                "mainInferFusedCoopMat", 9, sizeof(FusedCoopMatPC), impl->pipeInferFusedCoopMat, 32u); checkSt(st)) return st;

        if (info.enableTraining && caps.coopMatSupportsFp32Accum) {
            const auto fwdCmSpv = useW64 ? shaders::getMlpTrainFwdCoopmatW64Spv()
                                         : shaders::getMlpTrainFwdCoopmatSpv();
            const auto dxCmSpv  = useW64 ? shaders::getMlpTrainBwdDxCoopmatW64Spv()
                                         : shaders::getMlpTrainBwdDxCoopmatSpv();
            const auto dwCmSpv  = caps.supportsFloat32AtomicAdd
                ? shaders::getMlpTrainBwdDwCoopmatAtomicf32Spv()
                : shaders::getMlpTrainBwdDwCoopmatSpv();

            if (auto st = buildComputePipeline(ctx, impl->descPool, fwdCmSpv,
                    "mainTrainForwardCoopMat", 13, sizeof(CoopMatPC), impl->pipeTrainFwdCoopMat, 32u); checkSt(st)) return st;
            if (auto st = buildComputePipeline(ctx, impl->descPool, dxCmSpv,
                    "mainTrainBackwardDxCoopMat", 13, sizeof(CoopMatPC), impl->pipeTrainBwdDxCoopMat, 32u); checkSt(st)) return st;
            if (auto st = buildComputePipeline(ctx, impl->descPool, dwCmSpv,
                    "mainTrainBackwardDwCoopMat", 13, sizeof(CoopMatPC), impl->pipeTrainBwdDwCoopMat, 32u); checkSt(st)) return st;
        }
    }

    if (coopVecCompatible) {
        if (auto st = buildComputePipeline(ctx, impl->descPool, shaders::getMlpInferCoopvecSpv(),
                "mainInferCoopVec", 6, sizeof(CoopVecInferPC), impl->pipeInferCoopVec); checkSt(st)) return st;
        const auto fusedCvSpv = useW64 ? shaders::getMlpInferFusedCoopvecW64Spv()
                                       : shaders::getMlpInferFusedCoopvecSpv();
        if (auto st = buildComputePipeline(ctx, impl->descPool, fusedCvSpv,
                "mainInferFusedCoopVec", 9, sizeof(FusedCoopVecPC), impl->pipeInferFusedCoopVec); checkSt(st)) return st;
    }

    // Allocate persistent GPU buffers (tracking total DEVICE_LOCAL VRAM footprint!)
    constexpr VkBufferUsageFlags kStorageUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkBufferUsageFlags kBdaUsage = caps.supportsBufferDeviceAddress
        ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u;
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
    auto allocHostInit = [&](GpuBuffer& dst, const void* data, VkDeviceSize bytes) -> Status {
        const VkDeviceSize actual = std::max<VkDeviceSize>(16, bytes);
        auto res = GpuBuffer::create(ctx, actual, kStorageUsage, kHostMem);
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
    const uint32_t actHalfStride = std::max(info.config.mlp.hiddenWidth, 16u);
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
    if (auto st = allocDev(impl->lossAccumBuf, 16); !st.ok()) return st;
    if (auto st = allocDev(impl->indirectCmdBuf, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); !st.ok()) return st;

    VkNetwork net;
    net.impl_ = std::move(impl);
    return net;
}

void VkNetwork::recordEncode(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice encodedOutBuf,
                             uint32_t sampleCount, bool useEmaWeights, uint32_t networkId) {
    if (sampleCount == 0u) return;
    impl_->recordEncodeInternal(cmd, inBuf, encodedOutBuf, sampleCount, false, {}, sampleCount,
                                useEmaWeights, networkId);
}

void VkNetwork::recordInferMlpOnly(VkCommandBuffer cmd, BufferSlice encodedInBuf, BufferSlice outBuf,
                                   uint32_t sampleCount, bool useEmaWeights, uint32_t networkId) {
    if (sampleCount == 0u) return;
    impl_->recordMlpInferInternal(cmd, encodedInBuf, outBuf, sampleCount, false, {}, sampleCount,
                                  useEmaWeights, networkId);
}

void VkNetwork::recordInfer(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                            uint32_t sampleCount, bool useEmaWeights, uint32_t networkId) {
    if (sampleCount == 0u) return;
    if (impl_->enableFusedInference) {
        impl_->recordFusedInferInternal(cmd, inBuf, outBuf, sampleCount, false, {},
                                        sampleCount, useEmaWeights, networkId);
        return;
    }
    impl_->recordEncodeInternal(cmd, inBuf, impl_->encodedScratchBuf.slice(), sampleCount, false, {},
                                sampleCount, useEmaWeights, networkId);
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->recordMlpInferInternal(cmd, impl_->encodedScratchBuf.slice(), outBuf, sampleCount, false, {},
                                  sampleCount, useEmaWeights, networkId);
}

void VkNetwork::recordInferIndirect(VkCommandBuffer cmd, BufferSlice inBuf, BufferSlice outBuf,
                                    BufferSlice indirectCountBuf, uint32_t maxSamples,
                                    bool useEmaWeights, uint32_t networkId) {
    const uint32_t capped = std::min(maxSamples, impl_->maxInferBatchSize);
    impl_->recordBuildIndirect(cmd, indirectCountBuf, capped, 64u, 0, 1u);
    impl_->recordBuildIndirect(cmd, indirectCountBuf, capped, 32u, 16, 1u);
    impl_->ctx->barrierComputeToIndirectAndCompute(cmd);

    if (impl_->enableFusedInference) {
        impl_->recordFusedInferInternal(cmd, inBuf, outBuf, capped, true,
                                        indirectCountBuf, capped, useEmaWeights, networkId);
        return;
    }
    impl_->recordEncodeInternal(cmd, inBuf, impl_->encodedScratchBuf.slice(), capped, true,
                                indirectCountBuf, capped, useEmaWeights, networkId);
    impl_->ctx->barrierComputeToCompute(cmd);
    impl_->recordMlpInferInternal(cmd, impl_->encodedScratchBuf.slice(), outBuf, capped, true,
                                  indirectCountBuf, capped, useEmaWeights, networkId);
}

void VkNetwork::recordTrainStep(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice trainTargetBuf,
                                uint32_t sampleCount, uint32_t networkId) {
    if (sampleCount == 0u) return;
    impl_->recordTrainInternal(cmd, trainInBuf, trainTargetBuf, sampleCount, false, {}, sampleCount, networkId);
}

void VkNetwork::recordTrainStepIndirect(VkCommandBuffer cmd, BufferSlice trainInBuf, BufferSlice trainTargetBuf,
                                        BufferSlice indirectCountBuf, uint32_t maxSamples, uint32_t networkId) {
    impl_->recordTrainInternal(cmd, trainInBuf, trainTargetBuf, maxSamples, true, indirectCountBuf, maxSamples, networkId);
}

Status VkNetwork::uploadFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuNetwork& cpuNet) {
    const uint32_t netCount = impl_->cfg.networkCount;
    const size_t totalMlpFloats = static_cast<size_t>(impl_->mlpStrideFloats) * netCount;

    std::vector<float> mlpMasterPadded(totalMlpFloats, 0.0f);
    std::vector<float> mlpEmaPadded(totalMlpFloats, 0.0f);
    std::vector<float> mlpMPadded(totalMlpFloats, 0.0f);
    std::vector<float> mlpVPadded(totalMlpFloats, 0.0f);

    for (uint32_t n = 0; n < netCount; ++n) {
        const size_t srcOff = static_cast<size_t>(n) * impl_->mlpParamsPerNet;
        const size_t dstOff = static_cast<size_t>(n) * impl_->mlpStrideFloats;
        std::memcpy(mlpMasterPadded.data() + dstOff, cpuNet.mlpMasterParams().data() + srcOff,
                    impl_->mlpParamsPerNet * sizeof(float));
        std::memcpy(mlpEmaPadded.data() + dstOff, cpuNet.mlpEmaParams().data() + srcOff,
                    impl_->mlpParamsPerNet * sizeof(float));

        const auto& optSt = cpuNet.mlpOptimStates()[n];
        impl_->mlpStepCounts[n] = static_cast<uint32_t>(optSt.step);
        if (optSt.m.size() == impl_->mlpParamsPerNet) {
            std::memcpy(mlpMPadded.data() + dstOff, optSt.m.data(), impl_->mlpParamsPerNet * sizeof(float));
        }
        if (optSt.v.size() == impl_->mlpParamsPerNet) {
            std::memcpy(mlpVPadded.data() + dstOff, optSt.v.data(), impl_->mlpParamsPerNet * sizeof(float));
        }
    }

    std::vector<uint16_t> mlpFp16Padded(totalMlpFloats, 0u);
    std::vector<uint16_t> mlpEmaFp16Padded(totalMlpFloats, 0u);
    floatToHalfBuffer(mlpMasterPadded, mlpFp16Padded);
    floatToHalfBuffer(mlpEmaPadded, mlpEmaFp16Padded);

    const size_t totalEncFloats = static_cast<size_t>(impl_->encStrideFloats) * netCount;
    std::vector<float> encMasterPadded(totalEncFloats, 0.0f);
    std::vector<float> encEmaPadded(totalEncFloats, 0.0f);
    std::vector<float> encMPadded(totalEncFloats, 0.0f);
    std::vector<float> encVPadded(totalEncFloats, 0.0f);
    std::vector<uint16_t> encFp16Padded(totalEncFloats, 0u);
    std::vector<uint16_t> encEmaFp16Padded(totalEncFloats, 0u);

    if (impl_->encParamsPerNet > 0) {
        for (uint32_t n = 0; n < netCount; ++n) {
            const size_t srcOff = static_cast<size_t>(n * impl_->encParamsPerNet);
            const size_t dstOff = static_cast<size_t>(n * impl_->encStrideFloats);
            std::memcpy(encMasterPadded.data() + dstOff, cpuNet.encMasterParams().data() + srcOff,
                        static_cast<size_t>(impl_->encParamsPerNet) * sizeof(float));
            std::memcpy(encEmaPadded.data() + dstOff, cpuNet.encEmaParams().data() + srcOff,
                        static_cast<size_t>(impl_->encParamsPerNet) * sizeof(float));

            const auto& optSt = cpuNet.encOptimStates()[n];
            impl_->encStepCounts[n] = static_cast<uint32_t>(optSt.step);
            if (optSt.m.size() == impl_->encParamsPerNet) {
                std::memcpy(encMPadded.data() + dstOff, optSt.m.data(),
                            static_cast<size_t>(impl_->encParamsPerNet) * sizeof(float));
            }
            if (optSt.v.size() == impl_->encParamsPerNet) {
                std::memcpy(encVPadded.data() + dstOff, optSt.v.data(),
                            static_cast<size_t>(impl_->encParamsPerNet) * sizeof(float));
            }
        }
        floatToHalfBuffer(encMasterPadded, encFp16Padded);
        floatToHalfBuffer(encEmaPadded, encEmaFp16Padded);
    }

    auto uploadBuf = [&](const GpuBuffer& dst, const void* srcData, VkDeviceSize bytes) -> Status {
        if (bytes == 0) return Status::success();
        auto stgRes = GpuBuffer::create(*impl_->ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!stgRes.ok()) return stgRes.status();
        auto stg = std::move(stgRes.value());
        if (auto st = stg.uploadHost(srcData, bytes); !st.ok()) return st;

        return submitOneShot(*impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0, 0, bytes};
            impl_->ctx->table().vkCmdCopyBuffer(cmd, stg.handle(), dst.handle(), 1, &cp);
        });
    };

    if (auto st = uploadBuf(impl_->mlpMasterBuf, mlpMasterPadded.data(), totalMlpFloats * sizeof(float)); !st.ok()) return st;
    if (auto st = uploadBuf(impl_->mlpEmaBuf, mlpEmaPadded.data(), totalMlpFloats * sizeof(float)); !st.ok()) return st;
    if (auto st = uploadBuf(impl_->mlpFp16Buf, mlpFp16Padded.data(), totalMlpFloats * sizeof(uint16_t)); !st.ok()) return st;
    if (auto st = uploadBuf(impl_->mlpEmaFp16Buf, mlpEmaFp16Padded.data(), totalMlpFloats * sizeof(uint16_t)); !st.ok()) return st;
    if (impl_->enableTraining) {
        if (auto st = uploadBuf(impl_->mlpMomentMBuf, mlpMPadded.data(), totalMlpFloats * sizeof(float)); !st.ok()) return st;
        if (auto st = uploadBuf(impl_->mlpMomentVBuf, mlpVPadded.data(), totalMlpFloats * sizeof(float)); !st.ok()) return st;
    }

    if (impl_->encParamsPerNet > 0) {
        if (auto st = uploadBuf(impl_->encMasterBuf, encMasterPadded.data(), totalEncFloats * sizeof(float)); !st.ok()) return st;
        if (auto st = uploadBuf(impl_->encEmaBuf, encEmaPadded.data(), totalEncFloats * sizeof(float)); !st.ok()) return st;
        if (auto st = uploadBuf(impl_->encFp16Buf, encFp16Padded.data(), totalEncFloats * sizeof(uint16_t)); !st.ok()) return st;
        if (auto st = uploadBuf(impl_->encEmaFp16Buf, encEmaFp16Padded.data(), totalEncFloats * sizeof(uint16_t)); !st.ok()) return st;
        if (impl_->enableTraining) {
            if (auto st = uploadBuf(impl_->encMomentMBuf, encMPadded.data(), totalEncFloats * sizeof(float)); !st.ok()) return st;
            if (auto st = uploadBuf(impl_->encMomentVBuf, encVPadded.data(), totalEncFloats * sizeof(float)); !st.ok()) return st;
        }
    }

    return submitOneShot(*impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        for (uint32_t n = 0; n < netCount; ++n) {
            impl_->recordQuantizeInt8(cmd, n, false);
            impl_->recordQuantizeInt8(cmd, n, true);
            impl_->recordSyncCoopWeights(cmd, n, false);
            impl_->recordSyncCoopWeights(cmd, n, true);
        }
        if (impl_->useCoopVecOptimalLayout) {
            impl_->ctx->barrierComputeToCompute(cmd);
            for (uint32_t n = 0; n < netCount; ++n) {
                impl_->recordConvertCoopVecOptimal(cmd, n, false);
                impl_->recordConvertCoopVecOptimal(cmd, n, true);
            }
        }
    });
}

Status VkNetwork::downloadToCpu(VkQueue queue, VkCommandPool cmdPool, CpuNetwork& cpuNet) const {
    const uint32_t netCount = impl_->cfg.networkCount;

    auto downloadBuf = [&](const GpuBuffer& src, void* dstData, VkDeviceSize bytes) -> Status {
        if (bytes == 0) return Status::success();
        auto stgRes = GpuBuffer::create(*impl_->ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!stgRes.ok()) return stgRes.status();
        auto stg = std::move(stgRes.value());

        if (auto st = submitOneShot(*impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0, 0, bytes};
            impl_->ctx->table().vkCmdCopyBuffer(cmd, src.handle(), stg.handle(), 1, &cp);
        }); !st.ok()) {
            return st;
        }
        return stg.downloadHost(dstData, bytes);
    };

    const size_t totalMlpFloats = static_cast<size_t>(impl_->mlpStrideFloats) * netCount;
    std::vector<float> mlpMasterPadded(totalMlpFloats, 0.0f);
    std::vector<float> mlpEmaPadded(totalMlpFloats, 0.0f);
    if (auto st = downloadBuf(impl_->mlpMasterBuf, mlpMasterPadded.data(), totalMlpFloats * sizeof(float)); !st.ok()) return st;
    if (auto st = downloadBuf(impl_->mlpEmaBuf, mlpEmaPadded.data(), totalMlpFloats * sizeof(float)); !st.ok()) return st;

    for (uint32_t n = 0; n < netCount; ++n) {
        const size_t srcOff = static_cast<size_t>(n) * impl_->mlpStrideFloats;
        const size_t dstOff = static_cast<size_t>(n) * impl_->mlpParamsPerNet;
        std::memcpy(cpuNet.mlpMasterParams().data() + dstOff, mlpMasterPadded.data() + srcOff,
                    impl_->mlpParamsPerNet * sizeof(float));
        std::memcpy(cpuNet.mlpEmaParams().data() + dstOff, mlpEmaPadded.data() + srcOff,
                    impl_->mlpParamsPerNet * sizeof(float));
    }

    if (impl_->encParamsPerNet > 0) {
        const size_t totalEncFloats = static_cast<size_t>(impl_->encStrideFloats) * netCount;
        std::vector<float> encMasterPadded(totalEncFloats, 0.0f);
        std::vector<float> encEmaPadded(totalEncFloats, 0.0f);
        if (auto st = downloadBuf(impl_->encMasterBuf, encMasterPadded.data(), totalEncFloats * sizeof(float)); !st.ok()) return st;
        if (auto st = downloadBuf(impl_->encEmaBuf, encEmaPadded.data(), totalEncFloats * sizeof(float)); !st.ok()) return st;

        for (uint32_t n = 0; n < netCount; ++n) {
            const size_t srcOff = static_cast<size_t>(n * impl_->encStrideFloats);
            const size_t dstOff = static_cast<size_t>(n * impl_->encParamsPerNet);
            std::memcpy(cpuNet.encMasterParams().data() + dstOff, encMasterPadded.data() + srcOff,
                        static_cast<size_t>(impl_->encParamsPerNet) * sizeof(float));
            std::memcpy(cpuNet.encEmaParams().data() + dstOff, encEmaPadded.data() + srcOff,
                        static_cast<size_t>(impl_->encParamsPerNet) * sizeof(float));
        }
    }

    cpuNet.syncDerivedWeights();
    return Status::success();
}

Result<float> VkNetwork::readLastLoss(VkQueue queue, VkCommandPool cmdPool) const {
    auto stgRes = GpuBuffer::create(*impl_->ctx, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    auto stg = std::move(stgRes.value());

    if (auto st = submitOneShot(*impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        VkBufferCopy cp{0, 0, sizeof(float)};
        impl_->ctx->table().vkCmdCopyBuffer(cmd, impl_->lossAccumBuf.handle(), stg.handle(), 1, &cp);
    }); !st.ok()) {
        return st;
    }

    float lossVal = 0.0f;
    if (auto st = stg.downloadHost(&lossVal, sizeof(float)); !st.ok()) return st;
    return lossVal;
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
BufferSlice VkNetwork::lossBuffer() const noexcept { return impl_->lossAccumBuf.slice(0, sizeof(float)); }

} // namespace cynnl::vk
