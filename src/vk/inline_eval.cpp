// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/inline_eval.hpp"

#include "cynnl/vk/network.hpp"

#include <string>

namespace cynnl::vk {

namespace {

constexpr uint32_t kInlineMaxWidth = 128u; // CYNNL_MAX_HIDDEN
constexpr uint32_t kInlineMaxHiddenLayers = 6u; // CYNNL_MAX_LAYERS - 1
constexpr uint32_t kCoopVecMaxOutput = 64u;

constexpr uint32_t alignUp16(uint32_t v) noexcept { return (v + 15u) & ~15u; }

bool hasGridEncoding(const EncodingConfig& enc) noexcept {
    if (enc.type == EncodingType::MultiResGrid2D || enc.type == EncodingType::MultiResHashGrid3D) {
        return true;
    }
    if (enc.type == EncodingType::Composite) {
        for (const auto& sl : enc.slices) {
            if (hasGridEncoding(sl.config)) return true;
        }
    }
    return false;
}

uint32_t countLeafSlices(const EncodingConfig& enc) noexcept {
    if (enc.type != EncodingType::Composite) return 1u;
    uint32_t n = 0u;
    for (const auto& sl : enc.slices) n += countLeafSlices(sl.config);
    return n;
}

// Per-network stride of a buffer VkNetwork splits into networkCount equal slices.
Status perNetworkStride(const BufferSlice& s, uint32_t networkCount, uint32_t elemBytes,
                        const char* name, uint32_t& out) {
    const VkDeviceSize perNet = s.size / networkCount;
    if (s.size % networkCount != 0u || perNet % elemBytes != 0u || perNet / elemBytes > 0xFFFFFFFFull) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string("makeInlineEvalDesc: unexpected size of ") + name);
    }
    out = static_cast<uint32_t>(perNet / elemBytes);
    return Status::success();
}

void setUnsupported(InlinePathSupport& p, std::string reason) {
    if (p.supported || p.reason.empty()) {
        p.supported = false;
        p.reason = std::move(reason);
    }
}

} // namespace

Result<InlineEvalDesc> makeInlineEvalDesc(const VkNetwork& net, bool useEma) {
    const NetworkConfig& cfg = net.config();
    if (cfg.networkCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "makeInlineEvalDesc: networkCount is 0");
    }
    const bool ema = useEma && cfg.ema.enabled;
    const bool hasEncParams = hasGridEncoding(cfg.encoding);
    const ExecutionBackend inferBackend = net.activeInferBackend();

    InlineEvalDesc d{};
    d.inputDim = net.inputDim();
    d.encodedDim = net.encodedDim();
    d.paddedEncodedDim = alignUp16(d.encodedDim);
    d.outputDim = net.outputDim();
    d.hiddenWidth = cfg.mlp.hiddenWidth;
    d.numLayers = cfg.mlp.hiddenLayers + 1u;
    d.sliceCount = countLeafSlices(cfg.encoding);
    d.networkCount = cfg.networkCount;

    // Strides: every per-network buffer holds networkCount equal slices (VkNetwork's layout).
    if (hasEncParams) {
        if (auto st = perNetworkStride(net.encodingParamsHalfBuffer(ema), cfg.networkCount, 2u,
                                       "encodingParamsHalfBuffer", d.encParamStride); !st.ok()) {
            return st;
        }
    }
    if (auto st = perNetworkStride(net.mlpFp16WeightsBuffer(ema), cfg.networkCount, 2u,
                                   "mlpFp16WeightsBuffer", d.mlpParamStride); !st.ok()) {
        return st;
    }
    if (auto st = perNetworkStride(net.mlpInt8WeightsBuffer(ema), cfg.networkCount, 1u,
                                   "mlpInt8WeightsBuffer", d.int8WeightByteStride); !st.ok()) {
        return st;
    }
    if (auto st = perNetworkStride(net.mlpInt8ScalesBuffer(ema), cfg.networkCount, 4u,
                                   "mlpInt8ScalesBuffer", d.int8ScaleStride); !st.ok()) {
        return st;
    }
    if (auto st = perNetworkStride(net.mlpCoopVecWeightsBuffer(ema), cfg.networkCount, 1u,
                                   "mlpCoopVecWeightsBuffer", d.coopVecWeightByteStride); !st.ok()) {
        return st;
    }
    if (auto st = perNetworkStride(net.mlpCoopVecBiasesBuffer(ema), cfg.networkCount, 2u,
                                   "mlpCoopVecBiasesBuffer", d.coopVecBiasHalfStride); !st.ok()) {
        return st;
    }
    d.coopVecOptimalLayout = net.isCoopVecOptimalLayoutActive() ? 1u : 0u;

    d.flags = 0u;
    if (ema) d.flags |= kInlineFlagUseEma;
    if (inferBackend == ExecutionBackend::GpuDp4a) d.flags |= kInlineFlagDp4aLive;
    if (inferBackend == ExecutionBackend::GpuCoopVec || inferBackend == ExecutionBackend::GpuCoopMat ||
        net.activeTrainBackend() == ExecutionBackend::GpuCoopMat) {
        d.flags |= kInlineFlagCoopVecLive;
    }
    if (hasEncParams) d.flags |= kInlineFlagHasEncParams;
    if (inferBackend == ExecutionBackend::GpuCoopVec) d.flags |= kInlineFlagCoopVecReady;
    d.activeInferBackend = static_cast<uint32_t>(inferBackend);
    d.leakyAlpha = cfg.mlp.leakyReluAlpha;
    d.softplusBeta = cfg.mlp.softplusBeta;
    d.safeExpMaxLog = cfg.mlp.safeExpMaxLog;
    return d;
}

std::vector<BufferSlice> InlineInferBindings::forPath(InlinePath path) const {
    using B = InlineBinding;
    std::vector<BufferSlice> out = {(*this)[B::EncodingSlices], (*this)[B::GridLevels],
                                    (*this)[B::EncodingParamsFp16]};
    switch (path) {
    case InlinePath::Fp16:
        out.push_back((*this)[B::MlpLayers]);
        out.push_back((*this)[B::MlpFp16]);
        break;
    case InlinePath::Dp4a:
        out.push_back((*this)[B::MlpLayers]);
        out.push_back((*this)[B::Int8Weights]);
        out.push_back((*this)[B::Int8Scales]);
        out.push_back((*this)[B::MlpFp32]);
        break;
    case InlinePath::CoopVec:
        out.push_back((*this)[B::CoopLayers]);
        out.push_back((*this)[B::CoopWeights]);
        out.push_back((*this)[B::CoopBiases]);
        break;
    }
    return out;
}

InlineInferBindings inlineInferBindings(const VkNetwork& net, bool useEma) {
    using B = InlineBinding;
    InlineInferBindings b{};
    auto set = [&](B idx, BufferSlice s) { b.slices[static_cast<size_t>(idx)] = s; };
    set(B::EncodingSlices, net.encodingSlicesBuffer());
    set(B::GridLevels, net.gridLevelsBuffer());
    set(B::EncodingParamsFp16, net.encodingParamsHalfBuffer(useEma));
    set(B::MlpLayers, net.mlpLayerDescsBuffer());
    set(B::MlpFp16, net.mlpFp16WeightsBuffer(useEma));
    set(B::Int8Weights, net.mlpInt8WeightsBuffer(useEma));
    set(B::Int8Scales, net.mlpInt8ScalesBuffer(useEma));
    set(B::MlpFp32, net.mlpFloatParamsBuffer(useEma));
    set(B::CoopLayers, net.mlpCoopVecLayerDescsBuffer());
    set(B::CoopWeights, net.mlpCoopVecWeightsBuffer(useEma));
    set(B::CoopBiases, net.mlpCoopVecBiasesBuffer(useEma));
    return b;
}

Result<InlineInferAddresses> inlineInferAddresses(const VkNetwork& net, bool useEma) {
    const InlineInferBindings b = inlineInferBindings(net, useEma);
    using B = InlineBinding;
    for (const BufferSlice& slice : b.slices) {
        if (slice.address == 0u) {
            return Status::error(StatusCode::InvalidArgument,
                                 "inlineInferAddresses: the network was not created with "
                                 "VkNetworkCreateInfo::deviceAddressBuffers");
        }
    }
    InlineInferAddresses a{};
    a.encodingSlices = b[B::EncodingSlices].address;
    a.gridLevels = b[B::GridLevels].address;
    a.encodingParamsFp16 = b[B::EncodingParamsFp16].address;
    a.mlpLayers = b[B::MlpLayers].address;
    a.mlpFp16 = b[B::MlpFp16].address;
    a.int8Weights = b[B::Int8Weights].address;
    a.int8Scales = b[B::Int8Scales].address;
    a.mlpFp32 = b[B::MlpFp32].address;
    a.coopLayers = b[B::CoopLayers].address;
    a.coopWeights = b[B::CoopWeights].address;
    a.coopBiases = b[B::CoopBiases].address;
    return a;
}

Result<InlineEvalDescBuffer> InlineEvalDescBuffer::create(const VkContext& ctx, const VkNetwork& net,
                                                          bool useEma) {
    auto bufRes = GpuBuffer::create(
        ctx, sizeof(InlineEvalDesc),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!bufRes.ok()) return bufRes.status();
    InlineEvalDescBuffer out;
    out.buffer_ = std::move(bufRes.value());
    if (auto st = out.update(net, useEma); !st.ok()) return st;
    return out;
}

Status InlineEvalDescBuffer::update(const VkNetwork& net, bool useEma) {
    if (!buffer_.valid()) {
        return Status::error(StatusCode::InvalidArgument, "InlineEvalDescBuffer::update: no buffer");
    }
    auto descRes = makeInlineEvalDesc(net, useEma);
    if (!descRes.ok()) return descRes.status();
    desc_ = descRes.value();
    return buffer_.uploadHost(&desc_, sizeof(desc_));
}

InlineCompatibility queryInlineCompatibility(const NetworkConfig& cfg, const HardwareCapabilities& caps) {
    InlineCompatibility c{};
    c.fp16.supported = true;
    c.dp4a.supported = true;
    c.coopVec.supported = true;
    auto all = [&](const std::string& reason) {
        setUnsupported(c.fp16, reason);
        setUnsupported(c.dp4a, reason);
        setUnsupported(c.coopVec, reason);
    };

    if (auto st = validateNetworkConfig(cfg); !st.ok()) {
        all("invalid configuration: " + st.message);
        return c;
    }

    const uint32_t inputDim = cfg.encoding.inputDim;
    const uint32_t encodedDim = computeEncodingOutputDim(cfg.encoding);
    const uint32_t hidden = cfg.mlp.hiddenWidth;
    const uint32_t outDim = cfg.mlp.outputDim;

    if (inputDim > kInlineMaxWidth) {
        all("inputDim " + std::to_string(inputDim) + " > 128 (CYNNL_MAX_HIDDEN)");
    }
    if (encodedDim > kInlineMaxWidth) {
        all("encoded dimension " + std::to_string(encodedDim) + " > 128 (CYNNL_MAX_HIDDEN)");
    }
    if (hidden > kInlineMaxWidth) {
        all("hiddenWidth " + std::to_string(hidden) + " > 128 (CYNNL_MAX_HIDDEN)");
    }
    if (outDim > kInlineMaxWidth) {
        all("outputDim " + std::to_string(outDim) + " > 128 (CYNNL_MAX_HIDDEN)");
    }
    if (cfg.mlp.hiddenLayers > kInlineMaxHiddenLayers) {
        all("hiddenLayers " + std::to_string(cfg.mlp.hiddenLayers) + " > 6 (CYNNL_MAX_LAYERS - 1)");
    }
    if (!caps.supportsFp16) {
        all("device without shaderFloat16 / shaderInt16 (CyNNL baseline)");
    }

    if (!caps.supportsDp4a) {
        setUnsupported(c.dp4a, "device without VK_KHR_shader_integer_dot_product (DP4a)");
    }

    if (!caps.supportsCoopVec) {
        setUnsupported(c.coopVec, "device without VK_NV_cooperative_vector");
    }
    if (outDim > kCoopVecMaxOutput) {
        setUnsupported(c.coopVec, "outputDim " + std::to_string(outDim) +
                                      " > 64 (cynnlMlpEvalCoopVecOut output widths)");
    }
    if (alignUp16(encodedDim) > kInlineMaxWidth) {
        setUnsupported(c.coopVec, "padded encoded dimension " + std::to_string(alignUp16(encodedDim)) +
                                      " > 128 (cynnlMlpEvalCoopVec input)");
    }
    if (hidden != 16u && hidden != 32u && hidden != 64u && hidden != 128u) {
        setUnsupported(c.coopVec, "hiddenWidth " + std::to_string(hidden) +
                                      " not in {16, 32, 64, 128} (cynnlMlpEvalCoopVec instantiations)");
    }
    c.coopVecOptimalLayout = c.coopVec.supported && caps.coopVecSupportsOptimalLayout;
    return c;
}

bool supportsInlineBackend(ExecutionBackend backend, const HardwareCapabilities& caps) noexcept {
    switch (backend) {
    case ExecutionBackend::GpuFp16:
        return caps.supportsFp16;
    case ExecutionBackend::GpuDp4a:
        return caps.supportsFp16 && caps.supportsDp4a;
    case ExecutionBackend::GpuCoopVec:
        return caps.supportsFp16 && caps.supportsCoopVec;
    default:
        return false;
    }
}

} // namespace cynnl::vk
