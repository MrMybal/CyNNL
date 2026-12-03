// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <new>
#include <string>

namespace cynnl {

Result<CpuNetwork> CpuNetwork::create(const NetworkConfig& cfg) {
    if (auto st = validateNetworkConfig(cfg); !st.ok()) {
        return st;
    }

    auto encRes = createEncoding(cfg.encoding);
    if (!encRes.ok()) {
        return encRes.status();
    }

    const uint32_t encOutDim = encRes.value()->outputDim();
    auto mlpRes = CpuMlp::create(encOutDim, cfg.mlp, cfg.networkCount);
    if (!mlpRes.ok()) {
        return mlpRes.status();
    }

    CpuNetwork net;
    net.cfg_ = cfg;
    net.encoding_ = std::move(encRes.value());
    net.mlp_ = std::move(mlpRes.value());

    const uint64_t totalMlpParams = net.mlp_.totalParamCount();
    net.mlpMaster_.resize(static_cast<size_t>(totalMlpParams), 0.0f);
    net.mlp_.initParams(net.mlpMaster_, cfg.seed);
    net.mlpEma_ = net.mlpMaster_;

    const uint64_t encPerNet = net.encoding_->paramCount();
    const uint64_t totalEncParams = encPerNet * cfg.networkCount;
    if (totalEncParams > 0) {
        net.encMaster_.resize(static_cast<size_t>(totalEncParams), 0.0f);
        for (uint32_t n = 0; n < cfg.networkCount; ++n) {
            auto slice = std::span<float>(net.encMaster_)
                             .subspan(static_cast<size_t>(n * encPerNet), static_cast<size_t>(encPerNet));
            net.encoding_->initParams(slice, cfg.seed + 0x9E3779B97F4A7C15ull * (n + 1u));
        }
        net.encEma_ = net.encMaster_;
    }

    net.mlpOptim_.resize(cfg.networkCount);
    net.encOptim_.resize(cfg.networkCount);
    for (uint32_t n = 0; n < cfg.networkCount; ++n) {
        net.mlpOptim_[n].init(net.mlp_.paramsPerNetwork(), cfg.optimizer);
        if (encPerNet > 0) {
            net.encOptim_[n].init(static_cast<size_t>(encPerNet), cfg.optimizer);
        }
    }

    net.syncDerivedWeights();
    return net;
}

void CpuNetwork::syncDerivedWeights() {
    mlpFp16_.resize(mlpMaster_.size());
    floatToHalfBuffer(mlpMaster_, mlpFp16_);

    mlpEmaFp16_.resize(mlpEma_.size());
    floatToHalfBuffer(mlpEma_, mlpEmaFp16_);

    mlp_.quantizeInt8(mlpMaster_, mlpQuant_);
    mlp_.quantizeInt8(mlpEma_, mlpEmaQuant_);
}

// ===========================================================================
// CpuInferWorkspace
// ===========================================================================
namespace {

// Chunk size used by the workspace-free (legacy) inference entry points.
constexpr uint32_t kLegacyInferChunk = 16384u;

} // namespace

Result<CpuInferWorkspace> CpuInferWorkspace::build(const Dims& d, uint32_t maxBatch) {
    if (maxBatch == 0u) {
        return Status::error(StatusCode::InvalidArgument, "CpuInferWorkspace maxBatch must be > 0");
    }
    try {
        const size_t n = maxBatch;
        CpuInferWorkspace ws;
        ws.maxBatch_ = maxBatch;
        ws.inputDim_ = d.inputDim;
        ws.encodedDim_ = d.encodedDim;
        ws.outputDim_ = d.outputDim;
        ws.networkCount_ = d.networkCount;
        ws.mlpParamsPerNetwork_ = d.mlpParamsPerNetwork;
        ws.encoded_.assign(n * d.encodedDim, 0.0f);
        ws.encScratch_.assign(static_cast<size_t>(d.encScratchFloats), 0.0f);
        ws.fp16Params_.assign(d.mlpParamsPerNetwork, 0.0f);
        ws.stageIn_.assign(n * d.inputDim, 0.0f);
        ws.stageOut_.assign(n * d.outputDim, 0.0f);
        ws.order_.assign(n, 0u);
        ws.groupStart_.assign(static_cast<size_t>(d.networkCount) + 1u, 0u);
        detail::warmUpThreadPool(); // no allocation left for the first inference call
        return ws;
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfRange, "Out of memory while creating CpuInferWorkspace");
    }
}

Result<CpuInferWorkspace> CpuInferWorkspace::create(const CpuNetwork& network, uint32_t maxBatch) {
    Dims d;
    d.inputDim = network.inputDim();
    d.encodedDim = network.encodedDim();
    d.outputDim = network.outputDim();
    d.networkCount = network.networkCount();
    d.mlpParamsPerNetwork = network.mlpParamsPerNetwork();
    d.encScratchFloats = network.encoding().scratchFloatCount(maxBatch);
    return build(d, maxBatch);
}

Result<CpuInferWorkspace> CpuInferWorkspace::create(const NetworkConfig& cfg, uint32_t maxBatch) {
    if (auto st = validateNetworkConfig(cfg); !st.ok()) {
        return st;
    }
    auto encRes = createEncoding(cfg.encoding);
    if (!encRes.ok()) {
        return encRes.status();
    }
    const auto& enc = *encRes.value();
    auto mlpRes = CpuMlp::create(enc.outputDim(), cfg.mlp, cfg.networkCount);
    if (!mlpRes.ok()) {
        return mlpRes.status();
    }
    Dims d;
    d.inputDim = enc.inputDim();
    d.encodedDim = enc.outputDim();
    d.outputDim = cfg.mlp.outputDim;
    d.networkCount = cfg.networkCount;
    d.mlpParamsPerNetwork = mlpRes.value().paramsPerNetwork();
    d.encScratchFloats = enc.scratchFloatCount(maxBatch);
    return build(d, maxBatch);
}

// ===========================================================================
// Inference
// ===========================================================================
Status CpuNetwork::checkWorkspace(const CpuInferWorkspace& ws) const {
    if (!ws.valid() || ws.inputDim_ != inputDim() || ws.encodedDim_ != encodedDim() ||
        ws.outputDim_ != outputDim() || ws.networkCount_ != networkCount() ||
        ws.mlpParamsPerNetwork_ != mlpParamsPerNetwork() ||
        ws.encScratch_.size() < encoding_->scratchFloatCount(ws.maxBatch_)) {
        return Status::error(StatusCode::InvalidArgument, "CpuInferWorkspace does not match this network");
    }
    return Status::success();
}

void CpuNetwork::inferCore(std::span<const float> inputs, std::span<float> outputs, uint32_t n,
                           const InferScratch& scratch, bool useEma, uint32_t networkId,
                           CpuPrecisionMode mode) const {
    const uint32_t encOut = encoding_->outputDim();
    const uint64_t encPerNet = encoding_->paramCount();
    const uint32_t mlpPerNet = mlp_.paramsPerNetwork();

    std::span<const float> encParams{};
    if (encPerNet > 0) {
        const auto& srcEnc = useEma ? encEma_ : encMaster_;
        encParams = std::span<const float>(srcEnc).subspan(static_cast<size_t>(networkId * encPerNet),
                                                            static_cast<size_t>(encPerNet));
    }
    auto encoded = scratch.encoded.subspan(0, static_cast<size_t>(n) * encOut);
    encoding_->forwardWithScratch(inputs.subspan(0, static_cast<size_t>(n) * inputDim()), encParams,
                                  encoded, n, scratch.encScratch);

    const auto& srcMlp = useEma ? mlpEma_ : mlpMaster_;
    auto netParams = std::span<const float>(srcMlp).subspan(static_cast<size_t>(networkId) * mlpPerNet, mlpPerNet);
    if (mode == CpuPrecisionMode::Fp16Emulated) {
        mlp_.roundParamsToFp16(netParams, scratch.fp16Params);
        netParams = scratch.fp16Params.subspan(0, mlpPerNet);
    }
    const auto& srcQuant = useEma ? mlpEmaQuant_ : mlpQuant_;
    mlp_.forwardNetwork(encoded, netParams, outputs.subspan(0, static_cast<size_t>(n) * outputDim()), n,
                        mode, &srcQuant, networkId);
}

void CpuNetwork::infer(std::span<const float> inputs,
                       std::span<float> outputs,
                       uint32_t sampleCount,
                       bool useEmaWeights,
                       CpuPrecisionMode mode,
                       uint32_t networkId) const {
    if (sampleCount == 0u) {
        return;
    }
    // Workspace-free entry point: scratch is allocated per call, so concurrent calls are safe.
    auto wsRes = CpuInferWorkspace::create(*this, std::min(sampleCount, kLegacyInferChunk));
    assert(wsRes.ok());
    if (!wsRes.ok()) {
        return;
    }
    const Status st = infer(inputs, outputs, sampleCount, wsRes.value(), useEmaWeights, networkId, mode);
    assert(st.ok() && "CpuNetwork::infer: invalid arguments");
    (void)st;
}

Status CpuNetwork::infer(std::span<const float> inputs,
                         std::span<float> outputs,
                         uint32_t sampleCount,
                         CpuInferWorkspace& ws,
                         bool useEmaWeights,
                         uint32_t networkId,
                         CpuPrecisionMode mode) const {
    if (auto st = checkWorkspace(ws); !st.ok()) {
        return st;
    }
    if (networkId >= networkCount()) {
        return Status::error(StatusCode::OutOfRange, "networkId out of range");
    }
    if (static_cast<uint32_t>(mode) > static_cast<uint32_t>(CpuPrecisionMode::Int8Dp4aEmulated)) {
        return Status::error(StatusCode::InvalidArgument, "Invalid CpuPrecisionMode");
    }
    if (inputs.size() / inputDim() < sampleCount || outputs.size() / outputDim() < sampleCount) {
        return Status::error(StatusCode::InvalidArgument, "inputs/outputs spans are smaller than sampleCount");
    }

    const bool useEma = useEmaWeights && cfg_.ema.enabled;
    const InferScratch scratch{ws.encoded_, ws.encScratch_, ws.fp16Params_};
    for (uint32_t first = 0; first < sampleCount; first += ws.maxBatch_) {
        const uint32_t n = std::min(ws.maxBatch_, sampleCount - first);
        inferCore(inputs.subspan(static_cast<size_t>(first) * inputDim()),
                  outputs.subspan(static_cast<size_t>(first) * outputDim()),
                  n, scratch, useEma, networkId, mode);
    }
    return Status::success();
}

Status CpuNetwork::inferChunked(const InferFillFn& fillInputs,
                                const InferConsumeFn& consumeOutputs,
                                uint64_t totalSamples,
                                CpuInferWorkspace& ws,
                                bool useEmaWeights,
                                uint32_t networkId,
                                CpuPrecisionMode mode) const {
    if (auto st = checkWorkspace(ws); !st.ok()) {
        return st;
    }
    if (!fillInputs || !consumeOutputs) {
        return Status::error(StatusCode::InvalidArgument, "inferChunked requires both callbacks");
    }
    if (networkId >= networkCount()) {
        return Status::error(StatusCode::OutOfRange, "networkId out of range");
    }
    if (static_cast<uint32_t>(mode) > static_cast<uint32_t>(CpuPrecisionMode::Int8Dp4aEmulated)) {
        return Status::error(StatusCode::InvalidArgument, "Invalid CpuPrecisionMode");
    }

    const bool useEma = useEmaWeights && cfg_.ema.enabled;
    const InferScratch scratch{ws.encoded_, ws.encScratch_, ws.fp16Params_};
    const uint32_t inD = inputDim();
    const uint32_t outD = outputDim();
    try {
        for (uint64_t first = 0; first < totalSamples; first += ws.maxBatch_) {
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(ws.maxBatch_, totalSamples - first));
            auto in = std::span<float>(ws.stageIn_).subspan(0, static_cast<size_t>(n) * inD);
            auto out = std::span<float>(ws.stageOut_).subspan(0, static_cast<size_t>(n) * outD);
            fillInputs(first, n, in);
            inferCore(in, out, n, scratch, useEma, networkId, mode);
            consumeOutputs(first, n, std::span<const float>(out));
        }
    } catch (const std::exception& e) {
        return Status::error(StatusCode::InvalidArgument, std::string("inferChunked callback failed: ") + e.what());
    } catch (...) {
        return Status::error(StatusCode::InvalidArgument, "inferChunked callback failed");
    }
    return Status::success();
}

void CpuNetwork::inferMultiNetwork(std::span<const float> inputs,
                                   std::span<const uint32_t> networkIds,
                                   std::span<float> outputs,
                                   uint32_t sampleCount,
                                   bool useEmaWeights,
                                   CpuPrecisionMode mode) const {
    if (sampleCount == 0u) {
        return;
    }
    auto wsRes = CpuInferWorkspace::create(*this, std::min(sampleCount, kLegacyInferChunk));
    assert(wsRes.ok());
    if (!wsRes.ok()) {
        return;
    }
    const Status st = inferMultiNetwork(inputs, networkIds, outputs, sampleCount, wsRes.value(), useEmaWeights, mode);
    assert(st.ok() && "CpuNetwork::inferMultiNetwork: invalid arguments");
    (void)st;
}

Status CpuNetwork::inferMultiNetwork(std::span<const float> inputs,
                                     std::span<const uint32_t> networkIds,
                                     std::span<float> outputs,
                                     uint32_t sampleCount,
                                     CpuInferWorkspace& ws,
                                     bool useEmaWeights,
                                     CpuPrecisionMode mode) const {
    if (auto st = checkWorkspace(ws); !st.ok()) {
        return st;
    }
    if (static_cast<uint32_t>(mode) > static_cast<uint32_t>(CpuPrecisionMode::Int8Dp4aEmulated)) {
        return Status::error(StatusCode::InvalidArgument, "Invalid CpuPrecisionMode");
    }
    const uint32_t inD = inputDim();
    const uint32_t outD = outputDim();
    if (inputs.size() / inD < sampleCount || outputs.size() / outD < sampleCount ||
        networkIds.size() < sampleCount) {
        return Status::error(StatusCode::InvalidArgument, "inputs/networkIds/outputs spans are smaller than sampleCount");
    }
    const uint32_t nets = networkCount();
    for (uint32_t s = 0; s < sampleCount; ++s) {
        if (networkIds[s] >= nets) {
            return Status::error(StatusCode::OutOfRange, "networkIds contains an id >= networkCount");
        }
    }

    const bool useEma = useEmaWeights && cfg_.ema.enabled;
    const InferScratch scratch{ws.encoded_, ws.encScratch_, ws.fp16Params_};
    auto& start = ws.groupStart_;
    auto& order = ws.order_;

    for (uint32_t first = 0; first < sampleCount; first += ws.maxBatch_) {
        const uint32_t n = std::min(ws.maxBatch_, sampleCount - first);

        // Counting sort of the chunk by networkId (stable: keeps sample order inside a group)
        std::fill(start.begin(), start.end(), 0u);
        for (uint32_t s = 0; s < n; ++s) {
            ++start[networkIds[first + s] + 1u];
        }
        for (uint32_t g = 0; g < nets; ++g) {
            start[g + 1u] += start[g];
        }
        for (uint32_t s = 0; s < n; ++s) {
            order[start[networkIds[first + s]]++] = first + s;
        }
        // start[g] now holds the END of group g; group g spans [g ? start[g-1] : 0, start[g]).
        uint32_t groupBegin = 0;
        for (uint32_t g = 0; g < nets; ++g) {
            const uint32_t groupEnd = start[g];
            const uint32_t count = groupEnd - groupBegin;
            if (count > 0u) {
                for (uint32_t k = 0; k < count; ++k) {
                    std::memcpy(ws.stageIn_.data() + static_cast<size_t>(k) * inD,
                                inputs.data() + static_cast<size_t>(order[groupBegin + k]) * inD,
                                inD * sizeof(float));
                }
                inferCore(ws.stageIn_, ws.stageOut_, count, scratch, useEma, g, mode);
                for (uint32_t k = 0; k < count; ++k) {
                    std::memcpy(outputs.data() + static_cast<size_t>(order[groupBegin + k]) * outD,
                                ws.stageOut_.data() + static_cast<size_t>(k) * outD,
                                outD * sizeof(float));
                }
            }
            groupBegin = groupEnd;
        }
    }
    return Status::success();
}

float CpuNetwork::trainStep(std::span<const float> inputs,
                            std::span<const float> targets,
                            uint32_t sampleCount,
                            uint32_t networkId) {
    if (sampleCount == 0u) {
        return 0.0f;
    }
    if (cfg_.loss == LossType::External) {
        assert(false && "LossType::External requires trainStepFromOutputGrad");
        return std::numeric_limits<float>::quiet_NaN();
    }

    const uint32_t encOut = encodedDim();
    const uint32_t outD = outputDim();
    const uint64_t encPerNet = encoding_->paramCount();
    const uint32_t mlpPerNet = mlp_.paramsPerNetwork();

    scratchEncoded_.resize(static_cast<size_t>(sampleCount) * encOut);
    scratchPred_.resize(static_cast<size_t>(sampleCount) * outD);
    scratchDPred_.resize(static_cast<size_t>(sampleCount) * outD);

    std::span<float> encSlice{};
    if (encPerNet > 0) {
        encSlice = std::span<float>(encMaster_)
                       .subspan(static_cast<size_t>(networkId * encPerNet),
                                static_cast<size_t>(encPerNet));
    }

    // 1. Encode forward
    encoding_->forward(inputs, encSlice, scratchEncoded_, sampleCount);

    // 2. MLP forward (with cache & optional QAT STE)
    mlp_.forwardTrain(scratchEncoded_, mlpMaster_, scratchPred_, scratchCache_,
                      sampleCount, networkId, cfg_.qat);

    // 3. Loss & dPred (scaled by active lossScale)
    LossParams lp;
    lp.type = cfg_.loss;
    lp.epsilon = cfg_.lossEpsilon;
    lp.huberDelta = cfg_.huberDelta;
    lp.lossScale = mlpOptim_[networkId].currentLossScale;

    const float lossValue = computeLossAndGrad(scratchPred_, targets, scratchDPred_,
                                               sampleCount, outD, lp);

    // 4. MLP backward
    scratchDMlp_.assign(mlpMaster_.size(), 0.0f);
    std::span<float> dEncodedSpan{};
    if (encPerNet > 0) {
        scratchDEncoded_.resize(static_cast<size_t>(sampleCount) * encOut);
        dEncodedSpan = scratchDEncoded_;
    }

    mlp_.backward(scratchEncoded_, mlpMaster_, scratchCache_, scratchDPred_,
                  scratchDMlp_, dEncodedSpan, networkId, cfg_.qat);

    // 5. Encoding backward (if trainable)
    if (encPerNet > 0) {
        scratchDEnc_.assign(static_cast<size_t>(encPerNet), 0.0f);
        encoding_->backward(inputs, encSlice, scratchDEncoded_, scratchDEnc_, {}, sampleCount);
    }

    // 6. Optimizer steps (master FP32 weights + encoding params)
    auto mlpParamSlice = std::span<float>(mlpMaster_)
                             .subspan(static_cast<size_t>(networkId) * mlpPerNet, mlpPerNet);
    auto mlpGradSlice = std::span<const float>(scratchDMlp_)
                            .subspan(static_cast<size_t>(networkId) * mlpPerNet, mlpPerNet);

    const bool mlpOk = stepOptimizer(mlpParamSlice, mlpGradSlice, mlpOptim_[networkId],
                                     cfg_.optimizer, cfg_.optimizer.learningRate,
                                     mlp_.weightDecayMask());

    if (encPerNet > 0 && mlpOk) {
        // Keep encoding lossScale synchronized with MLP lossScale
        encOptim_[networkId].currentLossScale = lp.lossScale;
        stepOptimizer(encSlice, scratchDEnc_, encOptim_[networkId],
                      cfg_.optimizer, cfg_.optimizer.encodingLearningRate);
    }

    // 7. EMA update (only when optimizer step succeeded)
    if (mlpOk && cfg_.ema.enabled) {
        auto mlpEmaSlice = std::span<float>(mlpEma_)
                               .subspan(static_cast<size_t>(networkId) * mlpPerNet, mlpPerNet);
        updateEma(mlpEmaSlice, mlpParamSlice, cfg_.ema, mlpOptim_[networkId].step);

        if (encPerNet > 0) {
            auto encEmaSlice = std::span<float>(encEma_)
                                   .subspan(static_cast<size_t>(networkId * encPerNet),
                                            static_cast<size_t>(encPerNet));
            updateEma(encEmaSlice, encSlice, cfg_.ema, encOptim_[networkId].step);
        }
    }

    // 8. Sync FP16 & INT8 derived inference weights
    syncDerivedWeights();

    return lossValue;
}

Status CpuNetwork::save(const std::filesystem::path& path, SaveFlags flags) const {
    return saveNetworkToFile(*this, path, flags);
}

Result<CpuNetwork> CpuNetwork::load(const std::filesystem::path& path) {
    return loadNetworkFromFile(path);
}

} // namespace cynnl
