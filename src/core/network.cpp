// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/network.hpp"
#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>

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

void CpuNetwork::infer(std::span<const float> inputs,
                       std::span<float> outputs,
                       uint32_t sampleCount,
                       bool useEmaWeights,
                       CpuPrecisionMode mode,
                       uint32_t networkId) const {
    if (sampleCount == 0u) {
        return;
    }

    const bool useEma = useEmaWeights && cfg_.ema.enabled;
    const uint32_t encOut = encoding_->outputDim();
    scratchEncoded_.resize(static_cast<size_t>(sampleCount) * encOut);

    std::span<const float> encParams{};
    const uint64_t encPerNet = encoding_->paramCount();
    if (encPerNet > 0) {
        const auto& srcEnc = useEma ? encEma_ : encMaster_;
        encParams = std::span<const float>(srcEnc)
                        .subspan(static_cast<size_t>(networkId * encPerNet),
                                 static_cast<size_t>(encPerNet));
    }

    encoding_->forward(inputs, encParams, scratchEncoded_, sampleCount);

    const auto& srcMlp = useEma ? mlpEma_ : mlpMaster_;
    const auto& srcQuant = useEma ? mlpEmaQuant_ : mlpQuant_;
    mlp_.forward(scratchEncoded_, srcMlp, outputs, sampleCount, networkId, mode, &srcQuant);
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

    const uint32_t inD = inputDim();
    const uint32_t encOut = encodedDim();
    const uint32_t outD = outputDim();
    const bool useEma = useEmaWeights && cfg_.ema.enabled;
    const uint64_t encPerNet = encoding_->paramCount();
    const auto& srcEnc = useEma ? encEma_ : encMaster_;
    const auto& srcMlp = useEma ? mlpEma_ : mlpMaster_;
    const auto& srcQuant = useEma ? mlpEmaQuant_ : mlpQuant_;

    parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
        std::vector<float> singleEnc(encOut);
        for (uint32_t s = begin; s < end; ++s) {
            const uint32_t netId = networkIds[s];
            const auto inSlice = inputs.subspan(static_cast<size_t>(s) * inD, inD);
            const auto outSlice = outputs.subspan(static_cast<size_t>(s) * outD, outD);

            std::span<const float> encParams{};
            if (encPerNet > 0) {
                encParams = std::span<const float>(srcEnc)
                                .subspan(static_cast<size_t>(netId * encPerNet),
                                         static_cast<size_t>(encPerNet));
            }
            encoding_->forward(inSlice, encParams, singleEnc, 1u);
            mlp_.forward(singleEnc, srcMlp, outSlice, 1u, netId, mode, &srcQuant);
        }
    });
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
