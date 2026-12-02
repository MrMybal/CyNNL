// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynnl/core/encoding.hpp"
#include "cynnl/core/loss.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/optimizer.hpp"
#include "cynnl/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace cynnl {

enum class SaveFlags : uint32_t {
    None             = 0u,
    Fp32Weights      = 1u << 0,
    Fp16Weights      = 1u << 1,
    Int8Weights      = 1u << 2,
    EmaWeights       = 1u << 3,
    EncodingParams   = 1u << 4,
    OptimizerState   = 1u << 5,
    Default          = Fp32Weights | Fp16Weights | Int8Weights | EmaWeights | EncodingParams,
    FullWithOptim    = Default | OptimizerState
};

[[nodiscard]] constexpr SaveFlags operator|(SaveFlags a, SaveFlags b) noexcept {
    return static_cast<SaveFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

[[nodiscard]] constexpr bool hasFlag(SaveFlags flags, SaveFlags bit) noexcept {
    return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(bit)) != 0u;
}

class CpuNetwork {
public:
    static Result<CpuNetwork> create(const NetworkConfig& cfg);

    // Batched inference on a single networkId
    void infer(std::span<const float> inputs,
               std::span<float> outputs,
               uint32_t sampleCount,
               bool useEmaWeights = true,
               CpuPrecisionMode mode = CpuPrecisionMode::Fp32,
               uint32_t networkId = 0) const;

    // Batched inference where each sample selects its own networkId (cluster/material MLP)
    void inferMultiNetwork(std::span<const float> inputs,
                           std::span<const uint32_t> networkIds,
                           std::span<float> outputs,
                           uint32_t sampleCount,
                           bool useEmaWeights = true,
                           CpuPrecisionMode mode = CpuPrecisionMode::Fp32) const;

    // Complete training step:
    //   Encode -> MLP Forward (with optional QAT) -> Loss -> MLP Backward
    //   -> Encoding Backward -> Adam/SGD step -> Sync FP16/INT8 -> EMA update
    float trainStep(std::span<const float> inputs,
                    std::span<const float> targets,
                    uint32_t sampleCount,
                    uint32_t networkId = 0);

    // Synchronize derived FP16 & INT8 inference buffers from FP32 master & EMA weights
    void syncDerivedWeights();

    // Serialization (.cynnl binary format)
    [[nodiscard]] Status save(const std::filesystem::path& path,
                              SaveFlags flags = SaveFlags::Default) const;
    [[nodiscard]] static Result<CpuNetwork> load(const std::filesystem::path& path);

    // Inspection & direct buffer access (for tests, grad checker, and Vulkan upload/download)
    [[nodiscard]] const NetworkConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const IEncoding& encoding() const noexcept { return *encoding_; }
    [[nodiscard]] const CpuMlp& mlp() const noexcept { return mlp_; }

    [[nodiscard]] uint32_t inputDim() const noexcept { return encoding_->inputDim(); }
    [[nodiscard]] uint32_t encodedDim() const noexcept { return encoding_->outputDim(); }
    [[nodiscard]] uint32_t outputDim() const noexcept { return mlp_.outputDim(); }
    [[nodiscard]] uint32_t networkCount() const noexcept { return cfg_.networkCount; }
    [[nodiscard]] uint64_t encParamsPerNetwork() const noexcept { return encoding_->paramCount(); }
    [[nodiscard]] uint32_t mlpParamsPerNetwork() const noexcept { return mlp_.paramsPerNetwork(); }

    [[nodiscard]] std::vector<float>& mlpMasterParams() noexcept { return mlpMaster_; }
    [[nodiscard]] const std::vector<float>& mlpMasterParams() const noexcept { return mlpMaster_; }
    [[nodiscard]] std::vector<float>& mlpEmaParams() noexcept { return mlpEma_; }
    [[nodiscard]] const std::vector<float>& mlpEmaParams() const noexcept { return mlpEma_; }

    [[nodiscard]] const std::vector<uint16_t>& mlpFp16Params() const noexcept { return mlpFp16_; }
    [[nodiscard]] const std::vector<uint16_t>& mlpEmaFp16Params() const noexcept { return mlpEmaFp16_; }
    [[nodiscard]] const QuantizedMlpWeights& mlpQuantized() const noexcept { return mlpQuant_; }
    [[nodiscard]] const QuantizedMlpWeights& mlpEmaQuantized() const noexcept { return mlpEmaQuant_; }

    [[nodiscard]] std::vector<float>& encMasterParams() noexcept { return encMaster_; }
    [[nodiscard]] const std::vector<float>& encMasterParams() const noexcept { return encMaster_; }
    [[nodiscard]] std::vector<float>& encEmaParams() noexcept { return encEma_; }
    [[nodiscard]] const std::vector<float>& encEmaParams() const noexcept { return encEma_; }

    [[nodiscard]] std::vector<OptimizerState>& mlpOptimStates() noexcept { return mlpOptim_; }
    [[nodiscard]] const std::vector<OptimizerState>& mlpOptimStates() const noexcept { return mlpOptim_; }
    [[nodiscard]] std::vector<OptimizerState>& encOptimStates() noexcept { return encOptim_; }
    [[nodiscard]] const std::vector<OptimizerState>& encOptimStates() const noexcept { return encOptim_; }

private:
    NetworkConfig cfg_{};
    std::unique_ptr<IEncoding> encoding_;
    CpuMlp mlp_;

    // MLP weights across all networks
    std::vector<float> mlpMaster_;
    std::vector<float> mlpEma_;
    std::vector<uint16_t> mlpFp16_;
    std::vector<uint16_t> mlpEmaFp16_;
    QuantizedMlpWeights mlpQuant_;
    QuantizedMlpWeights mlpEmaQuant_;

    // Trainable encoding parameters across all networks
    std::vector<float> encMaster_;
    std::vector<float> encEma_;

    // Per-network optimizer states
    std::vector<OptimizerState> mlpOptim_;
    std::vector<OptimizerState> encOptim_;

    // Scratch buffers reused across train steps
    mutable std::vector<float> scratchEncoded_;
    std::vector<float> scratchPred_;
    std::vector<float> scratchDPred_;
    std::vector<float> scratchDEncoded_;
    std::vector<float> scratchDMlp_;
    std::vector<float> scratchDEnc_;
    MlpForwardCache scratchCache_;
};

} // namespace cynnl
