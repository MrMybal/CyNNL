// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynnl/core/encoding.hpp"
#include "cynnl/core/gather.hpp"
#include "cynnl/core/loss.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/optimizer.hpp"
#include "cynnl/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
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

class CpuNetwork;

// ---------------------------------------------------------------------------
// CpuInferWorkspace: every buffer CpuNetwork inference needs for up to maxBatch samples
// per internal chunk. Inference calls taking a workspace perform ZERO heap allocation
// (the thread pool is started when the workspace is created). Larger calls are processed
// in chunks of maxBatch samples. A workspace must not be used by two threads at the same
// time; use one workspace per thread (the CpuNetwork itself can be shared).
// ---------------------------------------------------------------------------
class CpuInferWorkspace {
public:
    CpuInferWorkspace() = default;

    [[nodiscard]] static Result<CpuInferWorkspace> create(const CpuNetwork& network, uint32_t maxBatch);
    [[nodiscard]] static Result<CpuInferWorkspace> create(const NetworkConfig& cfg, uint32_t maxBatch);

    [[nodiscard]] uint32_t maxBatch() const noexcept { return maxBatch_; }
    [[nodiscard]] bool valid() const noexcept { return maxBatch_ > 0u; }

private:
    friend class CpuNetwork;

    struct Dims {
        uint32_t inputDim = 0;
        uint32_t encodedDim = 0;
        uint32_t outputDim = 0;
        uint32_t networkCount = 0;
        uint32_t mlpParamsPerNetwork = 0;
        uint64_t encScratchFloats = 0;
    };
    [[nodiscard]] static Result<CpuInferWorkspace> build(const Dims& dims, uint32_t maxBatch);

    uint32_t maxBatch_ = 0;
    uint32_t inputDim_ = 0;
    uint32_t encodedDim_ = 0;
    uint32_t outputDim_ = 0;
    uint32_t networkCount_ = 0;
    uint32_t mlpParamsPerNetwork_ = 0;
    std::vector<float> encoded_;     // maxBatch * encodedDim
    std::vector<float> encScratch_;  // encoding scratch for maxBatch samples
    std::vector<float> fp16Params_;  // FP16-rounded copy of one network's MLP parameters
    std::vector<float> stageIn_;     // maxBatch * inputDim  (gathered / streamed inputs)
    std::vector<float> stageOut_;    // maxBatch * outputDim (gathered / streamed outputs)
    std::vector<uint32_t> order_;    // maxBatch sample permutation (grouping by networkId)
    std::vector<uint32_t> groupStart_; // networkCount + 1
};

// ---------------------------------------------------------------------------
// CpuNetwork thread-safety contract
//  * const member functions (infer, inferMultiNetwork, inferChunked, accessors, save,
//    serializeNetwork) are reentrant: several threads may run them concurrently on the same
//    network, provided no thread mutates it at the same time. Workspace overloads need one
//    CpuInferWorkspace per thread; the workspace-free overloads allocate their scratch per call.
//  * Non-const member functions (trainStep*, syncDerivedWeights, mutable accessors) require
//    exclusive access.
//  * Internally, batches are spread over the shared thread pool (see thread_pool.hpp).
// ---------------------------------------------------------------------------
class CpuNetwork {
public:
    static Result<CpuNetwork> create(const NetworkConfig& cfg);

    // Batched inference on a single networkId. Reentrant (allocates its scratch per call).
    void infer(std::span<const float> inputs,
               std::span<float> outputs,
               uint32_t sampleCount,
               bool useEmaWeights = true,
               CpuPrecisionMode mode = CpuPrecisionMode::Fp32,
               uint32_t networkId = 0) const;

    // Zero-allocation batched inference using a caller-owned workspace (any sampleCount:
    // processed in chunks of ws.maxBatch()). Validates sizes, networkId and the workspace.
    [[nodiscard]] Status infer(std::span<const float> inputs,
                               std::span<float> outputs,
                               uint32_t sampleCount,
                               CpuInferWorkspace& ws,
                               bool useEmaWeights = true,
                               uint32_t networkId = 0,
                               CpuPrecisionMode mode = CpuPrecisionMode::Fp32) const;

    // Streaming inference over totalSamples samples (may exceed 2^32) without ever holding
    // all inputs/outputs: for each chunk of count <= ws.maxBatch() samples starting at sample
    // `first`, fillInputs(first, count, in) must write count * inputDim() floats into `in`,
    // then consumeOutputs(first, count, out) receives count * outputDim() floats. Callbacks run
    // on the calling thread, in increasing `first` order; `in` / `out` are only valid during the
    // call. An exception thrown by a callback stops the stream and is returned as an error.
    // Results are bit-identical to a one-shot infer(). No allocation besides the callbacks'.
    using InferFillFn = std::function<void(uint64_t first, uint32_t count, std::span<float> inputs)>;
    using InferConsumeFn = std::function<void(uint64_t first, uint32_t count, std::span<const float> outputs)>;
    [[nodiscard]] Status inferChunked(const InferFillFn& fillInputs,
                                      const InferConsumeFn& consumeOutputs,
                                      uint64_t totalSamples,
                                      CpuInferWorkspace& ws,
                                      bool useEmaWeights = true,
                                      uint32_t networkId = 0,
                                      CpuPrecisionMode mode = CpuPrecisionMode::Fp32) const;

    // Batched inference where each sample selects its own networkId (cluster/material MLP).
    // Samples are grouped by networkId and each group runs as one batch. Reentrant.
    void inferMultiNetwork(std::span<const float> inputs,
                           std::span<const uint32_t> networkIds,
                           std::span<float> outputs,
                           uint32_t sampleCount,
                           bool useEmaWeights = true,
                           CpuPrecisionMode mode = CpuPrecisionMode::Fp32) const;

    // Zero-allocation variant of inferMultiNetwork.
    [[nodiscard]] Status inferMultiNetwork(std::span<const float> inputs,
                                           std::span<const uint32_t> networkIds,
                                           std::span<float> outputs,
                                           uint32_t sampleCount,
                                           CpuInferWorkspace& ws,
                                           bool useEmaWeights = true,
                                           CpuPrecisionMode mode = CpuPrecisionMode::Fp32) const;

    // Complete training step of network networkId:
    //   Encode -> MLP Forward (with optional QAT) -> Loss -> MLP Backward -> Encoding Backward
    //   -> finite check of ALL gradients -> Adam/SGD step (MLP + encoding) -> EMA update
    //   -> sync FP16/INT8 derived weights of networkId only.
    // The MLP and the encoding of a network share one loss scale (stored in
    // mlpOptimStates()[id], mirrored into encOptimStates()[id]). If any gradient is non-finite
    // nothing is updated (parameters, moments, EMA, step counts) and, with dynamicLossScale,
    // the shared loss scale backs off. Returns the loss (computed before the update).
    // Legacy entry point: arguments are only checked by asserts (Debug).
    float trainStep(std::span<const float> inputs,
                    std::span<const float> targets,
                    uint32_t sampleCount,
                    uint32_t networkId = 0);

    // ---- Checked API (S5): never crashes on bad arguments, never applies a non-finite update.
    // Errors: InvalidArgument (span too small, invalid mode / config, LossType::External for
    // tryTrainStep, non-finite loss / dLdOut / gradScale), OutOfRange (networkId, out of memory,
    // non-finite gradients). On any error, parameters, optimizer moments, step counts and EMA are
    // unchanged; the only exception is a non-finite *gradient* with dynamicLossScale enabled,
    // which halves the shared loss scale (that is what the scale is for) and returns OutOfRange.
    // sampleCount == 0 is a successful no-op (loss 0).

    // Same as infer() / inferMultiNetwork() with validation (scratch allocated per call, reentrant).
    [[nodiscard]] Status tryInfer(std::span<const float> inputs,
                                  std::span<float> outputs,
                                  uint32_t sampleCount,
                                  bool useEmaWeights = true,
                                  CpuPrecisionMode mode = CpuPrecisionMode::Fp32,
                                  uint32_t networkId = 0) const;
    [[nodiscard]] Status tryInferMultiNetwork(std::span<const float> inputs,
                                              std::span<const uint32_t> networkIds,
                                              std::span<float> outputs,
                                              uint32_t sampleCount,
                                              bool useEmaWeights = true,
                                              CpuPrecisionMode mode = CpuPrecisionMode::Fp32) const;

    // Same as trainStep() with validation; returns the loss of the batch (before the update).
    [[nodiscard]] Result<float> tryTrainStep(std::span<const float> inputs,
                                             std::span<const float> targets,
                                             uint32_t sampleCount,
                                             uint32_t networkId = 0);

    // Training from an externally computed output gradient (I1), e.g. a loss evaluated after a
    // renderer: the gradient applied to the network outputs is exactly dLdOut[i] * gradScale
    // (no hidden 1/N or 1/(N*D)); loss scaling is internal. Any LossType is accepted (cfg.loss
    // is ignored, LossType::External is meant for this). Returns lossValueForLogging.
    // With dLdOut = 2 * (y - t) and gradScale = gradScaleMeanPerOutput(N, outputDim()) this is
    // bit-identical to trainStep() with LossType::L2.
    [[nodiscard]] Result<float> trainStepFromOutputGrad(std::span<const float> inputs,
                                                        std::span<const float> dLdOut,
                                                        uint32_t sampleCount,
                                                        uint32_t networkId,
                                                        float gradScale,
                                                        float lossValueForLogging = 0.0f);

    // Reservoir training (I13): trains on batchSize samples of a pool of poolCount samples,
    // sample i of the batch being poolInputs/poolTargets[gatherIndex(seed, i, poolCount)]
    // (see gather.hpp). If sequentialIfFits && poolCount <= batchSize, the whole pool is used
    // once in order (batch = poolCount). Otherwise like tryTrainStep (same checks and errors).
    [[nodiscard]] Result<float> trainStepGather(std::span<const float> poolInputs,
                                                std::span<const float> poolTargets,
                                                uint32_t poolCount,
                                                uint32_t batchSize,
                                                uint64_t seed,
                                                bool sequentialIfFits,
                                                uint32_t networkId = 0);

    // Synchronize derived FP16 & INT8 inference buffers of ALL networks from FP32 master & EMA
    // weights. Call it after modifying mlpMasterParams() / mlpEmaParams() directly.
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
    struct InferScratch {
        std::span<float> encoded;
        std::span<float> encScratch;
        std::span<float> fp16Params;
    };

    // Inference of n samples (n <= capacity of the scratch spans), no validation.
    void inferCore(std::span<const float> inputs, std::span<float> outputs, uint32_t n,
                   const InferScratch& scratch, bool useEma, uint32_t networkId,
                   CpuPrecisionMode mode) const;
    [[nodiscard]] Status checkWorkspace(const CpuInferWorkspace& ws) const;

    void syncDerivedWeightsForNetwork(uint32_t networkId);
    [[nodiscard]] std::span<float> encMasterSlice(uint32_t networkId) noexcept;
    // Training building blocks (no validation). trainForwardInternal fills scratchEncoded_,
    // scratchPred_ and scratchCache_; trainBackwardAndUpdate consumes scratchDPred_ (already
    // multiplied by lossScale) and returns false if the update was skipped (non-finite grads).
    void trainForwardInternal(std::span<const float> inputs, uint32_t n, uint32_t networkId);
    bool trainBackwardAndUpdate(std::span<const float> inputs, uint32_t n, uint32_t networkId,
                                float lossScale);
    [[nodiscard]] Status checkTrainArgs(std::span<const float> inputs, uint32_t n, uint32_t networkId) const;
    // Backward + update after scratchDPred_ is filled; turns a skipped update into an error.
    [[nodiscard]] Result<float> finishCheckedStep(std::span<const float> inputs, uint32_t n,
                                                  uint32_t networkId, float lossScale, float loss);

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

    // Scratch buffers reused across train steps (never touched by const member functions)
    std::vector<float> scratchEncoded_;
    std::vector<float> scratchPred_;
    std::vector<float> scratchDPred_;
    std::vector<float> scratchDEncoded_;
    std::vector<float> scratchDMlp_;
    std::vector<float> scratchDEnc_;
    std::vector<float> scratchEncWork_; // IEncoding::*WithScratch buffer
    MlpForwardCache scratchCache_;
    std::vector<float> scratchGatherIn_;
    std::vector<float> scratchGatherTgt_;
};

} // namespace cynnl
