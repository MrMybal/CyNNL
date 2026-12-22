// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynnl/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynnl {

// ---------------------------------------------------------------------------
// Standalone activation functions (forward & backward)
// ---------------------------------------------------------------------------
[[nodiscard]] float activateForward(Activation act, float x,
                                    float leakyAlpha = 0.01f,
                                    float softplusBeta = 1.0f,
                                    float safeExpMaxLog = 10.0f) noexcept;

[[nodiscard]] float activateBackward(Activation act, float preAct, float dOut,
                                     float leakyAlpha = 0.01f,
                                     float softplusBeta = 1.0f,
                                     float safeExpMaxLog = 10.0f) noexcept;

// ---------------------------------------------------------------------------
// Layer layout & INT8 quantized weight storage (per-output-channel symmetric)
// ---------------------------------------------------------------------------
struct MlpLayerLayout {
    uint32_t inDim = 0;
    uint32_t outDim = 0;
    uint32_t weightOffset = 0; // Offset in float elements within a single network slice
    uint32_t biasOffset = 0;   // Valid when useBias == true
    Activation activation = Activation::None;
};

struct QuantizedMlpWeights {
    std::vector<int8_t> weights; // Packed across all networks & layers (weights only, no biases)
    std::vector<float> scales;   // One FP32 scale per output neuron per layer per network
    std::vector<float> biases;   // FP32 biases (empty if !useBias)
    uint32_t weightsPerNetwork = 0;
    uint32_t scalesPerNetwork = 0;
    uint32_t biasesPerNetwork = 0;
};

// Cache of forward pre-activations & post-activations for backward pass
struct MlpForwardCache {
    uint32_t sampleCount = 0;
    std::vector<std::vector<float>> preActs;  // [layer][sampleCount * outDim]
    std::vector<std::vector<float>> postActs; // [layer][sampleCount * outDim]
    // QAT only: fake-quantized weights [layer][outDim * inDim] of network qatNetworkId, computed
    // by forwardTrain and reused by backward (which must see the same parameters).
    std::vector<std::vector<float>> qatWeights;
    uint32_t qatNetworkId = ~0u;
};

// ---------------------------------------------------------------------------
// CpuMlp: Multi-network tiny MLP supporting FP32, FP16-emu, INT8-DP4a-emu & QAT
// ---------------------------------------------------------------------------
// Thread safety: all const member functions are reentrant (no internal mutable state).
// Bits (0.4.2): the sums of a layer run over 8 fixed lanes reduced in a fixed order (matVec in
// mlp.cpp) and exp / sin / cos do not come from the C runtime, so a given network, input and thread
// count give the same bits with every compiler, system and processor.
class CpuMlp {
public:
    // Upper bound of inputDim, hiddenWidth and outputDim (per-sample buffers live on the stack).
    static constexpr uint32_t kMaxLayerDim = 128u;

    static Result<CpuMlp> create(uint32_t inputDim, const MlpConfig& cfg, uint32_t networkCount = 1);

    [[nodiscard]] uint32_t inputDim() const noexcept { return inputDim_; }
    [[nodiscard]] uint32_t outputDim() const noexcept { return cfg_.outputDim; }
    [[nodiscard]] uint32_t networkCount() const noexcept { return networkCount_; }
    [[nodiscard]] const MlpConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::span<const MlpLayerLayout> layers() const noexcept { return layers_; }

    [[nodiscard]] uint32_t paramsPerNetwork() const noexcept { return paramsPerNetwork_; }
    [[nodiscard]] uint64_t totalParamCount() const noexcept {
        return static_cast<uint64_t>(paramsPerNetwork_) * networkCount_;
    }

    // Returns boolean mask [paramsPerNetwork] where 1 = weight matrix entry, 0 = bias
    [[nodiscard]] const std::vector<uint8_t>& weightDecayMask() const noexcept { return weightMask_; }

    void initParams(std::span<float> allParams, uint64_t seed) const;

    // Quantize FP32 master weights to per-channel symmetric INT8 (compatible with GpuDp4a)
    void quantizeInt8(std::span<const float> allParams, QuantizedMlpWeights& dst) const;

    // Re-quantizes only networkId's slice of dst (dst must come from quantizeInt8 on this MLP;
    // otherwise the whole buffer is rebuilt with quantizeInt8).
    void quantizeInt8Network(std::span<const float> allParams, QuantizedMlpWeights& dst,
                             uint32_t networkId) const;

    // Inference (without cache). Allocates only for Fp16Emulated (one rounded copy of the
    // network's weights per call) and for Int8Dp4aEmulated without quantizedWeights.
    void forward(std::span<const float> inputs,
                 std::span<const float> allParams,
                 std::span<float> outputs,
                 uint32_t sampleCount,
                 uint32_t networkId = 0,
                 CpuPrecisionMode mode = CpuPrecisionMode::Fp32,
                 const QuantizedMlpWeights* quantizedWeights = nullptr) const;

    // Zero-allocation inference of a single network.
    //  - netParams: the paramsPerNetwork() floats of the network. For Fp16Emulated they must
    //    already be FP16-rounded (see roundParamsToFp16); results are then bit-identical to forward().
    //  - Int8Dp4aEmulated requires quantizedWeights (slices selected by networkId).
    void forwardNetwork(std::span<const float> inputs,
                        std::span<const float> netParams,
                        std::span<float> outputs,
                        uint32_t sampleCount,
                        CpuPrecisionMode mode,
                        const QuantizedMlpWeights* quantizedWeights,
                        uint32_t networkId) const;

    // dst[i] = roundToFp16(netParams[i]) for the first min(sizes) entries.
    void roundParamsToFp16(std::span<const float> netParams, std::span<float> dst) const noexcept;

    // Forward with activation cache (for training, supports optional QAT STE)
    void forwardTrain(std::span<const float> inputs,
                      std::span<const float> allParams,
                      std::span<float> outputs,
                      MlpForwardCache& cache,
                      uint32_t sampleCount,
                      uint32_t networkId = 0,
                      const QatConfig& qat = {}) const;

    // Backward:
    //  - dAllParams (if non-empty): ACCUMULATES (+=) parameter gradients for networkId.
    //  - dInputs (if non-empty): WRITES (=) input gradients [sampleCount * inputDim].
    void backward(std::span<const float> inputs,
                  std::span<const float> allParams,
                  const MlpForwardCache& cache,
                  std::span<const float> dOutputs,
                  std::span<float> dAllParams,
                  std::span<float> dInputs,
                  uint32_t networkId = 0,
                  const QatConfig& qat = {}) const;

    // Same as backward(), but dNetParams (if non-empty) holds only networkId's
    // paramsPerNetwork() gradients (ACCUMULATED, +=), so callers training one network of many
    // do not need a gradient buffer for all networks.
    void backwardNetwork(std::span<const float> inputs,
                         std::span<const float> allParams,
                         const MlpForwardCache& cache,
                         std::span<const float> dOutputs,
                         std::span<float> dNetParams,
                         std::span<float> dInputs,
                         uint32_t networkId = 0,
                         const QatConfig& qat = {}) const;

private:
    void quantizeNetworkSlice(const float* srcNet, QuantizedMlpWeights& dst, uint32_t net) const noexcept;

    uint32_t inputDim_ = 0;
    uint32_t networkCount_ = 1;
    MlpConfig cfg_{};
    std::vector<MlpLayerLayout> layers_;
    std::vector<uint8_t> weightMask_;
    uint32_t paramsPerNetwork_ = 0;
};

} // namespace cynnl
