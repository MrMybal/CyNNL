// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/network.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <memory>

namespace cynnl::vk {

struct VkNetworkCreateInfo {
    NetworkConfig config;
    uint32_t maxBatchSize = 65536;
    ExecutionBackend inferBackend = ExecutionBackend::Auto;
    ExecutionBackend trainBackend = ExecutionBackend::Auto;
    bool enableTraining = true;        // Set false for inference-only networks (saves VRAM)
    uint32_t maxInferBatchSize = 0;    // 0 => fallback to maxBatchSize (backward compatible)
    uint32_t maxTrainBatchSize = 0;    // 0 => fallback to maxBatchSize (backward compatible)
    bool enableFusedInference = true;  // Single-pass Encoding+MLP (zero encodedScratchBuf VRAM round-trip)
};

class VkNetwork {
public:
    VkNetwork(); // Out-of-line default ctor (avoids MSVC C2027/C2338 on incomplete Impl in client structs)
    ~VkNetwork();

    VkNetwork(const VkNetwork&) = delete;
    VkNetwork& operator=(const VkNetwork&) = delete;
    VkNetwork(VkNetwork&&) noexcept;
    VkNetwork& operator=(VkNetwork&&) noexcept;

    static Result<VkNetwork> create(const VkContext& ctx, const VkNetworkCreateInfo& info);

    // -----------------------------------------------------------------------
    // Command-buffer recording API (zero ownership of VkDevice / VkQueue)
    // -----------------------------------------------------------------------
    void recordEncode(VkCommandBuffer cmd,
                      BufferSlice inBuf,
                      BufferSlice encodedOutBuf,
                      uint32_t sampleCount,
                      bool useEmaWeights = true,
                      uint32_t networkId = 0);

    // Pure MLP inference (takes pre-encoded input buffer; ideal for isolated MLP benchmarks)
    void recordInferMlpOnly(VkCommandBuffer cmd,
                            BufferSlice encodedInBuf,
                            BufferSlice outBuf,
                            uint32_t sampleCount,
                            bool useEmaWeights = true,
                            uint32_t networkId = 0);

    void recordInfer(VkCommandBuffer cmd,
                     BufferSlice inBuf,
                     BufferSlice outBuf,
                     uint32_t sampleCount,
                     bool useEmaWeights = true,
                     uint32_t networkId = 0);

    void recordInferIndirect(VkCommandBuffer cmd,
                             BufferSlice inBuf,
                             BufferSlice outBuf,
                             BufferSlice indirectCountBuf,
                             uint32_t maxSamples,
                             bool useEmaWeights = true,
                             uint32_t networkId = 0);

    void recordTrainStep(VkCommandBuffer cmd,
                         BufferSlice trainInBuf,
                         BufferSlice trainTargetBuf,
                         uint32_t sampleCount,
                         uint32_t networkId = 0);

    void recordTrainStepIndirect(VkCommandBuffer cmd,
                                 BufferSlice trainInBuf,
                                 BufferSlice trainTargetBuf,
                                 BufferSlice indirectCountBuf,
                                 uint32_t maxSamples,
                                 uint32_t networkId = 0);

    // -----------------------------------------------------------------------
    // Synchronous weight transfer helpers (CPU <-> GPU)
    // -----------------------------------------------------------------------
    Status uploadFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuNetwork& cpuNet);
    Status downloadToCpu(VkQueue queue, VkCommandPool cmdPool, CpuNetwork& cpuNet) const;
    Result<float> readLastLoss(VkQueue queue, VkCommandPool cmdPool) const;

    // -----------------------------------------------------------------------
    // Read-only BufferSlice accessors for zero-copy inline Slang shaders
    // (`import cynnl;` / `import cynnl_coopvec;`)
    // -----------------------------------------------------------------------
    [[nodiscard]] BufferSlice encodingSlicesBuffer() const noexcept;
    [[nodiscard]] BufferSlice gridLevelsBuffer() const noexcept;
    [[nodiscard]] BufferSlice encodingParamsBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice encodingParamsHalfBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice mlpLayerDescsBuffer() const noexcept;
    [[nodiscard]] BufferSlice mlpFp16WeightsBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice mlpInt8WeightsBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice mlpInt8ScalesBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice mlpFloatParamsBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice mlpCoopVecLayerDescsBuffer() const noexcept;
    [[nodiscard]] BufferSlice mlpCoopVecWeightsBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice mlpCoopVecBiasesBuffer(bool useEma = true) const noexcept;

    // -----------------------------------------------------------------------
    // Inspection
    // -----------------------------------------------------------------------
    [[nodiscard]] const NetworkConfig& config() const noexcept;
    [[nodiscard]] ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] ExecutionBackend activeTrainBackend() const noexcept;
    [[nodiscard]] bool isCoopVecOptimalLayoutActive() const noexcept;
    [[nodiscard]] bool isFusedInferenceActive() const noexcept;
    [[nodiscard]] uint32_t inputDim() const noexcept;
    [[nodiscard]] uint32_t encodedDim() const noexcept;
    [[nodiscard]] uint32_t outputDim() const noexcept;
    [[nodiscard]] uint32_t maxBatchSize() const noexcept;
    [[nodiscard]] uint32_t maxInferBatchSize() const noexcept;
    [[nodiscard]] uint32_t maxTrainBatchSize() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;
    [[nodiscard]] BufferSlice lossBuffer() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynnl::vk
