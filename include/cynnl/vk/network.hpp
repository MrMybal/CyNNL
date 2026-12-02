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
    bool enableTraining = true; // Set false for inference-only networks (saves VRAM on 4K batches)
};

class VkNetwork {
public:
    VkNetwork() = default;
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

    // Pure MLP inference (takes pre-encoded input buffer; ideal for pure MLP benchmarks)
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

    // Inspection
    [[nodiscard]] const NetworkConfig& config() const noexcept;
    [[nodiscard]] ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] ExecutionBackend activeTrainBackend() const noexcept;
    [[nodiscard]] bool isCoopVecOptimalLayoutActive() const noexcept;
    [[nodiscard]] uint32_t inputDim() const noexcept;
    [[nodiscard]] uint32_t encodedDim() const noexcept;
    [[nodiscard]] uint32_t outputDim() const noexcept;
    [[nodiscard]] uint32_t maxBatchSize() const noexcept;
    [[nodiscard]] BufferSlice lossBuffer() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynnl::vk
