// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/network.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace cynnl::vk {

// Weight sets for non-blocking readback (v0.3). Ema falls back to Master when EMA is disabled.
enum class WeightSet : uint32_t { Master = 1, Ema = 2, Both = 3 };

// v0.3: synchronisation scope of the record* calls (see VkNetwork::setSyncScope).
// Entry: every record* first waits for (entrySrcStage, entrySrcAccess) plus CyNNL's own prior
// compute/transfer work; the defaults (all commands, all writes) make any host write visible.
// Narrow them (e.g. COMPUTE_SHADER / SHADER_WRITE) when your inputs come from compute passes to
// avoid stalling graphics work. Exit: when emitExitBarrier is true, every record* that recorded
// work ends with a barrier from its compute/transfer writes to (exitDstStage, exitDstAccess), so
// the next host pass can read the outputs without its own barrier.
struct SyncScope {
    VkPipelineStageFlags2 entrySrcStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkAccessFlags2 entrySrcAccess = VK_ACCESS_2_MEMORY_WRITE_BIT;
    bool emitExitBarrier = false;
    VkPipelineStageFlags2 exitDstStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkAccessFlags2 exitDstAccess = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
};

struct VkNetworkCreateInfo {
    NetworkConfig config;
    uint32_t maxBatchSize = 65536;
    ExecutionBackend inferBackend = ExecutionBackend::Auto;
    ExecutionBackend trainBackend = ExecutionBackend::Auto;
    bool enableTraining = true;        // Set false for inference-only networks (saves VRAM)
    uint32_t maxInferBatchSize = 0;    // 0 => fallback to maxBatchSize (backward compatible)
    uint32_t maxTrainBatchSize = 0;    // 0 => fallback to maxBatchSize (backward compatible)
    bool enableFusedInference = true;  // Single-pass Encoding+MLP (zero encodedScratchBuf VRAM round-trip)

    // v0.3: frames the host keeps in flight. 0 = no explicit frames: descriptor sets are recycled
    // implicitly (0.2 behaviour). With N > 0 the host calls beginFrame(slot) once per frame after
    // waiting for the command buffers recorded N frames earlier (only needed without push descriptors).
    uint32_t maxFramesInFlight = 0;
    // v0.3: pipeline cache for this network's kernels (VK_NULL_HANDLE = ExternalVkContext::pipelineCache).
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    // v0.3: sum the training loss and the MLP gradients in a fixed order (per-workgroup / per-split
    // partials + an ordered reduction pass) instead of float atomics, so identical inputs give
    // bit-identical MLP updates on one device. Costs one extra buffer of about
    // 64 x mlp parameters x 4 bytes and two small dispatches per step. Gradients of trainable
    // encodings (grids) still use atomics: use encodings without parameters for full reproducibility.
    bool deterministicReductions = false;
    // QAT (config.qat.enabled) is supported on the GPU since 0.3: training then uses the FP16 kernels
    // with per-row fake-quantized weights (and per-sample fake-quantized layer inputs when
    // qat.quantizeHiddenActivations), exactly the cynnl/core/qat.hpp scheme; CoopMat training falls back.
};

// What VkNetwork::create would select and allocate for a create info on a given device (v0.3).
struct VkNetworkRequirements {
    ExecutionBackend inferBackend = ExecutionBackend::GpuFp16;
    ExecutionBackend trainBackend = ExecutionBackend::GpuFp16;
    bool coopVecOptimalLayout = false;
    bool usesPushDescriptors = false;
    uint64_t deviceBytes = 0;           // DEVICE_LOCAL bytes allocated by the network
    uint32_t inputBytesPerSample = 0;
    uint32_t outputBytesPerSample = 0;
    uint32_t encodedBytesPerSample = 0;
    uint32_t maxInferChunkSamples = 0;  // recordInfer splits larger batches (UINT32_MAX when fused)
    uint32_t maxTrainBatchSize = 0;     // recordTrainStep refuses larger sample counts
    uint32_t maxSamplesPerRange = 0;    // largest batch whose in/out slice fits maxStorageBufferRange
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
    // Creates and releases a temporary network to report the backends and sizes create() would use.
    static Result<VkNetworkRequirements> queryRequirements(const VkContext& ctx, const VkNetworkCreateInfo& info);

    // Checks a call without recording anything (v0.3): networkId, non-empty slices large enough for
    // sampleCount, offsets aligned to minStorageBufferOffsetAlignment, ranges <= maxStorageBufferRange,
    // no input/output overlap and, for training, sampleCount <= maxTrainBatchSize. recordInfer and
    // recordTrainStep run the same checks and record nothing when they fail.
    [[nodiscard]] Status validateInfer(BufferSlice inBuf, BufferSlice outBuf, uint32_t sampleCount,
                                       uint32_t networkId = 0) const;
    [[nodiscard]] Status validateTrainStep(BufferSlice trainInBuf, BufferSlice trainTargetBuf, uint32_t sampleCount,
                                           uint32_t networkId = 0) const;

    // Train state of one network, kept on the GPU (v0.3). Step counters and the dynamic loss scale
    // advance on the GPU, so command buffers can be re-submitted and indirect counts of 0 are no-ops.
    struct TrainState {
        float loss = 0.0f;            // loss of the last recorded step
        float lossScale = 1.0f;       // current (dynamic) loss scale
        uint32_t goodSteps = 0;       // finite steps since the last scale change
        uint64_t mlpStep = 0;         // optimizer steps applied (MLP)
        uint64_t encodingStep = 0;    // optimizer steps applied (encoding)
        uint32_t lastSampleCount = 0; // samples of the last step (after clamping)
        uint32_t skippedSteps = 0;    // steps skipped because of non-finite gradients
        bool lastStepApplied = false; // false: no samples or non-finite gradients
    };

    // Synchronisation contract (v0.3): every record* call starts with an execution + memory barrier
    // from all prior compute/transfer work, so consecutive calls on one queue need no host barrier.
    // Outputs read by later host passes still need the host's own barrier, unless setSyncScope()
    // enables the exit barrier (the entry barrier's source scope is also configurable there). All record* calls return
    // a Status: an invalid networkId, count slice or training on an inference-only network is refused
    // without recording anything.
    // When maxFramesInFlight > 0: call once per frame, after the frame that last used `frameSlot`
    // has completed (frameSlot is taken modulo maxFramesInFlight).
    void beginFrame(uint32_t frameSlot) noexcept;
    [[nodiscard]] uint32_t maxFramesInFlight() const noexcept;
    // Applies to every later record* call on this network (not thread-safe with concurrent recording).
    void setSyncScope(const SyncScope& scope) noexcept;
    [[nodiscard]] SyncScope syncScope() const noexcept;

    // -----------------------------------------------------------------------
    // Command-buffer recording API (zero ownership of VkDevice / VkQueue)
    // -----------------------------------------------------------------------
    Status recordEncode(VkCommandBuffer cmd,
                      BufferSlice inBuf,
                      BufferSlice encodedOutBuf,
                      uint32_t sampleCount,
                      bool useEmaWeights = true,
                      uint32_t networkId = 0);

    // Pure MLP inference (takes pre-encoded input buffer; ideal for isolated MLP benchmarks)
    Status recordInferMlpOnly(VkCommandBuffer cmd,
                            BufferSlice encodedInBuf,
                            BufferSlice outBuf,
                            uint32_t sampleCount,
                            bool useEmaWeights = true,
                            uint32_t networkId = 0);

    Status recordInfer(VkCommandBuffer cmd,
                     BufferSlice inBuf,
                     BufferSlice outBuf,
                     uint32_t sampleCount,
                     bool useEmaWeights = true,
                     uint32_t networkId = 0);

    Status recordInferIndirect(VkCommandBuffer cmd,
                             BufferSlice inBuf,
                             BufferSlice outBuf,
                             BufferSlice indirectCountBuf,
                             uint32_t maxSamples,
                             bool useEmaWeights = true,
                             uint32_t networkId = 0);

    Status recordTrainStep(VkCommandBuffer cmd,
                         BufferSlice trainInBuf,
                         BufferSlice trainTargetBuf,
                         uint32_t sampleCount,
                         uint32_t networkId = 0);

    Status recordTrainStepIndirect(VkCommandBuffer cmd,
                                 BufferSlice trainInBuf,
                                 BufferSlice trainTargetBuf,
                                 BufferSlice indirectCountBuf,
                                 uint32_t maxSamples,
                                 uint32_t networkId = 0);

    // Split train API (v0.3) for losses computed by the host (image-space, perceptual, adversarial...):
    //   1. recordTrainForward  : writes the network outputs, compact FP32 [sampleCount][outputDim], to
    //                            `outputsBuf` (empty slice = trainOutputsBuffer()).
    //   2. host pass           : writes dL/dOutput, compact FP32 [sampleCount][outputDim], already
    //                            normalised by the host loss (no 1/N is applied by CyNNL).
    //   3. recordTrainBackward : backward + optimizer step with dL/dOutput * gradScale (the dynamic loss
    //                            scale is applied on top and removed again by the optimizer).
    // Same inputs, sample count and networkId in 1 and 3; no other training call in between.
    Status recordTrainForward(VkCommandBuffer cmd,
                              BufferSlice trainInBuf,
                              BufferSlice outputsBuf,
                              uint32_t sampleCount,
                              uint32_t networkId = 0);
    Status recordTrainBackward(VkCommandBuffer cmd,
                               BufferSlice trainInBuf,
                               BufferSlice dLdOutputBuf,
                               uint32_t sampleCount,
                               uint32_t networkId = 0,
                               float gradScale = 1.0f);
    Status recordTrainForwardIndirect(VkCommandBuffer cmd,
                                      BufferSlice trainInBuf,
                                      BufferSlice outputsBuf,
                                      BufferSlice indirectCountBuf,
                                      uint32_t maxSamples,
                                      uint32_t networkId = 0);
    Status recordTrainBackwardIndirect(VkCommandBuffer cmd,
                                       BufferSlice trainInBuf,
                                       BufferSlice dLdOutputBuf,
                                       BufferSlice indirectCountBuf,
                                       uint32_t maxSamples,
                                       uint32_t networkId = 0,
                                       float gradScale = 1.0f);
    [[nodiscard]] BufferSlice trainOutputsBuffer() const noexcept; // [maxTrainBatchSize][outputDim] FP32

    // -----------------------------------------------------------------------
    // Synchronous weight transfer helpers (CPU <-> GPU)
    // -----------------------------------------------------------------------
    Status uploadFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuNetwork& cpuNet);
    Status downloadToCpu(VkQueue queue, VkCommandPool cmdPool, CpuNetwork& cpuNet) const;
    Result<float> readLastLoss(VkQueue queue, VkCommandPool cmdPool) const; // last trained network

    // Non-blocking weight readback (v0.3): record the copy into a host-visible buffer of at least
    // weightsReadbackBytes(set) bytes, wait for the submission yourself, then apply it to a compatible
    // CpuNetwork (checkCompatible + syncDerivedWeights). Layout: per set (Master, then Ema), the MLP
    // parameters of every network (padded to 16 floats each), then the encoding parameters.
    [[nodiscard]] uint64_t weightsReadbackBytes(WeightSet set = WeightSet::Master) const noexcept;
    Status recordWeightsReadback(VkCommandBuffer cmd, BufferSlice dst, WeightSet set = WeightSet::Master) const;
    Status applyWeightsReadback(const void* data, uint64_t bytes, CpuNetwork& cpuNet,
                                WeightSet set = WeightSet::Master) const;

    // Replaces one MLP layer of one network (row-major [outDim][inDim] weights, outDim biases) and
    // re-derives its FP16 / INT8 / CoopMat / CoopVec copies. Synchronous. Moments are left unchanged.
    Status uploadMlpLayer(VkQueue queue, VkCommandPool cmdPool, uint32_t networkId, uint32_t layer,
                          std::span<const float> weights, std::span<const float> bias, bool updateEma = true);
    // Re-initialises every network exactly like CpuNetwork::create with `seed` (weights, EMA, Adam
    // moments, step counters, loss scale). Synchronous.
    Status reinitialize(VkQueue queue, VkCommandPool cmdPool, uint64_t seed);

    // Synchronous state readback (submits a host barrier and waits).
    Result<TrainState> readTrainState(VkQueue queue, VkCommandPool cmdPool, uint32_t networkId = 0) const;
    Result<uint64_t> readStepCount(VkQueue queue, VkCommandPool cmdPool, uint32_t networkId = 0) const;
    // Asynchronous: copies the 4-byte loss of `networkId` into `dst` (barriers included).
    Status recordLossReadback(VkCommandBuffer cmd, BufferSlice dst, uint32_t networkId = 0) const;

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
    // Exact per-network slices of the FP32 parameters (v0.3).
    [[nodiscard]] BufferSlice mlpFloatParamsSlice(uint32_t networkId, bool useEma = true) const noexcept;
    [[nodiscard]] BufferSlice encodingParamsSlice(uint32_t networkId, bool useEma = true) const noexcept;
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
    [[nodiscard]] BufferSlice lossBuffer(uint32_t networkId = 0) const noexcept;       // 4 bytes, float
    [[nodiscard]] BufferSlice trainStateBuffer(uint32_t networkId = 0) const noexcept; // 256 bytes, see TrainState

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynnl::vk
