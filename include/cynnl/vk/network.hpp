// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Conventions of the GPU inputs and outputs (v0.4, handoff request 7). They are the same on the
// CPU path (cynnl/core/encoding.hpp) and in the inline Slang modules.
//
//   Space and units. CyNNL has no world, no camera and no unit: it maps numbers to numbers. The
//   host decides what each input dimension means and converts it before the call. Cyngine works in
//   centimetres with X forward, Y right, Z up; CyNNL neither reads nor assumes that frame. A
//   position given in centimetres is NOT normalised for you: scale and offset it into the domain of
//   its encoding below (for example (p - boxMin) / (boxMax - boxMin) for a grid encoding).
//
//   Domain of each encoding (per input dimension, after sanitizeInput: NaN / Inf become 0):
//     - Grid2D, HashGrid3D : [0, 1] per axis; values outside are clamped to [0, 1]. The finest level
//                            resolves 1 / finestResolution of the unit range on that axis.
//     - OneBlob            : [0, 1]; numBins bins of width 1 / numBins.
//     - Frequency          : any value; octave k = 0..numFreqs-1 is sin/cos(2 pi x 2^(k-1)), period
//                            2^(1-k) input units (2 for the first octave).
//     - TriangleWave       : any value; octave k = 0..numFreqs-1 has period 2^-k input units.
//     - SphericalHarmonics : a 3D direction (x, y, z) in the same frame as the host's data; any
//                            length when normalize is true (a zero vector gives band 0 only), unit
//                            length otherwise. No handedness or up-axis is assumed.
//     - Identity           : passed through unchanged (no unit).
//   Sign: no input is mirrored or negated by CyNNL.
//
//   Layout. Every input buffer is FP32, sample-major: sample s, dimension d at float index
//   s * inputDim() + d. Every output buffer is FP32, sample-major: s * outputDim() + o. Outputs are
//   in the unit of the training targets after the output activation (Sigmoid: [0, 1]; SafeExp:
//   (0, exp(safeExpMaxLog)]; None: unbounded). Sample counts are counts of samples, not of pixels:
//   an image of W x H pixels is W * H samples in row-major pixel order when the host fills it that way.
//
//   Range. GpuCoopMat and GpuCoopVec compute the last layer in half precision too: an output beyond
//   65 504, before or after its activation, comes out infinite there, while the other paths (CPU,
//   GpuFp16, GpuDp4a) return it. As the path depends on the device, scale the training targets
//   (exposure, logarithm) so that outputs stay below, or force the other paths
//   (ExternalVkContext::disableCooperativeVector / disableCooperativeMatrix, or inferBackend).
//   Weights are read in half precision on every GPU path but GpuDp4a: keep them below it as well.
//
//   Resolution. The network has no notion of image resolution: one sample per call slot. The
//   accuracy of the GPU paths against the CPU reference is parityTolerance(backend)
//   (cynnl/core/parity.hpp), the same for every path the device selects.

#pragma once

#include "cynnl/core/network.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <array>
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

// v0.4: a staging range the host owns, for the record* forms of the transfers. `buffer` is
// HOST_VISIBLE with TRANSFER_SRC (uploads) or TRANSFER_DST (downloads) usage; `mapped` is the host
// pointer of buffer.offset (uploads only). CyNNL writes `mapped` while recording: the range must not
// be in use by the GPU then, and stays untouched by the host until the work completes. On
// non-coherent memory the host flushes it before submitting (uploads) or invalidates it before reading
// (downloads).
struct StagingRange {
    BufferSlice buffer;
    void* mapped = nullptr;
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
    // v0.4.1: create() builds only the pipelines of the network's own path (inference backend,
    // fused or not, training when enabled); the others are built at their first use. Each one the
    // driver has to compile costs seconds (docs/vk-utilities.md, "Pipelines and their cost"): a host
    // gives a cache here or in ExternalVkContext and keeps it from one run to the next.
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    // v0.3: sum the training loss and the MLP gradients in a fixed order (per-workgroup / per-split
    // partials + an ordered reduction pass) instead of float atomics, so identical inputs give
    // bit-identical MLP updates on one device. Costs one extra buffer of about
    // 64 x mlp parameters x 4 bytes and two small dispatches per step. Gradients of trainable
    // encodings (grids) still use atomics: use encodings without parameters for full reproducibility.
    bool deterministicReductions = false;
    // v0.4: create every buffer an inline evaluator reads (inlineInferBindings) with
    // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, so that a host shader reaches the network through
    // device addresses (inlineInferAddresses, CynnlInlineAddresses), e.g. from Cyveyl's path hooks.
    // Needs bufferDeviceAddress (HardwareCapabilities::supportsBufferDeviceAddress).
    bool deviceAddressBuffers = false;
    // v0.4: recordInferImages (image inputs and an image output). Builds its two small conversion
    // kernels and two scratch buffers of maxInferBatchSize samples (inputDim + outputDim floats each).
    // The output image is written without a declared format: needs
    // HardwareCapabilities::supportsStorageImageWriteWithoutFormat.
    bool imageInference = false;
    // QAT (config.qat.enabled) is supported on the GPU since 0.3: training then uses the FP16 kernels
    // with per-row fake-quantized weights (and per-sample fake-quantized layer inputs when
    // qat.quantizeHiddenActivations), exactly the cynnl/core/qat.hpp scheme; CoopMat training falls back.
};

// v0.4 (handoff request 10): images instead of flat buffers, for VkNetwork::recordInferImages.
// Every image is a 2D view; the same pixel region (ImageInferInfo::origin / extent) is read from each
// input and written to the output. Pixel (x, y) of the region is sample y * extent.width + x.
inline constexpr uint32_t kMaxImageInputs = 4;

struct ImageInput {
    // Readable as float by a shader (RGBA16F, RG16F, R32F, RGBA8 UNORM...), created with
    // VK_IMAGE_USAGE_SAMPLED_BIT; read with texelFetch (no sampler, no filtering).
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; // layout when the work runs
    uint32_t firstInput = 0;   // network input dimension that channel R fills
    uint32_t channelCount = 1; // 1..4: R, G, B, A fill firstInput, firstInput + 1, ...
    // input = texel * scale + offset, per channel (FP32): e.g. a position in centimetres mapped into
    // [0, 1] for a grid encoding. scale 1 and offset 0 copy the texel exactly.
    std::array<float, 4> scale{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> offset{0.0f, 0.0f, 0.0f, 0.0f};
};

struct ImageOutput {
    // Created with VK_IMAGE_USAGE_STORAGE_BIT, in a format whose features include STORAGE_IMAGE and
    // STORAGE_WRITE_WITHOUT_FORMAT (RGBA16F, RG16F, R32F, RGBA32F... on desktop GPUs).
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
    uint32_t firstOutput = 0;  // network output written to channel R
    uint32_t channelCount = 1; // 1..4 outputs to R, G, B, A; channels past it get 0 (alpha 1)
    std::array<float, 4> scale{1.0f, 1.0f, 1.0f, 1.0f}; // texel = output * scale + offset
    std::array<float, 4> offset{0.0f, 0.0f, 0.0f, 0.0f};
};

struct ImageInferInfo {
    VkOffset2D origin{0, 0};   // first pixel of the region (>= 0), the same in every image
    VkExtent2D extent{0, 0};   // extent.width * extent.height <= maxInferBatchSize
    // 1..kMaxImageInputs images; their channels together cover every input dimension exactly once.
    std::span<const ImageInput> inputs;
    ImageOutput output;
    bool useEmaWeights = true;
    uint32_t networkId = 0;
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
        uint32_t skippedSteps = 0;    // steps skipped because of non-finite or huge gradients
        bool lastStepApplied = false; // false: no samples, non-finite or huge gradients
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

    // v0.4: recordInfer with image inputs and an image output (VkNetworkCreateInfo::imageInference).
    // Records three dispatches: the input images into an internal FP32 buffer, recordInfer, the
    // outputs into the output image. The results are bit-identical to recordInfer on the same values.
    // The images must be in their given layouts when the work runs (the host's barriers); CyNNL's
    // entry and exit barriers (SyncScope) cover image memory too.
    Status recordInferImages(VkCommandBuffer cmd, const ImageInferInfo& info);
    [[nodiscard]] bool imageInferenceEnabled() const noexcept;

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

    // v0.4 record* forms (handoff request 1): the same commands recorded into the host's command
    // buffer, nothing submitted or waited on, no Vulkan object created. Each starts with the entry
    // barrier of every record* call (setSyncScope) and ends, for downloads, with a barrier to the host.
    //   upload   : recordUploadFromCpu(cmd, cpuNet, staging), staging >= uploadStagingBytes()
    //   download : recordDownloadToCpu(cmd, staging), staging >= downloadStagingBytes(); after the
    //              submission completed, applyDownloadToCpu(the staging bytes, cpuNet)
    //   reset    : recordReinitialize(cmd, staging, seed), staging >= uploadStagingBytes(): the state of
    //              a fresh CpuNetwork created with `seed` (a known state for frame fingerprints)
    //   layer    : recordUploadMlpLayer(...), staging >= mlpLayerStagingBytes(layer, updateEma)
    //   state    : recordTrainStateReadback(cmd, dst, n) then decodeTrainState(bytes); loss and step
    //              count are fields of TrainState (recordLossReadback copies the loss alone)
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    Status recordUploadFromCpu(VkCommandBuffer cmd, const CpuNetwork& cpuNet, const StagingRange& staging);
    [[nodiscard]] uint64_t downloadStagingBytes() const noexcept;
    Status recordDownloadToCpu(VkCommandBuffer cmd, BufferSlice staging) const;
    Status applyDownloadToCpu(const void* stagingData, uint64_t bytes, CpuNetwork& cpuNet) const;
    Status recordReinitialize(VkCommandBuffer cmd, const StagingRange& staging, uint64_t seed);
    [[nodiscard]] uint64_t mlpLayerStagingBytes(uint32_t layer, bool updateEma = true) const noexcept;
    Status recordUploadMlpLayer(VkCommandBuffer cmd, const StagingRange& staging, uint32_t networkId, uint32_t layer,
                                std::span<const float> weights, std::span<const float> bias, bool updateEma = true);
    static constexpr uint64_t kTrainStateBytes = 256; // one network's GPU train state
    Status recordTrainStateReadback(VkCommandBuffer cmd, BufferSlice dst, uint32_t networkId = 0) const;
    [[nodiscard]] static Result<TrainState> decodeTrainState(const void* data, uint64_t bytes);
    // The network of the last recorded training call (readLastLoss reads its loss).
    [[nodiscard]] uint32_t lastTrainedNetwork() const noexcept;

    // v0.4 frozen weights (handoff request 12): while frozen, recordTrainStep*, recordTrainBackward*
    // record nothing and return success; recordTrainForward* still writes its outputs. Weights, EMA,
    // moments and the train state stay exactly as they are, so inference is reproducible frame after
    // frame. Uploads and recordReinitialize still apply. enableTraining = false at creation is the
    // permanent form (no optimizer memory).
    void setWeightsFrozen(bool frozen) noexcept;
    [[nodiscard]] bool weightsFrozen() const noexcept;
    [[nodiscard]] bool trainingEnabled() const noexcept;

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
    // v0.4.1: compute pipelines this network has built so far (create() builds those of its own
    // path; another call may build one at its first use, see VkNetworkCreateInfo::pipelineCache).
    [[nodiscard]] uint32_t builtPipelineCount() const noexcept;
    [[nodiscard]] BufferSlice lossBuffer(uint32_t networkId = 0) const noexcept;       // 4 bytes, float
    [[nodiscard]] BufferSlice trainStateBuffer(uint32_t networkId = 0) const noexcept; // 256 bytes, see TrainState

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynnl::vk
