# Migrating from CyNNL 0.2 to 0.3

[Français](migration-0.3.fr.md) · [Version notes](../VERSION.md)

Most of 0.3 is additive: 0.2 code keeps compiling. This guide lists the changes every consumer must check, then what each known consumer can adopt or delete.

## 1. Changes every consumer must check

### `record*` return `Status`

`recordEncode`, `recordInfer*`, `recordTrainStep*` and the new split-training calls return `Status` (a `[[nodiscard]]` type). Ignoring it produces a warning, which is an error under warnings-as-errors. An invalid call records **nothing**:

```cpp
if (auto st = net.recordInfer(cmd, in, out, n); !st.ok()) {
    log(st.message); // nothing was recorded
}
```

Use `validateInfer` / `validateTrainStep` to check arguments once, outside the frame loop.

### Configurations refused at creation

`validateNetworkConfig` (called by `CpuNetwork::create` and `VkNetwork::create`) now rejects configurations that overflowed buffers in 0.2: oversized dimensions, levels or resolutions, more parameters than the per-network cap, `encodedDim > 128`, invalid enum values and non-finite hyper-parameters. Hidden widths must be a multiple of 16 in [16, 128] (48, 80, 96 and 112 are new). If creation fails, read `Status::message`: it names the first offending field.

### GPU QAT and backend selection

`qat.enabled = true` was silently ignored by `VkNetwork` in 0.2. It now applies on the GPU: weights are fake-quantized per row (and layer inputs per sample when `qat.quantizeHiddenActivations` is set) with the scheme of `<cynnl/core/qat.hpp>`, and training uses the FP16 kernels even when CoopMat is requested (`activeTrainBackend()` reports it). A network that trained without QAT in 0.2 trains differently with it in 0.3; disable QAT if you relied on the old behaviour.

The cooperative vector inference backend is chosen only for hidden widths 16, 32, 64 and 128, and now for up to 64 outputs (16 in 0.2). Other widths fall back to CoopMat or FP16.

Set `VkNetworkCreateInfo::deterministicReductions = true` when you need bit-reproducible GPU training (the loss and MLP gradients are reduced in a fixed order; gradients of trainable grid encodings remain atomic). It costs an extra buffer and two small passes per step.

### Training step semantics

- A step with zero samples or non-finite gradients is **skipped** on the GPU and on the CPU: weights, Adam moments and step counters do not change, and the loss scale backs off. Code that counted steps on the host should read `readStepCount` or `readTrainState` instead.
- `recordTrainStep*` refuses `sampleCount > maxTrainBatchSize`; indirect counts are clamped to it.
- `lossBuffer(networkId)` is one 4-byte float per network; `readLastLoss` returns the loss of the last trained network.
- On the CPU, `trainStep(networkId)` updates only that network; MLP and encoding share one loss scale and are skipped together on overflow.

### Synchronization

Each `record*` starts with a compute/transfer entry barrier, so successive CyNNL calls in one command buffer need no host barrier between them. You still own the barrier between **your** writes and the CyNNL call that reads them (and vice versa) when they use other stages; see the comments in `<cynnl/vk/network.hpp>`. `net.setSyncScope(scope)` lets you narrow the entry barrier (for example to `COMPUTE_SHADER` / `SHADER_WRITE` when your inputs come from compute passes, so graphics work is not stalled) and add an exit barrier towards your next pass.

Without `VK_KHR_push_descriptor`, set `VkNetworkCreateInfo::maxFramesInFlight` and call `net.beginFrame(frameIndex)` once per frame, after the frame that last used that slot has completed. Without it, the 0.2 behaviour (a bounded implicit ring) is kept.

### Numerics

- Non-finite encoding inputs become 0 on every backend instead of propagating NaN.
- Frequency encoding uses exact argument reduction: results change slightly at high octaves, and an octave whose argument `|x|·2^(k-1)` reaches 2^24 now gives phase 0. Retrain or re-validate networks trained on large unnormalized inputs.
- INT8 quantization rounds half away from zero and maps NaN to 0.
- Compare CPU and GPU results with the tolerances in `<cynnl/core/parity.hpp>`.

### Persistence

- `save` refuses `SaveFlags` that contain neither FP32 nor FP16 MLP weights.
- `load` refuses a file without encoding parameters when the encoding has trainable parameters.
- `save` writes atomically. 0.2 files remain readable.

### Device setup

Call `queryDeviceRequirements` to get the extensions and feature chain to enable, and pass the chain you actually used to `ExternalVkContext::enabledFeatureChain` (and `enabledExtensionNames`). CyNNL then disables backends whose features you did not enable instead of failing at pipeline creation. Without the chain, 0.2 detection is kept.

### Build

CMake 3.23 or later is required. Prefer `find_package(CyNNL 0.3 CONFIG REQUIRED)` with `cynnl::core` / `cynnl::vk`; `add_subdirectory` keeps working. `#include <cynnl/version.hpp>` for `CYNNL_VERSION`.

## 2. Per consumer

### Cy3DGNE

- Pass `enabledFeatureChain` in `ExternalVkContext` so capabilities match the device you created.
- Use `cynnlLinearGroupIndex` / `cynnlLinearThreadIndex` from `import cynnl;` for folded dispatches.
- Use `queryRequirements` to size buffers before creation.
- Use `RetireQueue` for hot-swapping networks: retire the old `VkNetwork` with the frame index and call `collectGarbage(completedFrame)`.
- Evaluate networks inside your own shaders with the inline contract ([inline-eval](inline-eval.md)): `makeInlineEvalDesc`, `inlineInferBindings` and `cynnlEvalInlineFp16` / `cynnlEvalInlineCoopVec`.

### CyNAC

- Remove the custom descriptor pool: enable `VK_KHR_push_descriptor`, or set `maxFramesInFlight` and call `beginFrame`.
- Replace the EMA staging code with `recordWeightsReadback(cmd, dst, WeightSet::Ema)` + `applyWeightsReadback`.
- Replace the witness network with `checkCompatible(a, b)`.
- Replace temporary files with `serializeNetwork` / `deserializeNetwork`.

### CyNKP

- Replace pseudo-targets and the ±10 clip with the split API: `recordTrainForward` → read `trainOutputsBuffer()` → write dL/dOut → `recordTrainBackward(..., gradScale)`. On the CPU, `trainStepFromOutputGrad`. `gradScaleMeanPerOutput(N, D)` reproduces the L2 mean convention.
- Replace the 1.46 GB range with `queryRequirements` (`maxSamplesPerRange`, `maxInferChunkSamples`); unfused inference is chunked internally.
- Delete the custom SlangCompile step: use `cynnl_add_slang_shader`.
- Use the public `ComputeKernel` for its own kernels.
- Replace the submission and staging code with `SubmitContext` / `StagingRing`, and per-buffer allocations with `DeviceAllocator` + `GpuBuffer::createSuballocated` (see [vk-utilities](vk-utilities.md)).

### CyNM

- Use `queryDeviceRequirements` instead of enabling every feature.
- Use `cynnl_add_slang_shader(... NAMESPACE ...)` and `find_package(CyNNL)`.
- Record K train steps per command buffer and read the losses with `recordLossReadback` (one float per step and network).
- Pass a count slice at any 4-byte offset to the indirect calls.
- Handle `StatusCode::DeviceError`.
- Set `deterministicReductions` for reproducible training runs.

### CyNPG

- Delete the copied kernels and internal push-constant structs: use `recordTrainForward` / `trainOutputsBuffer` / `recordTrainBackward`.
- Remove the host-side empty-batch guard: empty steps are skipped on the GPU.
- Use `uploadMlpLayer` to update one layer and `VkNetworkCreateInfo::pipelineCache` for pipeline caching.
- `#include <cynnl/version.hpp>` for version checks.
- Cooperative vector inference now covers up to 64 outputs: networks with 17 to 64 outputs no longer fall back to CoopMat or FP16.
- Evaluate the network inside your own shaders with the inline contract ([inline-eval](inline-eval.md)) instead of a separate `recordInfer` pass.

### CyNRC

- Replace `ImportCyNNL.cmake` with `find_package(CyNNL)` or `add_subdirectory`.
- Replace the host step counter with `readStepCount` or `readTrainState`.
- Use `MlpConfig::outputLayerInitScale` and `reinitialize(seed)` to reset networks.
- Pass large indirect counts directly: dispatches are folded automatically.
- Use `trainStepGather` (CPU) and `<cynnl/core/gather.hpp>` instead of `prepare_train_batch`; on the GPU, `GatherKernel` (`<cynnl/vk/gather_kernel.hpp>`) fills the training batch and its indirect count with the same selection rule.
- Evaluate the radiance cache in the shading pass with the inline contract ([inline-eval](inline-eval.md)).

### CyNTC

- Use the persistent thread pool (`<cynnl/core/thread_pool.hpp>`) and chunked inference (`inferChunked`).
- Use `find_package(CyNNL)` instead of the `execute_process` build.
- Use the reference QAT fake quantization in `<cynnl/core/qat.hpp>` (CPU/DP4a scheme). GPU networks now train with QAT too (FP16 kernels); the Slang helpers `cynnlFakeQuant` / `cynnlInt8SymmetricScale` are public.
- Replace `cyntc_adam.slang` with `import cynnl_optim;` (`cynnlAdamStep`, the same arithmetic as the GPU optimizer).
- Decode textures with `cynnlEvalInlineDp4a` / `cynnlEvalInlineFp16` in your own shaders ([inline-eval](inline-eval.md)).
- Hidden width 48 is now valid.
- Use `DeviceAllocator` and `SubmitContext` instead of one allocation and one blocking submit per buffer.
