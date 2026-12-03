# CyNNL 0.3.0

[Français](VERSION.fr.md) · [README](README.md) · [Migration guide](docs/migration-0.3.md)

This source snapshot uses **0.3.0**, as declared by CMake and exposed by the generated `<cynnl/version.hpp>` (`CYNNL_VERSION`, `cynnl::kVersionString`). No stable/alpha/beta designation or binary release is established by this snapshot. CyDoc **0.2.0** is a separate documentation dependency.

0.3.0 is a correctness and integration release driven by the reports of seven consuming libraries. Most changes are additive; the behaviour changes are listed under [Breaking changes](#breaking-changes) and explained per consumer in the [migration guide](docs/migration-0.3.md).

## Highlights in 0.3.0

### Safety, validation and persistence

- `validateNetworkConfig` enforces upper bounds on every dimension, level count, resolution, slice count and parameter count, rejects out-of-range enums and non-finite hyper-parameters, and caps `encodedDim` at 128. `checkCompatible(a, b)` compares two configurations before a weight transfer.
- The `.cynnl` reader checks every section size and offset before reading, and `save` writes to a temporary file and renames it (atomic replace). `serializeNetwork` / `deserializeNetwork` work on memory buffers.
- `Result` is `[[nodiscard]]`; `StatusCode::DeviceError` reports Vulkan failures.

### Vulkan correctness

- Every `record*` call returns `Status`, validates its arguments and starts with an entry barrier, so calls in the same command buffer need no extra host barrier. `setSyncScope` narrows the entry barrier's source scope and can add an exit barrier towards the next host pass.
- The optimizer step state lives on the GPU (64 words per network): a step with zero samples or non-finite gradients is skipped entirely (weights, moments and step counters untouched), the loss scale backs off, and `readTrainState` / `trainStateBuffer` / `readStepCount` expose it.
- Indirect counts may sit at any 4-byte offset; large dispatches are folded over the device's `maxComputeWorkGroupCount[0]`; unfused inference is chunked internally.
- `DescriptorArena` with explicit `beginFrame(slot)` replaces the implicit descriptor ring when `VK_KHR_push_descriptor` is not enabled (`VkNetworkCreateInfo::maxFramesInFlight`).
- Cooperative-matrix training supports `outputDim > hiddenWidth`; hidden widths are any multiple of 16 in [16, 128] on every backend.
- `VkContext` is a shared handle; buffer and profiler host access are checked. Failed Vulkan calls return `StatusCode::DeviceError` with the raw `VkResult` in `Status::vkResult`.
- Read-only network metadata prefers device-local host-visible memory when the device exposes it.

### Integration API

- Split training for host-computed losses: `recordTrainForward`, `trainOutputsBuffer`, `recordTrainBackward` (+ `Indirect` variants) with an explicit `gradScale`; CPU `trainStepFromOutputGrad` and `trainStepGather`.
- `queryRequirements` (device bytes, per-sample bytes, chunk limits, chosen backends) and `validateInfer` / `validateTrainStep` before recording.
- `recordWeightsReadback` / `applyWeightsReadback` (non-blocking, `WeightSet::Master|Ema|Both`), `recordLossReadback`, per-network `lossBuffer(id)`, `mlpFloatParamsSlice(id)`, `encodingParamsSlice(id)`, `uploadMlpLayer`, `reinitialize(seed)`.
- `queryDeviceRequirements` lists the extensions and feature chain to enable; `ExternalVkContext::enabledFeatureChain` / `enabledExtensionNames` intersect the detected capabilities with what the host actually enabled.
- `ComputeKernel` (pipeline + layout + push constants + push-descriptor or arena binding) is public for consumer kernels; `VkNetworkCreateInfo::pipelineCache` is honoured.
- `<cynnl/vk/shader_types.hpp>`: C++ mirrors of the public Slang buffer structs (`EncodingSliceDesc`, `GridLevelDesc`, `LayerDesc`, `CoopLayerMeta`) with size and offset checks; `VkNetwork` uses them itself.
- Submission and memory utilities ([guide](docs/vk-utilities.md)): `SubmitContext` (ticketed asynchronous submission over a host queue), `StagingRing` (persistently mapped upload/download ring reclaimed by tickets), `DeviceAllocator` + `GpuBuffer::createSuballocated` (block sub-allocator, no VMA) and `RetireQueue` (deferred destruction of resources still in flight).
- Inline inference contract ([guide](docs/inline-eval.md)): `InlineEvalDesc` / `InlineEvalDescBuffer`, `inlineInferBindings` and the Slang evaluators `cynnlEvalInlineFp16`, `cynnlEvalInlineDp4a` and `cynnlEvalInlineCoopVec` reproduce `recordInfer` inside your own shaders; `queryInlineCompatibility` / `supportsInlineBackend` say which path a configuration can use and why not.
- Public Slang optimizer module `cynnl_optim.slang` (Adam/SGD/EMA step per parameter, the arithmetic of the GPU optimizer) and `GatherKernel` (GPU reservoir sampling with the CPU `gatherIndex` rule) for `recordTrainStepIndirect`.
- `HeadlessHost` (opt-in helper library) creates an instance/device with validation layers for tests; CyNNL itself still never creates or destroys `VkInstance`, `VkDevice` or `VkQueue`.

### Training and inference kernels

- **GPU quantization-aware training:** `cfg.qat.enabled` now trains on the GPU with the reference scheme (per-row fake-quantized weights, optional per-sample fake-quantized layer inputs, straight-through estimator), on the FP16 training kernels; the Slang helpers `cynnlFakeQuant` & co. expose it.
- **`VkNetworkCreateInfo::deterministicReductions`:** the loss and MLP gradients are summed from per-workgroup / per-split partials in a fixed order, so identical inputs give bit-identical MLP updates.
- **Fixed hidden width MLP evaluators** (`cynnlMlpEvalFp16W<W>`, `cynnlMlpEvalDp4aW<W>` and their `Auto` dispatchers), used by the FP16/DP4a inference kernels and the inline evaluators, with the hidden width as a specialization constant of `VkNetwork`'s pipelines: bit-identical outputs, FP16 inference 1.2x to 7x faster and DP4a up to 2x on an RTX 3090 ([details](docs/inline-eval.md)). `ComputeKernelDesc::specializationConstants` exposes specialization to consumer kernels.
- **Cooperative vector inference up to 64 outputs** (`cynnlMlpEvalCoopVecOut<HidN, OutN>`, fused, unfused and inline).
- FP16 backward split into a per-sample pass and a split-K dW pass (about 1.6x faster training steps at 16K-32K samples on an RTX 3090), cooperative-matrix shared memory padded against bank conflicts (fused CoopMat inference up to 1.4x faster), and the fused CoopVec encoding buffer fits the 16 KB Vulkan minimum.

### CPU reference and numeric parity

- Persistent thread pool with deterministic static partitioning; multithreaded grid gradients are bit-reproducible.
- Reentrant, allocation-free inference with `CpuInferWorkspace`, chunked streaming inference (`inferChunked`), checked `tryInfer` / `tryTrainStep`.
- `trainStep` updates only the trained network and uses one loss scale shared by the MLP and the encoding: on overflow nothing changes.
- CPU and GPU share the same numeric rules: non-finite encoding inputs become 0, Frequency uses exact argument reduction, INT8 rounds half away from zero and maps NaN to 0. Per-backend parity tolerances are published in `<cynnl/core/parity.hpp>`; the reference QAT fake quantization is in `<cynnl/core/qat.hpp>`.

### Build and distribution

- `find_package(CyNNL)` with exported targets `cynnl::core`, `cynnl::vk` and `cynnl::volk`, plus `add_subdirectory` as before.
- `cynnl_add_slang_shader(... NAMESPACE OUTPUT_HEADER CAPABILITIES)` is usable from consumer projects; public Slang dependencies are exported.
- Pinned third-party dependencies and a hash-checked `slangc` download; Slang warnings are errors under `CYNNL_WARNINGS_AS_ERRORS`.
- `vk-debug`, `asan` and `tsan` presets; CI adds Debug, sanitizers, a Lavapipe job with validation layers and a package-consumer smoke test.

## Breaking changes

1. **Stricter validation.** Configurations that corrupted memory in 0.2 are refused (dimension and parameter caps, `encodedDim <= 128`, invalid enums, NaN hyper-parameters).
2. **GPU QAT is applied.** It was silently ignored in 0.2; a QAT network now trains with fake-quantized weights on the GPU, with the FP16 training kernels even when CoopMat is requested.
3. **`record*` return `Status`** instead of `void`, and refuse invalid arguments (including `sampleCount > maxTrainBatchSize`) without recording anything.
4. **Empty or non-finite steps are skipped:** the optimizer step counter no longer advances on an empty batch or on overflowing gradients.
5. **`lossBuffer(networkId)` is per network**, and `readLastLoss` returns the loss of the last trained network.
6. **Encoding numerics:** non-finite inputs become 0, and Frequency outputs change for large `|x|` (exact argument reduction). INT8 quantization rounds half away from zero.
7. **`save` refuses** `SaveFlags` without FP32 or FP16 MLP weights; **`load` refuses** a file without encoding parameters when the encoding has trainable parameters.
8. **`HardwareCapabilities`:** when the host passes `enabledFeatureChain`, backends whose features were not enabled are disabled. Without it, 0.2 behaviour is kept.
9. **CPU `trainStep`** updates only the trained network, and a gradient overflow skips the MLP and the encoding update together.
10. **CoopVec selection:** the cooperative vector backend is chosen only for hidden widths 16, 32, 64 and 128 (other widths were evaluated with the wrong instantiation) and now also for up to 64 outputs.

`.cynnl` files written by 0.2 remain readable.

## Included

- C++20 CPU reference with graphical encodings, tiny MLPs, training, EMA, QAT and `.cynnl` persistence.
- Optional Vulkan/Slang runtime with feature-dependent inference/training backends, direct/indirect recording, a split training API and inline shader modules.
- CMake presets and package, CPU/Vulkan tests, GPU benchmark and English/French documentation.

## Known limitations

- The host creates the Vulkan device, enables the required features (see `queryDeviceRequirements`), and manages submission, synchronization and device lifetime.
- GPU QAT uses the FP16 training kernels (no cooperative-matrix QAT).
- By default GPU gradient reductions use float atomics and are not bit-reproducible between runs. `deterministicReductions` makes the loss and the MLP gradients reproducible; gradients of trainable encodings (grids) still use atomics. The CPU reference is deterministic.
- Cooperative backends require compatible hardware and dimensions; requests can fall back. Cooperative vector inference supports hidden widths 16, 32, 64 and 128 and up to 64 outputs. Cooperative vector and INT8 are inference paths, not separate training engines.
- CPU FP16 and INT8 modes emulate inference precision without GPU hardware.
- CI targets Windows and Linux. Validate other platforms/devices directly. Benchmark values describe one configuration and do not predict performance elsewhere.

## Issues

This snapshot does not contain a maintained bug-by-bug list. Consult or report reproducible problems in the [issue tracker](https://github.com/MrMybal/CyNNL/issues), including your configuration and active backend.
