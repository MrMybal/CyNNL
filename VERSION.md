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
- Submission and memory utilities ([guide](docs/vk-utilities.md)): `SubmitContext` (ticketed asynchronous submission over a host queue), `StagingRing` (persistently mapped upload/download ring reclaimed by tickets), `DeviceAllocator` + `GpuBuffer::createSuballocated` (block sub-allocator, no VMA) and `RetireQueue` (deferred destruction of resources still in flight).
- `HeadlessHost` (opt-in helper library) creates an instance/device with validation layers for tests; CyNNL itself still never creates or destroys `VkInstance`, `VkDevice` or `VkQueue`.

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
2. **`VkNetwork::create` refuses `qat.enabled`** with `Unsupported`. GPU QAT was silently ignored in 0.2; use the CPU reference for QAT.
3. **`record*` return `Status`** instead of `void`, and refuse invalid arguments (including `sampleCount > maxTrainBatchSize`) without recording anything.
4. **Empty or non-finite steps are skipped:** the optimizer step counter no longer advances on an empty batch or on overflowing gradients.
5. **`lossBuffer(networkId)` is per network**, and `readLastLoss` returns the loss of the last trained network.
6. **Encoding numerics:** non-finite inputs become 0, and Frequency outputs change for large `|x|` (exact argument reduction). INT8 quantization rounds half away from zero.
7. **`save` refuses** `SaveFlags` without FP32 or FP16 MLP weights; **`load` refuses** a file without encoding parameters when the encoding has trainable parameters.
8. **`HardwareCapabilities`:** when the host passes `enabledFeatureChain`, backends whose features were not enabled are disabled. Without it, 0.2 behaviour is kept.
9. **CPU `trainStep`** updates only the trained network, and a gradient overflow skips the MLP and the encoding update together.

`.cynnl` files written by 0.2 remain readable.

## Included

- C++20 CPU reference with graphical encodings, tiny MLPs, training, EMA, QAT and `.cynnl` persistence.
- Optional Vulkan/Slang runtime with feature-dependent inference/training backends, direct/indirect recording, a split training API and inline shader modules.
- CMake presets and package, CPU/Vulkan tests, GPU benchmark and English/French documentation.

## Known limitations

- The host creates the Vulkan device, enables the required features (see `queryDeviceRequirements`), and manages submission, synchronization and device lifetime.
- GPU quantization-aware training is not implemented; `VkNetwork::create` refuses it.
- GPU gradient reductions use hardware float atomics: results are not bit-reproducible between runs. The CPU reference is deterministic.
- Cooperative backends require compatible hardware and dimensions; requests can fall back. Cooperative vector inference supports up to 16 outputs. Cooperative vector and INT8 are inference paths, not separate training engines.
- CPU FP16 and INT8 modes emulate inference precision without GPU hardware.
- CI targets Windows and Linux. Validate other platforms/devices directly. Benchmark values describe one configuration and do not predict performance elsewhere.

## Issues

This snapshot does not contain a maintained bug-by-bug list. Consult or report reproducible problems in the [issue tracker](https://github.com/MrMybal/CyNNL/issues), including your configuration and active backend.
