# CyNNL 0.4.2

[Français](VERSION.fr.md) · [README](README.md) · [Migration guide](docs/migration-0.4.md) · [Build manifest](docs/BuildManifest.md)

This source snapshot uses **0.4.2**, as declared by CMake and exposed by the generated `<cynnl/version.hpp>` (`CYNNL_VERSION`, `cynnl::kVersionString`). No stable/alpha/beta designation or binary release is established by this snapshot. CyDoc **0.2.0** is a separate documentation dependency.

0.4.0 prepares CyNNL for an engine that compiles its sources and owns the GPU: Cyngine and its renderer Cyveyl 2.3.0 (handoff sheet "Neural libraries"). Most changes are additive; what can break a 0.3 build is listed under [Breaking changes](#breaking-changes) and in the [migration guide](docs/migration-0.4.md). Notes of earlier versions are in the git history.

## Unreleased

- `HeadlessHost` left its debug messenger alive when another host had been created without validation
  after it: the global function pointer was null by then. The function now comes from the instance.
- `HeadlessHostOptions::scalarBlockLayout` (new, off by default) enables that device feature for the
  programs of a library built on CyNNL. CyNDL and CyNDO use it.

## Changes in 0.4.2

Corrections of the audit of 2026-12-22. The API only grows and valid `.cynnl` files load as before.

- **B1, a failed save no longer deletes the previous file**: `saveNetworkToFile` / `CpuNetwork::save`
  deleted the target when the rename failed, then tried again; when that failed too, the previous
  model was lost. The target is now only ever replaced in one step. The temporary file has a name of
  its own for every save (`<path>.<unique>.tmp`, it was `<path>.tmp`), so concurrent saves to one
  path no longer disturb each other. On Windows a file held by another program is tried again for
  about half a second before `IoError` is returned. A read-only target on Windows is now left alone
  (`IoError`); it used to be deleted and written again.
- **B2, CPU training of large grids is reproducible** (also closes A1): beyond 32 MiB of per-thread
  gradient buffers (524 288 grid parameters with 16 threads), the remaining levels of a grid were
  summed with atomic adds, in an order that changed with every run. They are now summed in sample
  order, with the bits of a single thread, at about the same speed. Results change only for those
  grids, which never gave the same result twice; everything else keeps its bits.
- **O1, CPU inference 2 to 8 times faster, new reference bits**: the matrix-vector sums run over 8
  fixed lanes (SSE2 on x64, NEON on ARM64: no option, no detection) always reduced in the same order.
  One thread, 4 hidden ReLU layers (MSVC, Ryzen 9 7900X): 2.3 times faster with 32 neurons, 3.7 with
  64, 7.8 with 128. **The last bits of CPU inference and training results change once**: on the recorded reference (48 values), 9 values
  move by 1 ulp (relative 1.1e-7). GPU results do not change.
- **CPU results are the same on Windows and Linux**: `exp`, `sin`, `cos` and `pow` no longer come
  from the C runtime, whose last bits differ, and CyNNL is compiled with `-ffp-contract=off`. Checksums
  of activations, encodings, training and inference are now tested. Grid resolutions do not change.
- **O2, CPU training no longer slows down with the size of the grid as much**: the optimizer, the EMA,
  the check for finite gradients and the zero fills run on every thread, and Adam over 4 lanes. A
  parameter is updated on its own: same bits, whatever the thread count. Adam on 4 million parameters:
  10.8 → 1.7 ms (1 thread: 4.8 ms); a step of 4 096 samples on a grid of 12.3 million parameters:
  83 → 34 ms (24 threads, B2 and O1 included).
- **Moments too small for a normal float are set to zero** (Adam and SGD, CPU): the moments of grid
  cells no sample touches any more used to stay on such a number for good, which made the step up to
  2.6 times slower. The parameters do not move; only the saved moments can differ, by less than 1.2e-38.
- **B3, weight decay no longer touches the grids on the CPU**: `OptimizerConfig::weightDecay` applies to
  the MLP weights only, as it always did on the GPU. With Adam and the default values (1e-6 × 1e-2) it had
  no effect; with 1e-2, a grid value no sample touches lost 10 % in 1 000 steps.
- **B4, networks created together start from grids of their own**: the initial grid of network n was the
  one of network 0 shifted by n values. **The initial grids of networks 1, 2... change** (CPU and GPU);
  network 0, so every configuration with one network, keeps its bits, and so do the MLP weights.
- **B5, a huge gradient no longer freezes weights**: a finite gradient beyond 1.8e19 made Adam's second
  moment infinite, and the weight never moved again. A step with a gradient beyond `kMaxGradient` (1e18
  once divided by the loss scale) is now refused as a whole, exactly like one with a NaN or an infinity:
  `false` / `StatusCode::OutOfRange`, loss scale reduced when it is dynamic, `skippedSteps` on the GPU.
  Same rule on the CPU and the GPU. `applyOptimizerStep` and the Slang functions `cynnlAdamStep` /
  `cynnlSgdStep`, which check nothing, clamp the gradient to that limit. Added: `kMaxGradient`,
  `gradientsUsable()`; in Slang, `CYNNL_OPTIM_MAX_GRADIENT`, `cynnlOptimGradientUsable()`.
- **B6, weights that are not finite are refused**: a `.cynnl` file with a NaN or an infinity in its
  weights, its encoding parameters or its optimizer state loaded without an error. It is now refused
  (`InvalidFormat`, with the name of the section). Saving such a network is refused as well
  (`InvalidArgument`), so a training that diverged no longer replaces the last good file. The format does
  not change; a valid file loads as before. Without FP32 weights, FP16 weights beyond 65 504 are refused.
- **B7, huge inputs no longer give NaN**: the triangle wave multiplies its input by 2^k, which overflowed
  (3e38: 7 outputs of 8 were NaN); its input is now bounded to ±2^24, from which every float is an integer
  whose phase is 0, so no finite result changes. Spherical harmonics without normalization had the same
  defect from about 3e13; their input, meant to be a unit vector, is bounded to ±2^40. CPU and shaders.
- **B8, documented**: the cooperative paths (`GpuCoopMat`, `GpuCoopVec`, the CoopVec inline evaluators)
  compute the last layer in half precision: an output beyond 65 504 is infinite there and correct
  elsewhere. Which path runs depends on the device: keep the training targets below, or force another path.
  `cynnl/vk/network.hpp` and `docs/inline-eval.md` say so, and a test keeps the statement true.
- **B9, grids with one feature no longer shift the grids after them (FP16, GPU)**: a grid with
  `featuresPerLevel = 1` and an odd number of values makes the next one start in the middle of a 32-bit
  word, which the FP16 reads ignored: wrong outputs of the fused inference, on every path. They now read
  such grids value by value; the layout of the parameters does not change.
- **Shared files** (new, `cynnl/core/file_io.hpp`): the safe save of B1 is public, `writeFileAtomically()`,
  with `readWholeFile()` and the checks of a section table that cannot wrap around, `rangeWithin()`,
  `fileSection()`, `copySection()`. `.cynnl` files and the pipeline cache of `HeadlessHost` use them.
- **Shared SPIR-V loader**: `SpirvLibrary(programs)` serves the program table of any library, no longer
  CyNNL's only. A `.spv` file that is there but cannot be read is now an error of `loadDirectory()`, no
  longer a missing file.
- **Shared CMake import** (new, `cmake/ImportCyNNL.cmake`, also in the installed package):
  `cynnl_import(FOR <library> VERSION <x.y.z> VULKAN <bool> DOCTEST <bool>)`. CyNNL is added once, whatever
  the number of libraries that ask for it in one build. Replaces the copy each library has.
- **Periodic grid** (new, opt-in): `EncodingConfig::periodic`, for Grid2D (`makeGrid2D(..., true)`), makes
  the grid repeat without a seam, on the CPU, on every GPU path and in the inline evaluators. The default
  changes nothing: same results, same files. A network with a periodic grid makes a file that 0.4.1 and
  older refuse. `EncodingSliceDesc::pad0` is now `gridFlags`, in C++ and in Slang (same layout).

## Changes in 0.4.1

Asked by Cyngine (handoff of 2026-12-13 and part A of the addenda for CyNNL 0.4). Additive: nothing
that builds against 0.4.0 needs a change, and no numerical result changes.

- **Pipelines built when a network needs them**: `VkNetwork::create` builds only the pipelines of
  the network's own path (inference backend, fused or not, training when enabled); a kernel only
  another call uses (indirect dispatch, `recordEncode`, `recordInferMlpOnly` of a fused network...)
  is built at its first use, with the same bits. 12 → 3 pipelines for an inference-only FP16
  network on an RTX 3090, 25 → 10 with training. `VkNetwork::builtPipelineCount()`. What a creation
  costs without a cache, and why a host keeps `ExternalVkContext::pipelineCache` between runs:
  [vk-utilities.md](docs/vk-utilities.md#pipelines-and-their-cost-041).
- **`CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT`** (Slang define, default 128): bounds the fixed-width variants
  `cynnlMlpEvalFp16Auto` holds; a host shader with networks 64 wide at most passes 64 (Cyngine's path
  tracer: 1.35 → 0.87 MB of SPIR-V). Wider networks use the dynamic evaluator, same bits.
- **Test host**: `HeadlessHostOptions::pipelineCacheFile` (`CYNNL_VK_PIPELINE_CACHE`) keeps compiled
  pipelines in a file; `shaderSource` / `spirvDirectory` (`CYNNL_VK_SPIRV_DIR`) give CyNNL's programs
  to a build without embedded SPIR-V. `externalContext()` now carries both.
- **Tests**: one access point for the test programs (`testSpirv(name)` in
  `tests/vulkan/test_programs.cpp`, read from files; the list is in the build manifest); the
  replacement of the global `operator new` / `delete` is in its own file
  (`tests/cpu/alloc_counter_new_delete.cpp`) behind `tests/cpu/alloc_counter.hpp`; the test
  allocators build for Android below API 28 (`posix_memalign`). New Vulkan cases: the width limit,
  the pipelines of a network, the test host's cache and SPIR-V folder (60 cases).

## Highlights in 0.4.0

### Nothing blocks in a frame

- Every synchronous transfer has a `record…` form recorded into the host's command buffer, with staging the host owns (`StagingRange`): `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordReinitialize`, `recordUploadMlpLayer`, `recordTrainStateReadback` + `decodeTrainState`. The synchronous forms are built on the same code and give the same bits.
- Frozen weights: `setWeightsFrozen(true)` makes every training call record nothing (forward outputs still written), for reproducible frames; `recordReinitialize(cmd, staging, seed)` returns to a known state.

### The engine owns threads, memory and shaders

- `IParallelExecutor` / `setParallelExecutor`: the CPU path runs on the host's threads and creates none; `shutdownThreadPool()` frees CyNNL's own pool.
- `setHostAllocator` routes the long-lived CPU memory (`cynnl::Vector<T>`, `HostAllocated`), with `hostMemoryStats()`. `ExternalVkContext::allocationCallbacks` is passed to every Vulkan create/destroy; `VkContext::deviceMemoryStats()` and `VkNetwork::allocatedDeviceMemoryBytes()` give the GPU memory.
- No run-time shader compilation and no embedded SPIR-V required: `SpirvLibrary` loads the programs from a folder or from memory (`ExternalVkContext::shaderSource`); `spirvPrograms()` and `src/vk/programs.inc` list them; `CYNNL_EMBED_SPIRV=OFF` builds `cynnl_vk` without them.
- The Vulkan headers and volk are Cyveyl's (1.4.350, `VK_NO_PROTOTYPES`), in `third_party/`; nothing is downloaded at configuration.

### Two paths at run time, one inline interface

- The path follows what the device **enabled** (never the vendor); `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` force the paths without; `executionBackendName(activeInferBackend())` names the one in use.
- `cynnlEvalInline(desc, networkId, net, in, out)` exists in `cynnl_inline_eval` (FP16) and `cynnl_inline_eval_coopvec` (CoopVec when the network holds CoopVec weights, FP16 otherwise) with the same signature: a host shader compiled with and without `CYVEYL_COOPVEC=1` changes nothing else. The network comes as bound buffers (`CynnlInlineBuffers`) or device addresses (`CynnlInlineAddresses`, `VkNetworkCreateInfo::deviceAddressBuffers`, `inlineInferAddresses`).
- The public Slang modules take generic storage (`ICynnlArray<T>`, `ICynnlBytes`, `CynnlBytesAt`) and compile with Cyveyl's options (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`).

### Images

- `VkNetworkCreateInfo::imageInference` + `recordInferImages`: up to four input images (RGBA16F, RG16F, R32F...) with per-channel scale and offset, one output image, any region; bit-identical to `recordInfer`. `ComputeKernel` binds sampled and storage images (`ComputeKernelDesc::sampledImageCount` / `storageImageCount`).

### Conventions and build

- Space, unit, sign and resolution of every input and output are written at the top of `<cynnl/vk/network.hpp>`: CyNNL has no unit and no frame; the host maps its centimetres into each encoding's domain.
- `CYNNL_CYNGINE_STRICT` / `CYNNL_CYNGINE_TIER` reproduce Cyngine's options and its four tiers; `scripts/validate_cyngine.py` builds and tests them on Windows and Linux (WSL). `docs/BuildManifest.md` lists sources, definitions, shader programs, system libraries and dependencies. Unity builds are supported.

## Breaking changes

1. **`cynnl::Vector<T>`:** `CpuNetwork` containers and `OptimizerState::m` / `v` use the host allocator; code that assigns them to a `std::vector` copies explicitly or takes a `std::span`.
2. **Slang:** `CynnlCoopLayerMeta` moved to `cynnl_common` (re-exported by `cynnl_coopvec`); public functions gained deduced storage generics (calls compile unchanged).
3. **Device requirements:** `shaderInt64` (with `bufferDeviceAddress`) and `shaderStorageImageWriteWithoutFormat` are requested; without them only the features that need them are `Unsupported`.
4. **Build:** `cmake/FetchDeps.cmake` is gone (dependencies in `third_party/`).
5. **Thread pool:** freed by `shutdownThreadPool()` or by installing an executor (it lived until process exit).

`.cynnl` files written by 0.3 remain readable, and a file trained on one path loads on the other.

## Included

- C++20 CPU reference with graphical encodings, tiny MLPs, training, EMA, QAT and `.cynnl` persistence.
- Optional Vulkan/Slang runtime with feature-dependent inference/training backends, direct/indirect recording, a split training API, image inputs and outputs, and inline shader modules with one interface on both paths.
- CMake presets and package, CPU/Vulkan tests, GPU benchmark and English/French documentation.

## Known limitations

- The host creates the Vulkan device, enables the required features (see `queryDeviceRequirements`), and manages submission, synchronization and device lifetime.
- Without a pipeline cache, every pipeline a network builds is compiled by the driver (seconds each, minutes for an unspecialized CoopVec kernel): keep a `VkPipelineCache` between runs and create networks while loading ([vk-utilities](docs/vk-utilities.md#pipelines-and-their-cost-041)).
- `recordInferImages` adds two conversion passes around `recordInfer`; reading textures with no extra pass at all is the inline path (`cynnlEvalInline` in the host's own shader).
- GPU QAT uses the FP16 training kernels (no cooperative-matrix QAT).
- By default GPU gradient reductions use float atomics and are not bit-reproducible between runs. `deterministicReductions` makes the loss and the MLP gradients reproducible; gradients of trainable encodings (grids) still use atomics. The CPU reference is deterministic for a given thread count, whatever the size of the grids.
- Cooperative backends require compatible hardware and dimensions; requests can fall back. Cooperative vector inference supports hidden widths 16, 32, 64 and 128 and up to 64 outputs. Cooperative vector and INT8 are inference paths, not separate training engines.
- CPU FP16 and INT8 modes emulate inference precision without GPU hardware.
- CI targets Windows and Linux. Validate other platforms/devices directly. Benchmark values describe one configuration and do not predict performance elsewhere.

## Issues

This snapshot does not contain a maintained bug-by-bug list. Consult or report reproducible problems in the [issue tracker](https://github.com/MrMybal/CyNNL/issues), including your configuration and active backend.
