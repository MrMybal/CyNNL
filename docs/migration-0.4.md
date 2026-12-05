# Migrating from CyNNL 0.3 to 0.4

[Français](migration-0.4.fr.md) · [Version notes](../VERSION.md) · [Build manifest](BuildManifest.md)

0.4 prepares CyNNL for an engine that compiles it itself and drives the GPU (Cyngine and its
renderer Cyveyl). Most of it is additive. This guide lists what can break a 0.3 build, then the new
calls an engine integration should adopt.

## 1. Changes that can break a 0.3 build

### CPU parameters live in `cynnl::Vector<T>`

`CpuNetwork`'s parameter, EMA, FP16 and optimizer containers (`mlpMasterParams()`,
`mlpEmaParams()`, `encMasterParams()`, `mlpOptimStates()`... and `OptimizerState::m` / `v`) are now
`cynnl::Vector<T>`: a `std::vector<T, cynnl::HostAllocator<T>>` whose memory goes through the host
allocator (`<cynnl/core/host_allocator.hpp>`). Element access, `size()`, `data()`, iteration and
`std::span` conversions are unchanged. What no longer compiles is mixing the two vector types:

```cpp
std::vector<float> w = net.mlpMasterParams();                 // 0.3
std::vector<float> w(net.mlpMasterParams().begin(),           // 0.4: copy explicitly
                     net.mlpMasterParams().end());
void use(std::span<const float> w);                           // or take a span
```

### Public Slang modules take generic storage

The functions of `cynnl_encodings`, `cynnl_mlp_inline`, `cynnl_inline_eval` and `cynnl_coopvec`
take every read-only buffer through an interface: `ICynnlArray<T>` (what `StructuredBuffer<T>`
provides) or `ICynnlBytes` (what `ByteAddressBuffer` provides). Bound buffers still work as before,
and the same functions now also read through device addresses (`CynnlArrayAt<T>`,
`CynnlBytesAt`). The storage parameters come last and are deduced, so 0.3 calls compile
unchanged, including those that give the integer generic arguments explicitly
(`cynnlCoopVecLinear<32, 64>(x, weights, ...)`).

`cynnlCoopVecLinear` reads its matrix through two methods of the storage
(`cynnlMatMulAddOptimal`, `cynnlMatMulAddRowMajor`); a host type that implements
`ICynnlCoopVecBytes` provides both.

`CynnlCoopLayerMeta` moved from `cynnl_coopvec` to `cynnl_common` (`cynnl_coopvec` re-exports it):
an `import cynnl_coopvec;` keeps seeing it.

### Device features

`queryDeviceRequirements` now also asks for `shaderInt64` (with `bufferDeviceAddress`, for reads
through device addresses) and `shaderStorageImageWriteWithoutFormat` (for image outputs). A host
that passes its own `enabledFeatureChain` without them keeps working; only the features that need
them report `Unsupported` (`HardwareCapabilities::supportsInt64`,
`supportsStorageImageWriteWithoutFormat`).

### Build

- `cmake/FetchDeps.cmake` is gone: Vulkan-Headers 1.4.350, volk 1.4.350 and doctest live in
  `third_party/` and configuring downloads nothing. `CYNNL_USE_SYSTEM_VULKAN_HEADERS` and
  `CYNNL_USE_SYSTEM_VOLK` still exist; `CYNNL_VULKAN_HEADERS_DIR`, `CYNNL_VOLK_DIR` and
  `CYNNL_DOCTEST_DIR` point to other copies, and `Vulkan::Headers` / `volk::volk` targets defined
  before CyNNL are used as they are.
- The compute programs are listed once in `src/vk/programs.inc`. `CYNNL_EMBED_SPIRV=OFF` builds
  `cynnl_vk` without embedded SPIR-V: the host then gives the programs at run time.

### Behaviour

- Without an executor, CyNNL's CPU thread pool is freed by `shutdownThreadPool()` or by
  `setParallelExecutor()`; before 0.4 it lived until process exit.
- `executionBackendName(backend)` gives stable names ("fp16", "coopvec"...) for logs.

## 2. What an engine integration should adopt

| Need (Cyngine handoff) | 0.4 API |
|---|---|
| Nothing blocks in a frame | Every synchronous transfer has a `record…` form recorded into the host's command buffer: `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordReinitialize`, `recordUploadMlpLayer`, `recordTrainStateReadback` + `decodeTrainState`, with `StagingRange` buffers the host owns and sizes from `uploadStagingBytes()` & co. |
| No thread created | `setParallelExecutor(&engineExecutor)` (`<cynnl/core/executor.hpp>`) |
| No run-time shader compilation | `SpirvLibrary::loadDirectory` / `add`, `ExternalVkContext::shaderSource`; program list in `spirvPrograms()` and [the build manifest](BuildManifest.md) |
| Memory | `setHostAllocator` + `hostMemoryStats()` (CPU: the containers of `CpuNetwork` and the `VkNetwork` object; Vulkan handles go through the allocation callbacks), `ExternalVkContext::allocationCallbacks`, `VkContext::deviceMemoryStats()`, `VkNetwork::allocatedDeviceMemoryBytes()` |
| Two paths at run time | Chosen on what the device enabled; `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` force the paths without; `activeInferBackend()` + `executionBackendName()` report it |
| One inline interface | `cynnlEvalInline(desc, networkId, net, in, out)` in `cynnl_inline_eval` and `cynnl_inline_eval_coopvec`, with `CynnlInlineBuffers` (bound buffers) or `CynnlInlineAddresses` (device addresses, `VkNetworkCreateInfo::deviceAddressBuffers` + `inlineInferAddresses`) |
| Image inputs | `VkNetworkCreateInfo::imageInference` + `recordInferImages` (`ImageInput` / `ImageOutput`, per-channel scale and offset) |
| Determinism | `setWeightsFrozen(true)` (inference only, nothing changes) and `recordReinitialize(cmd, staging, seed)` (a known state); `deterministicReductions` for reproducible training |
| Conventions | Written at the top of `<cynnl/vk/network.hpp>`: CyNNL has no unit and no frame; the host maps centimetres into each encoding's domain (or with `ImageInput::scale` / `offset`) |

A model file written on one path loads on the other: `.cynnl` files hold FP32 weights, and every
path derives its own formats (FP16, INT8, CoopMat, CoopVec layouts) when the weights are uploaded.
