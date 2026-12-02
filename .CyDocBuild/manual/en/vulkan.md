---
id: vulkan
title: Vulkan host integration
description: Create a non-owning context, select backends and record synchronized work.
section: Manual
order: 4
parent: overview
revision: 2
---

## Build the runtime {#build}

Use a Vulkan 1.3 driver and the required enabled device features. Configure and build:

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --test-dir build/vk-release --output-on-failure
```

`CYNNL_ENABLE_VULKAN`, `CYNNL_BUILD_TESTS` and `CYNNL_BUILD_BENCHMARKS` control the targets. CMake fetches Vulkan-Headers 1.4.309 and volk `vulkan-sdk-1.4.309.0`. `CYNNL_SLANGC_PATH` selects an explicit Slang compiler; otherwise CMake searches for `slangc` and can download 2026.23. Set `CYNNL_FETCH_SLANG=OFF` to forbid that download.

## Own the device in the host {#ownership}

Include `cynnl/vk/network.hpp`. The host supplies a live instance, physical device, logical device, compute queue family and optional `vkGetInstanceProcAddr`. CyNNL does not create or destroy the instance or device. Query and enable required features before device creation; capability discovery cannot enable features on an existing device.

The following is an integration fragment: the Vulkan handles are supplied by your renderer, and `cfg` is a validated `NetworkConfig`.

```cpp
cynnl::vk::ExternalVkContext ext{
    instance, physicalDevice, device, computeQueueFamily, vkGetInstanceProcAddr
};
auto contextResult = cynnl::vk::VkContext::create(ext);
if (!contextResult) { /* report contextResult.status().message */ return; }
auto ctx = std::move(contextResult).value();

cynnl::vk::VkNetworkCreateInfo info;
info.config = cfg;
info.maxBatchSize = 32768;
info.inferBackend = cynnl::ExecutionBackend::Auto;
info.trainBackend = cynnl::ExecutionBackend::Auto;
auto networkResult = cynnl::vk::VkNetwork::create(ctx, info);
if (!networkResult) { /* report networkResult.status().message */ return; }
auto net = std::move(networkResult).value();
```

Keep `ctx` at a stable address and alive longer than networks and `GpuBuffer` objects that reference it. Wait for in-flight work before destroying those resources, and destroy them before the host device. Use `enableTraining = false` for an inference-only network to avoid training storage.

## Fused inference and independent batch limits {#fused}

Version 0.2.0 enables `VkNetworkCreateInfo.enableFusedInference` by default. `recordInfer` and `recordInferIndirect` evaluate the encoding and MLP in one dispatch using packed FP16 grid tables. Training keeps FP32 master/EMA parameters and synchronizes their FP16 representations after optimizer updates. Check `isFusedInferenceActive()` to observe this mode; set `enableFusedInference = false` before creation to compare with the separate encoding/MLP path. `recordEncode` and `recordInferMlpOnly` remain available for explicit pipelines.

Set `maxInferBatchSize` and `maxTrainBatchSize` separately when a large inference batch accompanies a smaller online training batch. A zero value falls back to `maxBatchSize`; disabling training gives a training capacity of zero. Inspect the corresponding getters and `allocatedDeviceMemoryBytes()` instead of estimating the internal allocation from inference resolution alone. Allocate host buffers for the relevant capacity and keep submitted counts within it.

## Inspect selected backends {#backends}

`ctx.capabilities()` exposes FP16, integer dot products, cooperative matrix/vector properties and subgroup information. Current cooperative paths require padded encoded dimensions ≤128. Cooperative vector inference also requires output dimensions ≤16; matrix compatibility requires the supported 16×16×16 shape and subgroup behavior. Cooperative matrix training additionally needs FP32 accumulation.

Auto prefers compatible CoopVec, then CoopMat, then FP16 for inference. Explicit CoopVec can fall back to CoopMat/FP16; explicit CoopMat or DP4a can fall back to FP16. Auto training selects compatible CoopMat or FP16. Use `activeInferBackend()`, `activeTrainBackend()` and `isCoopVecOptimalLayoutActive()` to observe actual selection. A vendor name alone does not establish support.

## Record and synchronize work {#recording}

`recordEncode`, `recordInfer`, `recordInferMlpOnly` and `recordTrainStep` record into your command buffer. The host submits it. A `BufferSlice` contains a `VkBuffer`, byte offset and byte size. Raw input/output data are sample-major float32, with sufficient storage for the batch. Supply storage-buffer usage and the correct alignment; indirect paths also need the relevant indirect usage.

```cpp
net.recordTrainStep(cmd, trainInputs, trainTargets, sampleCount);
ctx.barrierComputeToCompute(cmd);
net.recordInfer(cmd, queryInputs, queryOutputs, queryCount, true);
```

For GPU-generated sample counts, `recordTrainStepIndirect` and `recordInferIndirect` accept a count buffer and a maximum count. Keep the maximum within `maxInferBatchSize()` for inference or `maxTrainBatchSize()` for training and allocate buffers for that maximum. A producer writing the count needs compute-to-indirect/compute synchronization; `barrierComputeToIndirectAndCompute()` is provided. Manage cross-queue ownership and synchronization in the host. A compute-to-compute barrier does not cover every transfer or graphics consumer.

## Transfer weights {#weights}

Create a matching CPU network, then use `uploadFromCpu(queue, pool, cpuNet)` or `downloadToCpu(queue, pool, cpuNet)`. These helpers submit synchronous work. Save the downloaded CPU network through the [persistence API](doc:serialization). Keep readbacks out of the critical frame path when possible.
