---
id: overview
title: CyNNL overview
description: Choose a CPU or Vulkan integration for compact neural rendering networks.
section: Manual
order: 0
revision: 3
---

## Choose your starting point {#getting-started}

CyNNL 0.4.2 supplies differentiable encodings, small fully connected networks and training primitives. It is an engine-independent C++20 library with an optional Slang/Vulkan runtime. Rendering systems such as neural radiance caches and neural texture representations must be built around these primitives.

- [Build a CPU example](doc:quickstart#build) without Vulkan, Slang, Python or CUDA.
- [Configure encodings and networks](doc:configuration) for your data.
- [Train and evaluate](doc:training) with FP32 master parameters and optional EMA/QAT.
- [Integrate Vulkan](doc:vulkan) into an existing device and command-buffer workflow.
- [Use inline shaders](doc:shaders), [save weights](doc:serialization), or [diagnose a failure](doc:troubleshooting).

When upgrading from 0.3, use `auto` or `std::span` for CPU parameter views. The network stores its parameters in `cynnl::Vector<T>` with the host allocator. See the [0.4 migration guide](https://github.com/MrMybal/CyNNL/blob/main/docs/migration-0.4.md).

## Execution choices {#backends}

| Backend | Inference | Training |
| --- | --- | --- |
| CpuRef | FP32, emulated FP16/INT8 | CPU floating-point reference |
| GpuFp16 | Vulkan compute | Vulkan forward/backward and optimizer |
| GpuDp4a | INT8 dot products when supported | Uses the training backend separately |
| GpuCoopMat | Compatible cooperative matrix shapes | Requires FP32 accumulation capability |
| GpuCoopVec | NVIDIA cooperative vector; compatible dimensions | Uses the training backend separately |

Auto selects a compatible GPU backend, with FP16 fallback. It does not choose INT8 automatically. Inspect `activeInferBackend()` and `activeTrainBackend()` rather than assuming the requested backend was selected.

## Reading the manual {#navigation}

Use the page tree, section outline and search. English and French contain the same topics and stable page IDs. The entire `Documentation/` folder can be opened locally through `Documentation.html` without Node.js or a server. CyDoc 0.2.0 provides the reader; its version is independent of CyNNL.

See [benchmark context](doc:benchmarks) and [licensing](doc:licensing) before comparing results or redistributing components.
