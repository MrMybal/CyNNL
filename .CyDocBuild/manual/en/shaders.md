---
id: shaders
title: Public Slang modules
description: Import inline encodings and MLP evaluation into host shaders.
section: Manual
order: 5
parent: vulkan
revision: 2
---

## Import the public modules {#imports}

Add `shaders/public/` to your Slang module search path. The umbrella module exports common descriptors, encodings and the ordinary inline MLP helpers:

```hlsl
import cynnl;
// Optional when the device and shader stage support cooperative vectors:
import cynnl_coopvec;
```

`cynnl_mlp_inline` supplies `cynnlMlpEvalFp16` and `cynnlMlpEvalDp4a`; `cynnl_coopvec` supplies `cynnlMlpEvalCoopVec`. Include only the path and capabilities required by your shader. The specialized cooperative vector module is not a universal hardware fallback.

## Supply descriptors and weights {#buffers}

Inline evaluation uses host-provided buffers and descriptors. Match encoded dimension padding, layer offsets, network IDs, bias settings and activation parameters to the uploaded model. Importing the module does not allocate or upload a network. Consult the public Slang signatures and the Vulkan kernels as integration examples; keep weight layout conversion consistent with the chosen path.

Integrate evaluation into a compute, fragment or ray-tracing shader only when its required operations and device features are available in that stage. CPU configuration objects are not automatically shader descriptors. The host owns descriptor binding, barriers and graphics/compute dependencies.

Version 0.2.0 exposes live `BufferSlice` views through `encodingSlicesBuffer()`, `gridLevelsBuffer()`, `encodingParamsBuffer()`, `encodingParamsHalfBuffer()`, `mlpLayerDescsBuffer()` and the MLP weight accessors. Use the same `useEma` choice for all related slices. Cooperative vector accessors return the appropriate descriptors, weights and biases for the active layout. Treat these views as read-only, keep their owning network alive, and synchronize GPU training before shader reads; requesting a view does not copy data or transfer ownership.

For packed grid tables, use `cynnlEncodeHashGrid3DFp16` or `cynnlEncodeCompositeFp16`. Keep the selected parameter representation consistent with the encoding helper. CMake exposes `CYNNL_PUBLIC_SLANG_DIR` as a cache variable and target property for the public module search path.

## Select an integration level {#choice}

Use [VkNetwork](doc:vulkan) first when you need managed network buffers and batched inference/training. Use public Slang helpers when evaluation must be embedded directly in an existing shader. These inline helpers evaluate models; they are not a replacement for the batched optimizer and training recording API.
