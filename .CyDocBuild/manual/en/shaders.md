---
id: shaders
title: Public Slang modules
description: Import inline encodings and MLP evaluation into host shaders.
section: Manual
order: 5
parent: vulkan
revision: 1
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

## Select an integration level {#choice}

Use [VkNetwork](doc:vulkan) first when you need managed network buffers and batched inference/training. Use public Slang helpers when evaluation must be embedded directly in an existing shader. These inline helpers evaluate models; they are not a replacement for the batched optimizer and training recording API.
