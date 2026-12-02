---
id: serialization
title: Save and restore networks
description: Use the versioned .cynnl container and choose checkpoint contents.
section: Manual
order: 6
parent: overview
revision: 1
---

## Save a checkpoint {#save}

`CpuNetwork::save(path, flags)` returns a `Status`; check it before reporting a saved model. `SaveFlags::Default` includes FP32, FP16, INT8 and EMA weights plus encoding parameters. `SaveFlags::FullWithOptim` also stores optimizer state for training continuation.

```cpp
auto status = net.save("model.cynnl", cynnl::SaveFlags::FullWithOptim);
if (!status) {
    std::cerr << status.message << '
';
    return 1;
}
auto restored = cynnl::CpuNetwork::load("model.cynnl");
if (!restored) {
    std::cerr << restored.status().message << '
';
    return 1;
}
```

This fragment continues an application with a `CpuNetwork net` and standard stream headers. File paths are resolved by the host process. Keep large trained assets separate from source-control defaults.

## Memory serialization and layout {#format}

Include `cynnl/core/serializer.hpp` for `serializeNetwork()` and `deserializeNetwork()`, which work with byte vectors/spans. The v1 format has a 64-byte header and 64-byte-aligned sections: META, ENCD, MLPC, W32M, W16I, W8QT, WEMA, EPRM, EEMA and OPTM. Section entries describe offsets, sizes and checksums.

CRC32 detects accidental corruption; it is not an authenticity mechanism. Preserve version/size validation when loading. A training checkpoint needs the parameters and state required by your continuation workflow, not merely an inference representation.

## Vulkan models {#gpu}

Use a compatible CPU network as the persistence bridge: [download GPU weights](doc:vulkan#weights), save it, load it later and upload it into a matching Vulkan network. Synchronize outstanding work before transfers. The format does not serialize Vulkan device handles, descriptor sets or command buffers.
