<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (open locally)</a><br>
      <a href="https://github.com/MrMybal/CyNNL">Repository</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNNL</strong><br>Cy NeuralNetworkLibrary</td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.4.2</strong></a></p>
      <p><sub>Distribution</sub><br>Source build</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNNL — Cy NeuralNetworkLibrary</h1>

CyNNL is a C++20, Slang and Vulkan library for developers integrating small neural networks into a renderer. It combines differentiable graphical encodings, fused single-pass tiny MLP inference and online training, and a multithreaded CPU reference backend. It has no Python or CUDA dependency and does not depend on a particular engine.

> **0.4.2 · Source distribution**
>
> Build from source and validate the selected backend on your target device. Read the [version notes and limitations](VERSION.md) and, when upgrading from 0.3, the [migration guide](docs/migration-0.4.md). Engines that compile CyNNL's sources themselves read the [build manifest](docs/BuildManifest.md). A stable/alpha/beta designation has not been established.

## What you can build

Train and evaluate compact networks for neural radiance caching, neural materials or texture representations. Use the CPU for headless numerical work, record Vulkan compute work inside your engine's command buffers, or import the public Slang modules. CyNNL supplies neural building blocks; these rendering applications remain host integrations.

The [bilingual manual](Documentation/Documentation.html#/en/overview) covers CPU examples, Vulkan ownership and synchronization, configuration, persistence and [benchmark context](Documentation/Documentation.html#/en/benchmarks). Clone or download the repository, then open `Documentation/Documentation.html` in a browser. GitHub's file viewer does not execute this HTML reader.

## Features

- **Eight encoding types:** Identity, Frequency, TriangleWave, OneBlob, SphericalHarmonics, MultiResGrid2D (optionally periodic, for tiling textures), MultiResHashGrid3D and Composite, with forward and backward paths.
- **Tiny MLPs:** any multiple of 16 from 16 to 128 hidden neurons, 1–6 hidden layers, eight activations and multiple networks of the same topology.
- **CPU reference:** FP32, emulated FP16 and emulated INT8 inference; training and numerical gradient checks.
- **Vulkan backends:** fused single-pass Encoding + MLP inference (with packed `half2` FP16 `HashGrid3D`/`Grid2D` tables synced after Adam/EMA), FP16 compute, INT8 DP4a inference, cross-vendor `VK_KHR_cooperative_matrix` inference/training and NVIDIA `VK_NV_cooperative_vector` (`InferencingOptimal`) inference. Selection depends on hardware and network shape; inspect the active backend after creation.
- **Training:** five losses plus host-computed output gradients (split forward/backward API), Adam or momentum SGD, trainable grids, EMA inference weights, quantization-aware training (CPU), dynamic loss scaling with GPU-side skipping of empty or non-finite steps.
- **Integration:** non-owning Vulkan context with `queryDeviceRequirements` and host-enabled feature intersection, `queryRequirements` / `validateInfer` before recording, `Status`-returning `record*` calls with entry barriers, push descriptors or a per-frame `DescriptorArena`, public `ComputeKernel`, non-blocking weight/loss readback, separate `maxInferBatchSize` / `maxTrainBatchSize` VRAM sizing, direct/indirect recording, read-only zero-copy `BufferSlice` accessors for inline Slang modules (`import cynnl;` / `import cynnl_coopvec;`), `find_package(CyNNL)` or native `add_subdirectory()` (`CYNNL_PUBLIC_SLANG_DIR`) and versioned `.cynnl` persistence with CRC32.

---

## Installation

Use a C++20 compiler, CMake 3.23+ and Ninja. Windows users should run the presets from an x64 Visual Studio developer shell. The CPU build needs neither Vulkan nor Slang.

```sh
git clone https://github.com/MrMybal/CyNNL.git
cd CyNNL
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

The Vulkan runtime also needs a Vulkan 1.3 device/driver with the shader features used by the selected backend. CMake fetches pinned Vulkan-Headers, volk and doctest; it uses an installed `slangc` or downloads Slang 2026.23. The first configuration normally needs network access.

<details>
<summary>Vulkan build and CMake integration</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --test-dir build/vk-release --output-on-failure
```

Pass `-DCYNNL_SLANGC_PATH=/path/to/slangc` during configuration to select your compiler. `CYNNL_VK_DEVICE=AMD` or `NVIDIA` filters devices in tests and benchmarks; it does not select the library's host-owned device.

After `cmake --install`, consume the package with `find_package(CyNNL 0.4 CONFIG REQUIRED)` and link `cynnl::core` or `cynnl::vk`; `cynnl_add_slang_shader` is available to compile your own Slang kernels against the public modules.

To embed the source via `add_subdirectory` instead, link `cynnl::core` or `cynnl::vk` (tests and benchmarks automatically default `OFF` when CyNNL is not the top-level project, and `CYNNL_PUBLIC_SLANG_DIR` is exposed as both a cache variable and target property):

```cmake
add_subdirectory(external/CyNNL)
target_link_libraries(my_app PRIVATE cynnl::vk)
# Pass -I ${CYNNL_PUBLIC_SLANG_DIR} to slangc for `import cynnl;` / `import cynnl_coopvec;`
```

A library built on CyNNL uses `cynnl_import()`, which adds CyNNL once even when several libraries of one build ask for it:

```cmake
include(${CYNNL_DIR}/cmake/ImportCyNNL.cmake) # find_package(CyNNL) includes it already
cynnl_import(FOR MyLibrary VERSION 0.4.2 VULKAN ON)
```

Windows and Linux are CI targets. Other platforms and GPU vendors require validation on the actual device. See the [build guide](Documentation/Documentation.html#/en/quickstart/build).

</details>

## Benchmarks (v0.2.0 — Unfused vs Fused)

Measured via Vulkan Timestamp Queries (`cynnl-bench --v02`, median of 7 runs, `DEVICE_LOCAL` VRAM). Fused v0.2 evaluates encodings (`half2` FP16 `HashGrid3D`/`Grid2D` + analytic encodings) and the MLP in a single compute dispatch with zero intermediate `encodedScratchBuf` round-trip.

### NVIDIA GeForce RTX 3090 (`subgroup=32`, `CoopMat 16x16x16`, `CoopVec InferencingOptimal`)

| Workload | Samples | Backend | Unfused (ms) | Fused v0.2 (ms) | Speedup | VRAM (Unfused → Fused) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 1.00M | `GpuCoopMat` | 5.998 | 4.010 | **1.50×** | 188 → 4.5 MB |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 3.68M (1440p) | `GpuCoopMat` | 22.115 | 15.096 | **1.47×** | 679 → 4.5 MB |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 1.00M | `GpuCoopVec` | 5.587 | **2.169** | **2.58×** | 188 → 4.5 MB |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 3.68M (1440p) | `GpuCoopVec` | 20.386 | **8.467** | **2.41×** | 679 → 4.5 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 1.00M | `GpuCoopMat` | 4.885 | 3.153 | **1.55×** | 187 → 3.6 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 3.68M (1440p) | `GpuCoopMat` | 18.560 | 11.768 | **1.58×** | 679 → 3.6 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 1.00M | `GpuCoopVec` | 4.814 | **1.879** | **2.56×** | 187 → 3.6 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 3.68M (1440p) | `GpuCoopVec` | 18.181 | **7.211** | **2.52×** | 679 → 3.6 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 1.00M | `GpuCoopMat` | 1.771 | 0.678 | **2.61×** | 122 → 0.1 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 3.68M (1440p) | `GpuCoopMat` | 6.731 | 2.893 | **2.33×** | 450 → 0.1 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 1.00M | `GpuCoopVec` | 1.894 | **0.431** | **4.39×** | 122 → 0.1 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 3.68M (1440p) | `GpuCoopVec` | 7.054 | **1.742** | **4.05×** | 450 → 0.1 MB |
| NTC 2D (`Grid2D 8L → 2×32`) | 3.68M (1440p) | `GpuCoopMat` | 4.347 | 3.013 | **1.44×** | 228 → 3.1 MB |
| NTC 2D (`Grid2D 8L → 2×32`) | 3.68M (1440p) | `GpuCoopVec` | 4.499 | **2.112** | **2.13×** | 228 → 3.1 MB |
| NTC 2D (`Grid2D 8L → 3×64`) | 3.68M (1440p) | `GpuCoopMat` | 9.645 | 8.970 | **1.08×** | 228 → 3.3 MB |
| NTC 2D (`Grid2D 8L → 3×64`) | 3.68M (1440p) | `GpuCoopVec` | 9.287 | **4.679** | **1.98×** | 228 → 3.3 MB |

*Online NRC training (`HG12+SH3+OB8 → 4×64`, RelativeL2 + Adam + EMA + sparse FP16 table sync) on RTX 3090:* **0.478 ms** / 1 step (`16,384` samples, `GpuCoopMat`, **7.58×** faster than `GpuFp16`), **0.778 ms** / 1 step (`32,768` samples, **8.38×**).

### AMD Radeon(TM) Graphics (`subgroup=64` / Wave32 WMMA, `CoopMat 16x16x16`, `CoopVec=NO`)

| Workload | Samples | Backend | Unfused (ms) | Fused v0.2 (ms) | Speedup | VRAM (Unfused → Fused) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 1.00M | `GpuCoopMat` | 449.898 | **198.055** | **2.27×** | 188 → 4.5 MB |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 3.68M (1440p) | `GpuCoopMat` | 1839.441 | **728.443** | **2.53×** | 679 → 4.5 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 1.00M | `GpuCoopMat` | 422.206 | **158.255** | **2.67×** | 187 → 3.6 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 3.68M (1440p) | `GpuCoopMat` | 1351.651 | **587.084** | **2.30×** | 679 → 3.6 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 1.00M | `GpuCoopMat` | 88.228 | **33.279** | **2.65×** | 122 → 0.1 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 3.68M (1440p) | `GpuCoopMat` | 265.592 | **121.904** | **2.18×** | 450 → 0.1 MB |
| NTC 2D (`Grid2D 8L → 2×32`) | 3.68M (1440p) | `GpuCoopMat` | 372.510 | **135.583** | **2.75×** | 228 → 3.1 MB |
| NTC 2D (`Grid2D 8L → 3×64`) | 3.68M (1440p) | `GpuCoopMat` | 661.649 | **396.821** | **1.67×** | 228 → 3.3 MB |

*Online NRC training (`HG12+SH3+OB8 → 4×64`, RelativeL2 + Adam + EMA) on AMD Radeon:* `GpuCoopMat` achieves **12.07×** (`16,384` samples) to **23.14×** (`32,768` samples) speedup over `GpuFp16`.

## First CPU network

```cpp
#include <cynnl/core/network.hpp>
#include <iostream>
#include <utility>
#include <vector>

int main() {
    cynnl::NetworkConfig cfg;
    cfg.encoding = cynnl::EncodingConfig::makeFrequency(2, 4, true);
    cfg.mlp.hiddenWidth = 32;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 1;
    cfg.loss = cynnl::LossType::L2;
    auto result = cynnl::CpuNetwork::create(cfg);
    if (!result) {
        std::cerr << result.status().message << '\n';
        return 1;
    }
    auto net = std::move(result).value();
    std::vector<float> inputs{0.25f, 0.75f};
    std::vector<float> targets{0.5f}, outputs(1);
    for (int step = 0; step < 100; ++step)
        net.trainStep(inputs, targets, 1);
    net.infer(inputs, outputs, 1);
    std::cout << outputs[0] << '\n';
}
```

Inputs and targets are contiguous sample-major float arrays, sized using `inputDim()` and `outputDim()`. Check `Result`/`Status` before using a value. The [training guide](Documentation/Documentation.html#/en/training) explains loss, EMA and QAT choices.

---

## License

CyNNL uses the [MIT license](LICENSE). Preserve the applicable third-party notices when distributing dependencies or the generated manual.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Test builds only |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | Optional Vulkan build headers |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Optional Vulkan runtime loader |
| [Slang 2026.23](https://github.com/shader-slang/slang/releases/tag/v2026.23) | [MIT and component notices](https://github.com/shader-slang/slang/blob/v2026.23/LICENSE) | Build-time shader compiler, unused by CPU-only builds |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Documentation generation and distributed reader |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation compilation, highlighting and bundling; no C++ runtime dependency |

## References

- [English manual — open the downloaded HTML](Documentation/Documentation.html#/en/overview)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNNL)
- [Issue tracker](https://github.com/MrMybal/CyNNL/issues)
