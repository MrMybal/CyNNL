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
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a></p>
      <p><sub>Distribution</sub><br>Source build</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNNL — Cy NeuralNetworkLibrary</h1>

CyNNL is a C++20, Slang and Vulkan library for developers integrating small neural networks into a renderer. It combines differentiable graphical encodings, tiny MLP inference and training, and a multithreaded CPU reference backend. It has no Python or CUDA dependency and does not depend on a particular engine.

> **0.1.0 · Source distribution**
>
> Build from source and validate the selected backend on your target device. Read the [version notes and limitations](VERSION.md). A stable/alpha/beta designation has not been established.

## What you can build

Train and evaluate compact networks for neural radiance caching, neural materials or texture representations. Use the CPU for headless numerical work, record Vulkan compute work inside your engine's command buffers, or import the public Slang modules. CyNNL supplies neural building blocks; these rendering applications remain host integrations.

The [bilingual manual](Documentation/Documentation.html#/en/overview) covers CPU examples, Vulkan ownership and synchronization, configuration, persistence and [benchmark context](Documentation/Documentation.html#/en/benchmarks). Clone or download the repository, then open `Documentation/Documentation.html` in a browser. GitHub's file viewer does not execute this HTML reader.

## Features

- **Eight encoding types:** Identity, Frequency, TriangleWave, OneBlob, SphericalHarmonics, MultiResGrid2D, MultiResHashGrid3D and Composite, with forward and backward paths.
- **Tiny MLPs:** 16, 32, 64 or 128 hidden neurons, 1–6 hidden layers, eight activations and multiple networks of the same topology.
- **CPU reference:** FP32, emulated FP16 and emulated INT8 inference; training and numerical gradient checks.
- **Vulkan backends:** FP16 compute, INT8 dot-product inference, cooperative matrix inference/training and NVIDIA cooperative vector inference. Selection depends on hardware and network shape; inspect the active backend after creation.
- **Training:** five losses, Adam or momentum SGD, trainable grids, EMA inference weights and quantization-aware training.
- **Integration:** non-owning Vulkan context, direct/indirect recording, inline Slang modules and versioned `.cynnl` persistence with CRC32.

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

To embed the source, set options before `add_subdirectory` and link `cynnl::core` or `cynnl::vk`:

```cmake
set(CYNNL_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNNL)
target_link_libraries(my_app PRIVATE cynnl::core)
```

Windows and Linux are CI targets. Other platforms and GPU vendors require validation on the actual device. See the [build guide](Documentation/Documentation.html#/en/quickstart/build).

</details>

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
