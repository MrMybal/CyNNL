---
id: quickstart
title: Build and first CPU network
description: Build cynnl_core, link an application and run a minimal training example.
section: Manual
order: 1
parent: overview
revision: 1
---

## Build the library {#build}

Install a C++20 compiler, CMake 3.23+ and Ninja. On Windows, open an x64 Visual Studio developer terminal so MSVC and the Windows SDK are available. On Linux, use a C++20-capable toolchain. Initial configuration fetches doctest when tests are enabled.

```sh
git clone https://github.com/MrMybal/CyNNL.git
cd CyNNL
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

The `cpu-release` preset disables Vulkan and benchmarks, builds `cynnl_core` and registers the CPU test executable. The `cpu-debug` configure/build presets provide a debug alternative; run `ctest --test-dir build/cpu-debug --output-on-failure` for that directory.

## Link your application {#link}

The source build provides `cynnl::core` and, with Vulkan enabled, `cynnl::vk`. No installed `find_package(CyNNL)` configuration is supplied. Place the checkout under your application's `external/CyNNL` directory and configure it before adding it:

```cmake
set(CYNNL_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNNL)
target_link_libraries(my_app PRIVATE cynnl::core)
```

## Train a small mapping {#example}

Save this as your application's `main.cpp` and add it to `my_app`. It trains one two-dimensional sample toward one scalar target, then prints a prediction. This demonstrates API use rather than a generalization experiment.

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

After building and running your application, it prints a finite scalar. Increase the training dataset and evaluate held-out samples for a useful model. Check [configuration](doc:configuration) and [training](doc:training) before adapting the dimensions.
