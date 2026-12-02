---
id: quickstart
title: Compilation et premier réseau CPU
description: Compiler cynnl_core, lier une application et exécuter un entraînement minimal.
section: Manuel
order: 1
parent: overview
sourceRevision: 1
---

## Compiler la bibliothèque {#build}

Installez un compilateur C++20, CMake 3.23+ et Ninja. Sous Windows, ouvrez un terminal développeur Visual Studio x64 pour disposer de MSVC et du SDK Windows. Sous Linux, utilisez une chaîne compatible C++20. La configuration initiale récupère doctest lorsque les tests sont activés.

```sh
git clone https://github.com/MrMybal/CyNNL.git
cd CyNNL
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Le preset `cpu-release` désactive Vulkan et les benchmarks, compile `cynnl_core` et enregistre l’exécutable des tests CPU. Les presets de configuration/compilation `cpu-debug` proposent une variante de débogage ; lancez `ctest --test-dir build/cpu-debug --output-on-failure` pour ce dossier.

## Lier votre application {#link}

Les sources fournissent `cynnl::core` et, si Vulkan est activé, `cynnl::vk`. Aucune configuration installée `find_package(CyNNL)` n’est fournie. Placez le dépôt dans `external/CyNNL` de votre application, puis configurez-le avant de l’ajouter :

```cmake
set(CYNNL_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNNL)
target_link_libraries(my_app PRIVATE cynnl::core)
```

## Entraîner une petite correspondance {#example}

Enregistrez ce code dans le `main.cpp` de votre application et ajoutez-le à `my_app`. Il entraîne un échantillon à deux dimensions vers une cible scalaire, puis affiche une prédiction. Il illustre l’API sans constituer une expérience de généralisation.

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

Après compilation et exécution de votre application, une valeur scalaire finie s’affiche. Augmentez le jeu d’entraînement et évaluez des échantillons distincts pour obtenir un modèle utile. Consultez la [configuration](doc:configuration) et l’[entraînement](doc:training) avant d’adapter les dimensions.
