<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (ouvrir localement)</a><br>
      <a href="https://github.com/MrMybal/CyNNL">Dépôt</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNNL</strong><br>Cy NeuralNetworkLibrary</td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.4.2</strong></a></p>
      <p><sub>Distribution</sub><br>Compilation des sources</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNNL — Cy NeuralNetworkLibrary</h1>

CyNNL est une bibliothèque C++20, Slang et Vulkan destinée aux développeurs qui intègrent de petits réseaux neuronaux dans un moteur de rendu. Elle associe encodages graphiques différentiables, inférence fusionnée en une passe et entraînement online de petits MLP, ainsi qu’un backend CPU de référence multithread. Elle ne dépend ni de Python, ni de CUDA, ni d’un moteur particulier.

> **0.4.2 · Distribution des sources**
>
> Compilez les sources et validez le backend choisi sur votre matériel. Consultez les [notes de version et limites](VERSION.fr.md) et, pour passer de la 0.3, le [guide de migration](docs/migration-0.4.fr.md). Les moteurs qui compilent eux-mêmes les sources de CyNNL lisent le [manifeste de construction](docs/BuildManifest.fr.md). Aucun statut stable, alpha ou bêta n’a été établi.

## Ce que vous pouvez construire

Entraînez et évaluez des réseaux compacts pour le cache de radiance neuronal, les matériaux neuronaux ou les représentations de textures. Utilisez le CPU pour les calculs sans affichage, enregistrez les calculs Vulkan dans les tampons de commandes de votre moteur, ou importez les modules Slang publics. CyNNL fournit les briques neuronales ; ces applications de rendu restent à intégrer dans le logiciel hôte.

Le [manuel bilingue](Documentation/Documentation.html#/fr/overview) couvre les exemples CPU, la durée de vie et la synchronisation Vulkan, la configuration, la sauvegarde et le [contexte des benchmarks](Documentation/Documentation.html#/fr/benchmarks). Clonez ou téléchargez le dépôt, puis ouvrez `Documentation/Documentation.html` dans un navigateur. La visionneuse de fichiers GitHub n’exécute pas ce lecteur HTML.

## Fonctionnalités

- **Huit encodages :** Identity, Frequency, TriangleWave, OneBlob, SphericalHarmonics, MultiResGrid2D (périodique au besoin, pour les textures répétées), MultiResHashGrid3D et Composite, avec propagation avant et arrière.
- **Petits MLP :** tout multiple de 16 entre 16 et 128 neurones cachés, 1 à 6 couches cachées, huit activations et plusieurs réseaux de même topologie.
- **Référence CPU :** inférence FP32, FP16 émulé et INT8 émulé ; entraînement et vérifications numériques des gradients.
- **Backends Vulkan :** inférence fusionnée en une passe Encodage + MLP (avec tables `half2` FP16 `HashGrid3D`/`Grid2D` synchronisées après Adam/EMA), calcul FP16, inférence INT8 DP4a, inférence/entraînement `VK_KHR_cooperative_matrix` cross-vendor et inférence NVIDIA `VK_NV_cooperative_vector` (`InferencingOptimal`). Le choix dépend du matériel et de la forme du réseau ; vérifiez le backend actif après création.
- **Entraînement :** cinq pertes et gradients de sortie calculés par l’hôte (API forward/backward séparée), Adam ou SGD avec momentum, grilles entraînables, poids d’inférence EMA, entraînement conscient de la quantification (CPU), loss scaling dynamique avec saut sur GPU des pas vides ou non finis.
- **Intégration :** contexte Vulkan sans possession du périphérique avec `queryDeviceRequirements` et prise en compte des features réellement activées, `queryRequirements` / `validateInfer` avant l’enregistrement, appels `record*` renvoyant un `Status` avec barrières d’entrée, push descriptors ou `DescriptorArena` par frame, `ComputeKernel` public, relecture non bloquante des poids et de la perte, dimensionnement VRAM séparé `maxInferBatchSize` / `maxTrainBatchSize`, enregistrement direct/indirect, accesseurs `BufferSlice` lecture seule zéro-copie pour modules Slang inline (`import cynnl;` / `import cynnl_coopvec;`), intégration CMake par `find_package(CyNNL)` ou `add_subdirectory()` native (`CYNNL_PUBLIC_SLANG_DIR`) et sauvegarde `.cynnl` versionnée avec CRC32.

---

## Installation

Prévoyez un compilateur C++20, CMake 3.23+ et Ninja. Sous Windows, exécutez les presets dans un terminal développeur Visual Studio x64. La compilation CPU ne nécessite ni Vulkan ni Slang.

```sh
git clone https://github.com/MrMybal/CyNNL.git
cd CyNNL
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Le runtime Vulkan demande aussi un périphérique et un pilote Vulkan 1.3 avec les fonctionnalités de shaders du backend retenu. CMake récupère les versions fixées de Vulkan-Headers, volk et doctest ; il utilise un `slangc` installé ou télécharge Slang 2026.23. La première configuration nécessite normalement un accès réseau.

<details>
<summary>Compilation Vulkan et intégration CMake</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --test-dir build/vk-release --output-on-failure
```

Passez `-DCYNNL_SLANGC_PATH=/path/to/slangc` à la configuration pour choisir votre compilateur. `CYNNL_VK_DEVICE=AMD` ou `NVIDIA` filtre les périphériques des tests et benchmarks ; cette variable ne choisit pas le périphérique fourni par l’hôte à la bibliothèque.

Après `cmake --install`, utilisez le paquet avec `find_package(CyNNL 0.4 CONFIG REQUIRED)` et liez `cynnl::core` ou `cynnl::vk` ; `cynnl_add_slang_shader` permet de compiler vos propres kernels Slang avec les modules publics.

Pour intégrer plutôt les sources via `add_subdirectory`, liez simplement `cynnl::core` ou `cynnl::vk` (les tests et benchmarks passent automatiquement à `OFF` lorsque CyNNL est un sous-projet, et `CYNNL_PUBLIC_SLANG_DIR` est exposé en variable cache et propriété de cible) :

```cmake
add_subdirectory(external/CyNNL)
target_link_libraries(my_app PRIVATE cynnl::vk)
# Passer -I ${CYNNL_PUBLIC_SLANG_DIR} à slangc pour `import cynnl;` / `import cynnl_coopvec;`
```

Une librairie bâtie sur CyNNL utilise `cynnl_import()`, qui n'ajoute CyNNL qu'une fois même si plusieurs librairies d'une même compilation le demandent :

```cmake
include(${CYNNL_DIR}/cmake/ImportCyNNL.cmake) # find_package(CyNNL) l'inclut déjà
cynnl_import(FOR MaLibrairie VERSION 0.4.2 VULKAN ON)
```

Windows et Linux sont les cibles de CI. Les autres plateformes et constructeurs GPU doivent être validés sur le matériel réel. Consultez le [guide de compilation](Documentation/Documentation.html#/fr/quickstart/build).

</details>

## Benchmarks (v0.2.0 — Unfused vs Fused)

Mesurés via Vulkan Timestamp Queries (`cynnl-bench --v02`, médiane sur 7 exécutions, buffers `DEVICE_LOCAL`). Le chemin fusionné v0.2 évalue les encodages (`HashGrid3D`/`Grid2D` `half2` FP16 + encodages analytiques) et le MLP en un seul dispatch sans aucun aller-retour `encodedScratchBuf` en VRAM.

### NVIDIA GeForce RTX 3090 (`subgroup=32`, `CoopMat 16x16x16`, `CoopVec InferencingOptimal`)

| Charge | Échantillons | Backend | Unfused (ms) | Fused v0.2 (ms) | Gain | VRAM (Unfused → Fused) |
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

*Entraînement NRC online (`HG12+SH3+OB8 → 4×64`, RelativeL2 + Adam + EMA + synchro FP16 sparse) sur RTX 3090 :* **0.478 ms** / 1 pas (`16 384` échantillons, `GpuCoopMat`, **7.58×** vs `GpuFp16`), **0.778 ms** / 1 pas (`32 768` échantillons, **8.38×**).

### AMD Radeon(TM) Graphics (`subgroup=64` / Wave32 WMMA, `CoopMat 16x16x16`, `CoopVec=NO`)

| Charge | Échantillons | Backend | Unfused (ms) | Fused v0.2 (ms) | Gain | VRAM (Unfused → Fused) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 1.00M | `GpuCoopMat` | 449.898 | **198.055** | **2.27×** | 188 → 4.5 MB |
| NRC Ultra (`HG12+SH3+OB8 → 4×64`) | 3.68M (1440p) | `GpuCoopMat` | 1839.441 | **728.443** | **2.53×** | 679 → 4.5 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 1.00M | `GpuCoopMat` | 422.206 | **158.255** | **2.67×** | 187 → 3.6 MB |
| NRC Balanced (`HG10+SH3+OB8 → 3×64`) | 3.68M (1440p) | `GpuCoopMat` | 1351.651 | **587.084** | **2.30×** | 679 → 3.6 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 1.00M | `GpuCoopMat` | 88.228 | **33.279** | **2.65×** | 122 → 0.1 MB |
| NRC Lite (`TW6+SH2 → 2×32`) | 3.68M (1440p) | `GpuCoopMat` | 265.592 | **121.904** | **2.18×** | 450 → 0.1 MB |
| NTC 2D (`Grid2D 8L → 2×32`) | 3.68M (1440p) | `GpuCoopMat` | 372.510 | **135.583** | **2.75×** | 228 → 3.1 MB |
| NTC 2D (`Grid2D 8L → 3×64`) | 3.68M (1440p) | `GpuCoopMat` | 661.649 | **396.821** | **1.67×** | 228 → 3.3 MB |

*Entraînement NRC online (`HG12+SH3+OB8 → 4×64`, RelativeL2 + Adam + EMA) sur AMD Radeon :* `GpuCoopMat` atteint un gain de **12.07×** (`16 384` échantillons) à **23.14×** (`32 768` échantillons) par rapport à `GpuFp16`.

## Premier réseau CPU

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

Les entrées et les cibles sont des tableaux contigus de flottants regroupés par échantillon, dimensionnés avec `inputDim()` et `outputDim()`. Contrôlez `Result`/`Status` avant d’accéder à une valeur. Le [guide d’entraînement](Documentation/Documentation.html#/fr/training) explique le choix de la perte, de l’EMA et du QAT.

---

## Licence

CyNNL est sous [licence MIT](LICENSE). Conservez les notices tierces applicables lors de la distribution des dépendances ou du manuel généré.

| Bibliothèque · source | Licence · conditions | Utilisation / périmètre |
| --- | --- | --- |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Compilation des tests uniquement |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [Notices MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | En-têtes de la compilation Vulkan optionnelle |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Chargeur du runtime Vulkan optionnel |
| [Slang 2026.23](https://github.com/shader-slang/slang/releases/tag/v2026.23) | [MIT et notices des composants](https://github.com/shader-slang/slang/blob/v2026.23/LICENSE) | Compilateur de shaders à la compilation, inutile pour le CPU seul |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération documentaire et lecteur distribué |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Compilation, coloration et assemblage du manuel ; aucune dépendance du runtime C++ |

## Références

- [Manuel français — ouvrir le HTML téléchargé](Documentation/Documentation.html#/fr/overview)
- [Notes de version](VERSION.fr.md)
- [Dépôt des sources](https://github.com/MrMybal/CyNNL)
- [Suivi des problèmes](https://github.com/MrMybal/CyNNL/issues)
