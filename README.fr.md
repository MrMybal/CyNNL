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
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a></p>
      <p><sub>Distribution</sub><br>Compilation des sources</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNNL — Cy NeuralNetworkLibrary</h1>

CyNNL est une bibliothèque C++20, Slang et Vulkan destinée aux développeurs qui intègrent de petits réseaux neuronaux dans un moteur de rendu. Elle associe encodages graphiques différentiables, inférence et entraînement de petits MLP et backend CPU de référence multithread. Elle ne dépend ni de Python, ni de CUDA, ni d’un moteur particulier.

> **0.1.0 · Distribution des sources**
>
> Compilez les sources et validez le backend choisi sur votre matériel. Consultez les [notes de version et limites](VERSION.fr.md). Aucun statut stable, alpha ou bêta n’a été établi.

## Ce que vous pouvez construire

Entraînez et évaluez des réseaux compacts pour le cache de radiance neuronal, les matériaux neuronaux ou les représentations de textures. Utilisez le CPU pour les calculs sans affichage, enregistrez les calculs Vulkan dans les tampons de commandes de votre moteur, ou importez les modules Slang publics. CyNNL fournit les briques neuronales ; ces applications de rendu restent à intégrer dans le logiciel hôte.

Le [manuel bilingue](Documentation/Documentation.html#/fr/overview) couvre les exemples CPU, la durée de vie et la synchronisation Vulkan, la configuration, la sauvegarde et le [contexte des benchmarks](Documentation/Documentation.html#/fr/benchmarks). Clonez ou téléchargez le dépôt, puis ouvrez `Documentation/Documentation.html` dans un navigateur. La visionneuse de fichiers GitHub n’exécute pas ce lecteur HTML.

## Fonctionnalités

- **Huit encodages :** Identity, Frequency, TriangleWave, OneBlob, SphericalHarmonics, MultiResGrid2D, MultiResHashGrid3D et Composite, avec propagation avant et arrière.
- **Petits MLP :** 16, 32, 64 ou 128 neurones cachés, 1 à 6 couches cachées, huit activations et plusieurs réseaux de même topologie.
- **Référence CPU :** inférence FP32, FP16 émulé et INT8 émulé ; entraînement et vérifications numériques des gradients.
- **Backends Vulkan :** calcul FP16, inférence INT8 par produit scalaire, inférence/entraînement par matrices coopératives et inférence NVIDIA par vecteurs coopératifs. Le choix dépend du matériel et de la forme du réseau ; vérifiez le backend actif après création.
- **Entraînement :** cinq pertes, Adam ou SGD avec momentum, grilles entraînables, poids d’inférence EMA et entraînement conscient de la quantification.
- **Intégration :** contexte Vulkan sans possession du périphérique, enregistrement direct/indirect, modules Slang utilisables dans les shaders et sauvegarde `.cynnl` versionnée avec CRC32.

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

Pour intégrer les sources, définissez les options avant `add_subdirectory`, puis liez `cynnl::core` ou `cynnl::vk` :

```cmake
set(CYNNL_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNNL)
target_link_libraries(my_app PRIVATE cynnl::core)
```

Windows et Linux sont les cibles de CI. Les autres plateformes et constructeurs GPU doivent être validés sur le matériel réel. Consultez le [guide de compilation](Documentation/Documentation.html#/fr/quickstart/build).

</details>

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
