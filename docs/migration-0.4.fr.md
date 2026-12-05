# Passer de CyNNL 0.3 à 0.4

[English](migration-0.4.md) · [Notes de version](../VERSION.fr.md) · [Manifeste de construction](BuildManifest.fr.md)

La 0.4 prépare CyNNL pour un moteur qui le compile lui-même et pilote le GPU (Cyngine et son
moteur de rendu Cyveyl). L'essentiel est additif. Ce guide liste ce qui peut casser une construction
0.3, puis les nouveaux appels qu'une intégration dans un moteur devrait adopter.

## 1. Ce qui peut casser une construction 0.3

### Les paramètres processeur vivent dans `cynnl::Vector<T>`

Les conteneurs de paramètres, d'EMA, de FP16 et d'optimiseur de `CpuNetwork` (`mlpMasterParams()`,
`mlpEmaParams()`, `encMasterParams()`, `mlpOptimStates()`… et `OptimizerState::m` / `v`) sont
désormais des `cynnl::Vector<T>` : un `std::vector<T, cynnl::HostAllocator<T>>` dont la mémoire
passe par l'allocateur de l'hôte (`<cynnl/core/host_allocator.hpp>`). L'accès aux éléments,
`size()`, `data()`, le parcours et la conversion en `std::span` ne changent pas. Ce qui ne compile
plus, c'est le mélange des deux types de vecteur :

```cpp
std::vector<float> w = net.mlpMasterParams();                 // 0.3
std::vector<float> w(net.mlpMasterParams().begin(),           // 0.4 : copie explicite
                     net.mlpMasterParams().end());
void use(std::span<const float> w);                           // ou prendre un span
```

### Les modules Slang publics prennent un stockage générique

Les fonctions de `cynnl_encodings`, `cynnl_mlp_inline`, `cynnl_inline_eval` et `cynnl_coopvec`
prennent chaque tampon en lecture par une interface : `ICynnlArray<T>` (ce que fournit
`StructuredBuffer<T>`) ou `ICynnlBytes` (ce que fournit `ByteAddressBuffer`). Les tampons liés
marchent comme avant, et les mêmes fonctions lisent aussi par adresse (`CynnlArrayAt<T>`,
`CynnlBytesAt`). Les paramètres de stockage viennent en dernier et sont déduits : les appels 0.3
compilent sans changement, y compris ceux qui donnent explicitement les arguments génériques
entiers (`cynnlCoopVecLinear<32, 64>(x, weights, ...)`).

`cynnlCoopVecLinear` lit sa matrice par deux méthodes du stockage (`cynnlMatMulAddOptimal`,
`cynnlMatMulAddRowMajor`) ; un type de l'hôte qui implémente `ICynnlCoopVecBytes` fournit les deux.

`CynnlCoopLayerMeta` passe de `cynnl_coopvec` à `cynnl_common` (`cynnl_coopvec` le réexporte) :
un `import cynnl_coopvec;` continue de le voir.

### Fonctionnalités du périphérique

`queryDeviceRequirements` demande aussi `shaderInt64` (avec `bufferDeviceAddress`, pour lire par
adresse) et `shaderStorageImageWriteWithoutFormat` (pour les sorties par image). Un hôte qui donne
sa propre `enabledFeatureChain` sans elles continue de marcher ; seules les fonctions qui en ont
besoin répondent `Unsupported` (`HardwareCapabilities::supportsInt64`,
`supportsStorageImageWriteWithoutFormat`).

### Construction

- `cmake/FetchDeps.cmake` disparaît : Vulkan-Headers 1.4.350, volk 1.4.350 et doctest sont dans
  `third_party/`, et la configuration ne télécharge rien. `CYNNL_USE_SYSTEM_VULKAN_HEADERS` et
  `CYNNL_USE_SYSTEM_VOLK` existent toujours ; `CYNNL_VULKAN_HEADERS_DIR`, `CYNNL_VOLK_DIR` et
  `CYNNL_DOCTEST_DIR` désignent d'autres copies, et des cibles `Vulkan::Headers` / `volk::volk`
  définies avant CyNNL sont utilisées telles quelles.
- Les programmes de calcul sont listés une seule fois dans `src/vk/programs.inc`.
  `CYNNL_EMBED_SPIRV=OFF` construit `cynnl_vk` sans SPIR-V embarqué : l'hôte donne alors les
  programmes à l'exécution.

### Comportement

- Sans exécuteur, le pool de fils processeur de CyNNL est libéré par `shutdownThreadPool()` ou par
  `setParallelExecutor()` ; avant la 0.4, il vivait jusqu'à la fin du processus.
- `executionBackendName(backend)` donne des noms stables (« fp16 », « coopvec »…) pour les journaux.

## 2. Ce qu'une intégration dans un moteur devrait adopter

| Besoin (fiche de passation de Cyngine) | API 0.4 |
|---|---|
| Rien qui bloque dans une image | Chaque transfert synchrone a une forme `record…` enregistrée dans la liste de commandes de l'hôte : `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordReinitialize`, `recordUploadMlpLayer`, `recordTrainStateReadback` + `decodeTrainState`, avec des zones de transit `StagingRange` que l'hôte possède et dimensionne d'après `uploadStagingBytes()` et ses semblables. |
| Aucun fil créé | `setParallelExecutor(&executeurDuMoteur)` (`<cynnl/core/executor.hpp>`) |
| Aucune compilation de shader à l'exécution | `SpirvLibrary::loadDirectory` / `add`, `ExternalVkContext::shaderSource` ; liste des programmes dans `spirvPrograms()` et dans [le manifeste de construction](BuildManifest.fr.md) |
| Mémoire | `setHostAllocator` + `hostMemoryStats()` (processeur : les conteneurs de `CpuNetwork` et l'objet `VkNetwork` ; les objets Vulkan passent par les fonctions d'allocation), `ExternalVkContext::allocationCallbacks`, `VkContext::deviceMemoryStats()`, `VkNetwork::allocatedDeviceMemoryBytes()` |
| Deux chemins à l'exécution | Choix sur ce que le périphérique a activé ; `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` forcent les chemins sans ; `activeInferBackend()` + `executionBackendName()` le disent |
| Une interface en ligne | `cynnlEvalInline(desc, networkId, net, in, out)` dans `cynnl_inline_eval` et `cynnl_inline_eval_coopvec`, avec `CynnlInlineBuffers` (tampons liés) ou `CynnlInlineAddresses` (adresses, `VkNetworkCreateInfo::deviceAddressBuffers` + `inlineInferAddresses`) |
| Entrées par images | `VkNetworkCreateInfo::imageInference` + `recordInferImages` (`ImageInput` / `ImageOutput`, échelle et décalage par canal) |
| Déterminisme | `setWeightsFrozen(true)` (inférence seule, rien ne change) et `recordReinitialize(cmd, staging, seed)` (un état connu) ; `deterministicReductions` pour un entraînement reproductible |
| Conventions | Écrites en tête de `<cynnl/vk/network.hpp>` : CyNNL n'a ni unité ni repère ; l'hôte ramène les centimètres dans le domaine de chaque encodage (ou par `ImageInput::scale` / `offset`) |

Un fichier de modèle écrit sur un chemin se charge sur l'autre : les fichiers `.cynnl` gardent les
poids FP32, et chaque chemin dérive ses propres formats (FP16, INT8, dispositions CoopMat et CoopVec)
à l'envoi des poids.
