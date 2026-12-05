# Manifeste de construction de CyNNL

Ce qu'un moteur qui compile lui-même les sources de CyNNL doit savoir (c'est le cas de Cyngine,
qui ne lit pas le CMake de CyNNL). Tenu à jour à chaque version ; celui-ci décrit **CyNNL 0.4.0**.

## Bibliothèques et sources

| Bibliothèque | Sources | Dépend de |
|---|---|---|
| `cynnl_core` | `src/core/*.cpp` (12 fichiers) | la bibliothèque standard C++20 seule |
| `cynnl_vk` | `src/vk/context.cpp`, `shader_source.cpp`, `buffer.cpp`, `profiler.cpp`, `compute_kernel.cpp`, `submit.cpp`, `staging.cpp`, `allocator.cpp`, `network_vk.cpp`, `inline_eval.cpp`, `gather_kernel.cpp` | `cynnl_core`, en-têtes Vulkan et volk |
| `cynnl_vk_headless` (outils et tests seulement) | `src/vk/headless_host.cpp` | `cynnl_vk` ; crée son propre `VkInstance` / `VkDevice` : à garder hors de la bibliothèque que le moteur livre |

Dossier d'inclusion : `include/`. Un fichier est produit par CMake et doit l'être par le moteur :
`include/cynnl/version.hpp` à partir de `include/cynnl/version.hpp.in` (`@PROJECT_VERSION_MAJOR@` = 0,
`@PROJECT_VERSION_MINOR@` = 4, `@PROJECT_VERSION_PATCH@` = 0, `@PROJECT_VERSION@` = `0.4.0`).

Tests : `tests/cpu/*.cpp` (`cynnl-tests-cpu`, 66 cas, sans GPU) et `tests/vulkan/*.cpp`
(`cynnl-tests-vulkan`, se saute sans périphérique Vulkan). Mesures : `bench/` (facultatif).

## 1. Fichiers compilés avec des options à eux

Aucun. Pas de noyau SIMD, pas de source C dans CyNNL lui-même, rien d'exclu selon la plateforme. Le
seul fichier C est tiers : `third_party/volk/volk.c` (compilé sans les avertissements de CyNNL).

## 2. Définitions

| Définition | Où | Valeur |
|---|---|---|
| `VK_NO_PROTOTYPES` | publique (utilisateurs de `cynnl_vk`) | toujours ; `cynnl/vk/context.hpp` la pose aussi avant d'inclure `volk.h` |
| `CYNNL_EMBEDDED_SPIRV` | `src/vk/shader_source.cpp` seulement | `0` (défaut si absente) : l'hôte donne les SPIR-V (`SpirvLibrary`, `ExternalVkContext::shaderSource`). `1` : le CMake de CyNNL embarque chaque programme (en-têtes `<nom>_spv.hpp` générés, inutiles au moteur) |
| `NOMINMAX`, `_CRT_SECURE_NO_WARNINGS` | Windows, sources de CyNNL | toujours (privées) |
| `CYNGINE_BUILD_<PALIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | posées par le moteur | CyNNL n'en lit aucune ; `assert` suit `NDEBUG` |

CyNNL n'a pas de macro de trace : `CYINSIGHTLIB_ENABLED` ne change rien. Aucun `#pragma warning`
(MSVC) ; la seule inclusion tierce d'un en-tête public (`volk.h`) est encadrée par
`#pragma clang diagnostic push` / `pop`.

## 3. Programmes de shader

Compilés à la construction par `slangc` 2026.23.1 ; rien n'est compilé à l'exécution. La liste est
dans `src/vk/programs.inc` (`cynnl::vk::spirvPrograms()` la donne à l'exécution). Chaque programme :

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <point d'entrée>
       -profile <profil> [-capability <c>]... [-D<définition>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/kernels -I shaders/public -o <nom>.spv
```

Chargement depuis un dossier avec `SpirvLibrary::loadDirectory(dossier, /*requireAll=*/true)`, ou
depuis la mémoire avec `SpirvLibrary::add` / `addBytes`, puis la bibliothèque est passée en
`ExternalVkContext::shaderSource`.

| SPIR-V | Source (`shaders/kernels/`) | Point d'entrée | Profil | Options |
|---|---|---|---|---|
| `indirect_dispatch.spv` | `indirect_dispatch.slang` | `mainBuildIndirectDispatch` | `spirv_1_5` | — |
| `encode_forward.spv` | `encode_kernels.slang` | `mainEncodeForward` | `spirv_1_5` | — |
| `encode_backward.spv` | `encode_backward.slang` | `mainEncodeBackward` | `spirv_1_5` | — |
| `encode_backward_atomicf32.spv` | `encode_backward.slang` | `mainEncodeBackward` | `spirv_1_6` | `-capability spvAtomicFloat32AddEXT` `-DCYNNL_USE_HW_FLOAT_ATOMIC=1` |
| `mlp_infer_fp16.spv` | `mlp_infer_kernels.slang` | `mainInferFp16` | `spirv_1_5` | — |
| `mlp_infer_dp4a.spv` | `mlp_infer_kernels.slang` | `mainInferDp4a` | `spirv_1_6` | `-capability sm_6_4` |
| `mlp_train_fwd_fp16.spv` | `mlp_train_fp16.slang` | `mainTrainForward` | `spirv_1_5` | — |
| `mlp_train_bwd_fp16.spv` | `mlp_train_fp16.slang` | `mainTrainBackward` | `spirv_1_5` | — |
| `mlp_train_bwd_dw_fp16.spv` | `mlp_train_fp16.slang` | `mainTrainBackwardDw` | `spirv_1_5` | — |
| `optim_adam_ema.spv` | `optim_adam_ema.slang` | `mainAdamEmaStep` | `spirv_1_5` | — |
| `optim_scan_nonfinite.spv` | `optim_scan_nonfinite.slang` | `mainScanNonFinite` | `spirv_1_5` | — |
| `qat_fake_quant.spv` | `qat_fake_quant.slang` | `mainFakeQuantWeights` | `spirv_1_5` | — |
| `optim_reduce_grads.spv` | `optim_ordered_reduce.slang` | `mainReduceGrads` | `spirv_1_5` | — |
| `optim_reduce_loss.spv` | `optim_ordered_reduce.slang` | `mainReduceLoss` | `spirv_1_5` | — |
| `optim_begin_step.spv` | `optim_begin_step.slang` | `mainBeginStep` | `spirv_1_5` | — |
| `quantize_int8.spv` | `quantize_int8.slang` | `mainQuantizeInt8` | `spirv_1_5` | — |
| `sync_coop_weights.spv` | `sync_coop_weights.slang` | `mainSyncCoopWeights` | `spirv_1_6` | — |
| `mlp_infer_coopmat.spv` | `mlp_coopmat.slang` | `mainInferCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-DCYNNL_COOP_MAX_W=128` |
| `mlp_infer_coopmat_w64.spv` | `mlp_coopmat.slang` | `mainInferCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-DCYNNL_COOP_MAX_W=64` |
| `mlp_train_fwd_coopmat.spv` | `mlp_coopmat.slang` | `mainTrainForwardCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-DCYNNL_COOP_MAX_W=128` |
| `mlp_train_fwd_coopmat_w64.spv` | `mlp_coopmat.slang` | `mainTrainForwardCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-DCYNNL_COOP_MAX_W=64` |
| `mlp_train_bwd_dx_coopmat.spv` | `mlp_coopmat.slang` | `mainTrainBackwardDxCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-capability spvGroupNonUniformArithmetic` `-DCYNNL_COOP_MAX_W=128` |
| `mlp_train_bwd_dx_coopmat_w64.spv` | `mlp_coopmat.slang` | `mainTrainBackwardDxCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-capability spvGroupNonUniformArithmetic` `-DCYNNL_COOP_MAX_W=64` |
| `mlp_train_bwd_dw_coopmat.spv` | `mlp_coopmat.slang` | `mainTrainBackwardDwCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` |
| `mlp_train_bwd_dw_coopmat_atomicf32.spv` | `mlp_coopmat.slang` | `mainTrainBackwardDwCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-capability spvAtomicFloat32AddEXT` `-DCYNNL_USE_HW_FLOAT_ATOMIC=1` |
| `mlp_infer_coopvec.spv` | `mlp_infer_coopvec.slang` | `mainInferCoopVec` | `spirv_1_6` | `-capability spvCooperativeVectorNV` |
| `mlp_infer_fused_fp16.spv` | `mlp_infer_fused_fp16.slang` | `mainInferFusedFp16` | `spirv_1_5` | — |
| `mlp_infer_fused_dp4a.spv` | `mlp_infer_fused_fp16.slang` | `mainInferFusedDp4a` | `spirv_1_6` | `-capability sm_6_4` |
| `mlp_infer_fused_coopmat.spv` | `mlp_infer_fused_coopmat.slang` | `mainInferFusedCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-DCYNNL_COOP_MAX_W=128` |
| `mlp_infer_fused_coopmat_w64.spv` | `mlp_infer_fused_coopmat.slang` | `mainInferFusedCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` `-DCYNNL_COOP_MAX_W=64` |
| `mlp_infer_fused_coopvec.spv` | `mlp_infer_fused_coopvec.slang` | `mainInferFusedCoopVec` | `spirv_1_6` | `-capability spvCooperativeVectorNV` `-DCYNNL_FUSED_MAX_W=128` |
| `mlp_infer_fused_coopvec_w64.spv` | `mlp_infer_fused_coopvec.slang` | `mainInferFusedCoopVec` | `spirv_1_6` | `-capability spvCooperativeVectorNV` `-DCYNNL_FUSED_MAX_W=64` |
| `gather_samples.spv` | `gather_samples.slang` | `mainGatherSamples` | `spirv_1_5` | — |
| `image_to_buffer.spv` | `image_to_buffer.slang` | `mainImagesToBuffer` | `spirv_1_5` | — |
| `buffer_to_image.spv` | `buffer_to_image.slang` | `mainBufferToImage` | `spirv_1_5` | — |

Deux programmes sont nouveaux en 0.4 (`image_to_buffer`, `buffer_to_image`, utilisés par
`VkNetwork::recordInferImages`). Un hôte qui ne pose jamais `VkNetworkCreateInfo::imageInference`
peut les omettre (`loadDirectory(dossier, false)`).

Les noyaux CoopVec (`mlp_infer_coopvec`, `mlp_infer_fused_coopvec*`) sont gros (environ 3 Mo de
SPIR-V chacun). Sans cache de pipelines, le pilote NVIDIA met environ 3 min 30 à compiler
`mlp_infer_coopvec` sur une RTX 3090 (mesuré sans cache du pilote, décembre 2026) ; avec le cache,
c'est immédiat. Donner à `VkNetworkCreateInfo::pipelineCache` (ou `ExternalVkContext::pipelineCache`)
un cache que le moteur garde d'une exécution à l'autre, et créer les réseaux CoopVec pendant le
chargement.

### Modules publics (importés par les shaders de l'hôte)

`shaders/public/` : `cynnl`, `cynnl_common`, `cynnl_encodings`, `cynnl_mlp_inline`,
`cynnl_inline_eval`, `cynnl_optim`, `cynnl_coopvec`, `cynnl_inline_eval_coopvec`. Ajouter le
dossier au `-I` de l'hôte. Ils compilent importés avec les options de Cyveyl
(`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`) ; ils ne déclarent aucune
liaison globale (chaque tampon est un paramètre, ou une adresse), les noms et les liaisons restent
ceux de l'hôte. `cynnl_coopvec` et `cynnl_inline_eval_coopvec` demandent
`-capability spvCooperativeVectorNV`. La variante `…_coopvec` a la même interface
(`cynnlEvalInline`) : un shader de l'hôte compilé deux fois, avec et sans `CYVEYL_COOPVEC=1`, ne
change pas d'autre chose (voir `tests/vulkan/shaders/inline_common_test.slang`).

## 4. Bibliothèques du système

| Plateforme | Bibliothèques |
|---|---|
| Windows | aucune (volk charge `vulkan-1.dll` à l'exécution) |
| Linux | `pthread` (`Threads::Threads`), `dl` (volk) |

## 5. Dépendances

Aucune autre bibliothèque Cy*. Code tiers, tout dans `third_party/` avec sa licence (voir
`third_party/README.md`) : Vulkan-Headers 1.4.350 et volk 1.4.350 (les copies de Cyveyl 2.3.0),
doctest 2.4.11 (tests seulement). La configuration ne télécharge rien
(`FETCHCONTENT_FULLY_DISCONNECTED=ON` fonctionne ; `CYNNL_FETCH_SLANG` ne télécharge jamais dans ce
mode).

## 6. Constructions regroupées (unity)

Supportées : `cynnl_core` et `cynnl_vk` se construisent avec `CMAKE_UNITY_BUILD=ON` (vérifié avec
Clang 23.1.7 sous Windows, palier Development). Aucune source n'a besoin de rester seule.

## Conditions du moteur (ce que le code respecte)

- **Fils** : avec un exécuteur (`cynnl::setParallelExecutor`, `cynnl/core/executor.hpp`), CyNNL ne
  crée aucun fil ; sans exécuteur, le chemin processeur démarre son propre pool au premier appel
  parallèle (`cynnl::shutdownThreadPool()` le libère). Le chemin GPU ne crée jamais de fil.
- **Mémoire** : rien n'est gardé après la destruction du dernier objet CyNNL (pas de singleton, pas
  de conteneur statique), une fois le pool par défaut arrêté ou un exécuteur installé. La mémoire
  processeur de longue durée (paramètres d'un CpuNetwork, moments de l'optimiseur, objet
  VkNetwork) passe par `cynnl::setHostAllocator` (`cynnl/core/host_allocator.hpp`), avec
  `hostMemoryStats()` ; mémoire GPU par réseau : `VkNetwork::allocatedDeviceMemoryBytes()`, par
  contexte : `VkContext::deviceMemoryStats()`.
- **Vulkan** : les en-têtes et le volk du moteur remplacent ceux de CyNNL (cibles `Vulkan::Headers`
  et `volk::volk`, ou les mêmes fichiers) ; `VK_NO_PROTOTYPES`. Vulkan 1.3 au minimum.
- **Ni soumission ni attente** dans le chemin de chaque image : chaque transfert synchrone a une
  forme `record…` (voir `cynnl/vk/network.hpp`).

## Vérifier une construction avec la chaîne du moteur

`python scripts/validate_cyngine.py` construit et teste les quatre paliers (Debug, Development,
Test, Shipping) avec Clang 23.1.7, CMake, Ninja et le fichier de chaîne du moteur, et ses options
(`CYNNL_CYNGINE_TIER` pose `CYNNL_CYNGINE_STRICT` : `/W4 /WX`, `/utf-8 /EHsc /Zi`,
`-ffp-contract=off -fno-fast-math`, `/MD`, `_ITERATOR_DEBUG_LEVEL=0`, code indépendant de la
position ; `-Wall -Wextra -Wpedantic -Werror`, `-fuse-ld=lld`, libstdc++ statique sous Linux).
`--wsl` fait de même sous Linux depuis Windows.
