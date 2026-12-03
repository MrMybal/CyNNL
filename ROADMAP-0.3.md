# CyNNL 0.2 → 0.3 — Plan d'amélioration et de correction consolidé

Date : 2026-12-03. Sources fusionnées :

- l'audit interne de CyNNL 0.2.0 (CPU, sérialiseur/CMake, hôte Vulkan, shaders) ;
- les rapports des consommateurs **Cy3DGNE, CyNAC, CyNKP, CyNM, CyNPG, CyNRC, CyNTC** (le rapport CyNTC figurait deux fois, il n'est compté qu'une fois).

Légende des sources : `A` = audit interne, `3D` = Cy3DGNE, `AC` = CyNAC, `KP` = CyNKP, `NM` = CyNM, `PG` = CyNPG, `RC` = CyNRC, `TC` = CyNTC.

Contraintes communes à tous les rapports (non négociables) :

- **GPU** : Slang + Vulkan 1.3 uniquement, avec synchronization2. Pas de CUDA, Python, HLSL ou GLSL écrits à la main.
- **Device** : il reste à l'hôte. CyNNL n'en crée jamais dans la bibliothèque ; un hôte headless est autorisé seulement dans une cible séparée réservée aux outils et tests.
- **Extensions optionnelles** : CoopMat, CoopVec, DP4a, float atomics, push descriptor et full subgroups se dégradent proprement vers FP16 sans faire échouer `create()`.
- **CPU** : il reste la référence numérique, et toute nouvelle fonction GPU a son équivalent CPU avec un test de parité.
- **Compatibilité** : l'API v0.2 continue de compiler ; on ajoute plutôt que casser. Toute rupture est listée dans VERSION.md / VERSION.fr.md et dans le guide de migration.
- **Style** : `Status`/`Result`, pas d'exceptions qui traversent l'API, MIT, aucune nouvelle dépendance runtime.

---

## 0. Vérification des rapports dans le code

Chaque point a été relu dans le code. Plusieurs demandes sont déjà résolues ou décrites de façon inexacte.

| Demande | Verdict | Détail |
|---|---|---|
| RC-7 « `src/vk` utilise `${CMAKE_SOURCE_DIR}` » | **Déjà corrigé en 0.2** | Tout passe par `PROJECT_SOURCE_DIR` et `add_subdirectory` fonctionne en mode Vulkan. `ImportCyNNL.cmake` est obsolète côté CyNRC. Le vrai problème est NM-4 (voir B4). |
| NM-4 « `cynnl_add_slang_shader` inutilisable depuis un consommateur » | **Confirmé** | `cmake/SlangCompile.cmake:86-106` utilise `PROJECT_SOURCE_DIR`, qui désigne le projet *appelant* quand la fonction est appelée depuis un consommateur. Le namespace `cynnl::shaders` est codé en dur dans `EmbedSpv.cmake:25`. |
| KP-5 « CoopVec ne fournit que des briques » | **Inexact** | `cynnlMlpEvalCoopVec<HidN>` existe déjà (`cynnl_coopvec.slang:80`), mais il **a les mêmes défauts** : `numLayers==1` applique la couche 0 deux fois, `numLayers==0` lit `gLayers[0xFFFFFFFF]`, et la sortie est fixée à 16. À corriger dans CyNNL. |
| 3D-3 « ajouter `validateNetworkConfig` » | **Existe déjà** | Elle est appelée par `create` et `deserializeNetwork`, mais **trop faible** : pas de plafonds, enums non vérifiés, NaN accepté (voir S1). |
| NM-6 « la loss n'est lisible que par `readLastLoss` » | **Partiel** | `VkNetwork::lossBuffer()` expose déjà le slice. Il manque une copie enregistrable, un historique et le flag non fini. La loss est accumulée par CAS sur une seule adresse, donc de façon non déterministe (confirmé). |
| AC-6 « `mlpFloatParamsBuffer()` = taille exacte d'un réseau » | **Faux aujourd'hui** | Le slice couvre **tous** les réseaux (`network_vk.cpp:2174`). Il faut un accès par réseau. |
| TC-16 « dépendances sur `master` » | **Inexact** | doctest, Vulkan-Headers et volk sont épinglés par *tag* (pas par SHA). `slangc` est téléchargé **sans hash** : confirmé. |
| KP-11 « fuite à l'échec de `VkContext::create` » | **Pas dans CyNNL** | `create` ne fait que charger la table volk et n'alloue rien. La fuite du device est côté CyNKP. À documenter (« aucun état partiel »). |
| TC-7 « QAT différente CPU / shaders » | **Confirmé, et pire** | `VkNetwork` **ignore complètement `cfg.qat`** (aucune occurrence dans `network_vk.cpp`) : un entraînement GPU avec QAT activée se fait sans QAT, silencieusement. Le schéma CPU (échelle d'activation dynamique `maxAbs/127` par vecteur en entrée de couche, échelle par canal sur les poids) correspond à l'inférence DP4a (`cynnl_mlp_inline.slang:97`). **On garde ce schéma comme référence** ; celui des shaders consommateurs (4/127 fixe en sortie) n'est pas retenu. |
| PG-1 / RC-1 « step Adam/EMA même avec count=0 » | **Confirmé** | `++mlpStepCounts[networkId]` est exécuté côté CPU à l'enregistrement (`network_vk.cpp:1375,1418`) et `stepIndex` est passé en push constant. |
| 3D-6 « atomics float = CAS » | **Partiel** | `encode_backward` et `mlp_coopmat` utilisent déjà `InterlockedAdd` float s'il est disponible, mais la fonction publique `cynnlAtomicAddFloat` et `mlp_train_fp16` passent toujours par CAS. |
| NM « respecter `.clang-format` » | **Absent** | Le dépôt n'a pas de `.clang-format`. Il faut en ajouter un qui reflète le style actuel (B7). |
| TC-17 « job Vulkan Windows en CI » | **Limité** | Les runners GitHub n'ont pas de GPU. Lavapipe sous Windows n'est pas packagé : il faut un runner self-hosted (RTX 3090 / iGPU AMD). |

---

## 1. Décisions à valider avant d'implémenter

Ces choix ont un effet sur l'API ou bien les rapports se contredisent.

1. **Normalisation du gradient externe** (KP-4 contre PG-2) : KP veut que CyNNL applique `1/N`, PG veut aucune normalisation cachée. **Proposition** : un paramètre explicite `float gradScale` (le gradient est multiplié par `gradScale`, sans autre normalisation). Des helpers `gradScaleMean(N)` et `gradScaleMeanPerOutput(N, D)` reproduisent la convention L2 actuelle (`2/(N·D)` déjà inclus côté appelant).
2. **Descripteurs** : (a) sets internes écrits une seule fois à `create()` ; (b) `vkCmdPushDescriptorSetKHR` pour les buffers utilisateur si l'extension est activée ; (c) en repli, une `DescriptorArena` par frame en vol, avec `beginFrame(slot)` explicite et une erreur claire en cas d'épuisement. L'anneau implicite actuel est conservé seulement pour les appels v0.2 sans frame, **borné et documenté** (assert en Debug à l'épuisement).
3. **QAT** : le schéma CPU actuel devient la référence unique (voir §0). En attendant le kernel GPU, `VkNetwork::create` **refuse** `qat.enabled=true` avec `Unsupported`. C'est une rupture de comportement, mais la QAT GPU n'a jamais fonctionné.
4. **Allocateur mémoire** : un sous-allocateur maison par blocs (64 à 256 Mo), sans VMA.
5. **Réductions** : par défaut, atomiques matérielles (rapide) ; mode déterministe en deux passes sur option (`VkNetworkCreateInfo::deterministicReductions`).
6. **Validation plus stricte** : des configs autrefois acceptées sont désormais refusées (plafonds, `encodedDim ≤ 128`, enums). Ce sont toutes des configs qui corrompaient la mémoire ; rupture assumée et documentée.
7. **Version** : 0.3.0, avec un guide de migration par consommateur.

---

## 2. Plan par lots

Chaque lot donne une série de commits (un par point), en anglais, avec ses tests. Les lots **B (build)**, **C (CPU)** et **S (sérialiseur)** touchent des fichiers disjoints et peuvent avancer en parallèle de V.

### Lot T — Infrastructure de test (à faire en premier : elle conditionne la vérification de tout le reste)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| T1 | Le harness Vulkan active `VK_LAYER_KHRONOS_validation` et la synchronization validation. Tout message de niveau erreur fait échouer le test (callback `VK_EXT_debug_utils`). Les features nécessaires (`storageBuffer16BitAccess`, `shaderFloat16`…) sont activées, ce qui n'est pas le cas aujourd'hui. | A, AC, TC-17, 3D | `tests/vulkan/vk_test_harness.*` |
| T2 | Le harness sait créer un device avec des features **désactivées**, pour tester les replis (CoopMat off, CoopVec off, float atomics off, donc chemin CAS forcé). | 3D-1, TC-17 | idem |
| T3 | CI : build Debug, job ASan+UBSan (clang/Linux), job TSan, validation layers sur Lavapipe, `-Werror` / `/WX`. Actions épinglées par SHA. | A, NM, TC-17 | `.github/workflows/ci.yml` |
| T4 | Presets de test pour `cpu-debug` et `vk-release`, plus un preset `vk-debug`. | A | `CMakePresets.json` |

### Lot S — Sécurité, validation, sérialisation (P0)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| S1 | **`validateNetworkConfig` renforcée** : plages des enums (`LossType`, `OptimizerType`, `Activation`, `EncodingType`) ; `std::isfinite` sur tous les floats ; plages `beta1/beta2 ∈ [0,1)`, `epsilon>0`, `softplusBeta>0`, `ema.decay ∈ [0,1)`. Plafonds : `inputDim ≤ 64`, `encodedDim ≤ 128` (limite des shaders), résolution de grille ≤ 2¹⁶ en 2D et ≤ 2²¹ par axe en 3D, `perLevelScale` borné, `networkCount ≤ 4096`, budget total de paramètres ≤ 2³¹. Composite : `inputOffset + inputDim` calculé sans débordement. CoopMat : `align16(outputDim) ≤ stride`. Tous les calculs de taille en `uint64` avec un contrôle de débordement. | A, 3D-3, KP-1 | `src/core/config.cpp`, `include/cynnl/core/config.hpp` |
| S2 | **Sérialiseur durci** : `offset > size \|\| byteSize > size-offset`, `offset ≥ tableEnd`, alignement à 64, sections non chevauchantes, **tags dupliqués refusés**. `readVec` : `count > remaining()/sizeof(T)`. Tailles OPTM égales à `paramsPerNetwork` (et `v` vide en SGD). EPRM obligatoire quand `encParamsPerNetwork()>0`. `hdr.flags` croisé avec les sections présentes. `reserved` à zéro. Version mineure tolérée. `static_assert(std::endian::native == little)`. Plafond de taille de fichier dans `loadNetworkFromFile`. Les fichiers 0.2 valides restent lisibles. | A, KP-1, 3D-11, AC-11 | `src/core/serializer.cpp`, `serializer.hpp` |
| S3 | `save` refuse les combinaisons de flags impossibles à recharger. **Sauvegarde atomique** : `path.tmp`, puis `close()` vérifié, puis `rename`. | A, 3D-11 | idem |
| S4 | Tests : fichiers forgés (offset qui déborde, count énorme, section tronquée ou dupliquée, dimensions incohérentes, EPRM absent) plus un **fuzz** déterministe (octets aléatoires et troncatures, N itérations, sans plantage). | KP-1, AC-11, A | `tests/cpu/test_serializer.cpp`, nouveau `tests/cpu/test_fuzz_serializer.cpp` |
| S5 | **Variantes d'API vérifiées** côté CPU : `[[nodiscard]] Status tryInfer(...)`, `Status tryInferMultiNetwork(...)`, `Result<float> tryTrainStep(...)`. Elles vérifient `networkId`, les tailles des spans et la finitude de la loss et des gradients ; **aucune mise à jour** n'est faite si une valeur est non finie. Les anciennes fonctions gardent leur comportement, avec un assert en Debug. | KP-2, AC-4, A | `network.hpp/.cpp` |
| S6 | **Entrées NaN/Inf** : chaque encodage (CPU et Slang) remplace NaN par 0 et ±Inf par la borne, **avant** tout calcul d'index, avec la même règle CPU/GPU. Même chose dans `clampInt8`. Test de parité qui inclut NaN et ±Inf. | RC-3, A | `encoding_*.cpp`, `cynnl_encodings.slang`, `encode_kernels.slang`, fused kernels, `mlp.cpp` |
| S7 | `Result<T>` : attribut `[[nodiscard]]`, et `value()` sur une erreur fait un assert en Debug. Ajout de `StatusCode::DeviceError` qui porte le `VkResult`. | A, NM-10 | `types.hpp` |

### Lot V — Correction Vulkan (P0)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| V1 | **Features activées ∩ supportées** : `ExternalVkContext` gagne `const VkPhysicalDeviceFeatures2* enabledFeatures` (la chaîne passée à `vkCreateDevice`) et `std::span<const char* const> enabledExtensions`. Si ces champs sont absents, on suppose le comportement 0.2, avec un avertissement documenté. `HardwareCapabilities` gagne `supportsShaderFloat16`, `supportsStorage16Bit`, `supportsComputeFullSubgroups`, `requiredSubgroupSizeStagesCompute`, `supportsPushDescriptor`, `supportsBC`, `supportsASTC_LDR`, ainsi que `limits` (`maxComputeWorkGroupCount[3]`, `maxComputeWorkGroupInvocations`, `maxComputeSharedMemorySize`, `maxStorageBufferRange`, `minStorageBufferOffsetAlignment`, `maxMemoryAllocationCount`, `nonCoherentAtomSize`, `timestampValidBits`). `supportsFp16` n'est plus forcé à `true`. CoopMat exige l'accumulateur choisi ; les combinaisons de types CoopVec sont vérifiées. `bestInfer/TrainBackend` reposent sur l'intersection. | 3D-1, TC-2/3, NM-3, PG-10, A | `context.hpp/.cpp` |
| V2 | **`queryDeviceRequirements(VkPhysicalDevice, BackendSet)`** : extensions et chaîne de features *minimale*, avec le requis séparé de l'optionnel. L'hôte la chaîne dans `VkDeviceCreateInfo`. Liste minimale documentée par backend. | NM-3, KP-11, TC-2 | nouveau `include/cynnl/vk/device_requirements.hpp` |
| V3 | **Descripteurs sûrs** (décision §1.2) : sets internes statiques ; push descriptors ; `DescriptorArena` ; assert à l'épuisement de l'anneau implicite. Test : plus de 1000 `recordInfer` avec des buffers **distincts** dans un seul CB, toutes les sorties comparées au CPU. | A, AC-1, KP-10, NM-1, PG-8, RC-2 | `network_vk.cpp`, nouveau `include/cynnl/vk/descriptors.hpp` |
| V4 | **Dispatch au-delà de 65 535 groupes** : `cynnl::vk::dispatchLinear(ctx, cmd, count, groupSize)` replie en 2D/3D. Slang public `cynnlLinearIndex(uint3 gid, uint3 gtid, uint groupSize, uint groupsX)`. Tous les dispatchs internes sont migrés, y compris le builder indirect (`indirect_dispatch.slang`). Test : limite simulée en forçant `limits.maxComputeWorkGroupCount[0]` bas en mode test. | A, 3D-2, TC-3 | `network_vk.cpp`, tous les kernels, `cynnl_common.slang` |
| V5 | **Barrières** : barrière compute→transfer **avant** les `vkCmdFillBuffer` (remise à zéro déplacée dans le kernel Adam si possible) ; stage `CONVERT_COOPERATIVE_VECTOR_MATRIX_BIT_NV` autour de la conversion CoopVec ; barrière d'entrée dans `readLastLoss`, `downloadToCpu` et `uploadFromCpu` ; barrière en tête de chaque `record*` pour les scratch internes. Nouveaux helpers : `barrierComputeToHost`, `barrierTransferToHost`, `barrierComputeToTransferWrite`, variantes ciblées buffer+range, et suppression des barrières redondantes consécutives. | A, 3D-5, AC-5, KP-8, TC-4, PG-12 | `context.*`, `network_vk.cpp` |
| V6 | **Contrat de synchronisation** documenté pour chaque `record*` (stages et accès supposés en entrée, garantis en sortie) + paramètre optionnel `SyncScope{emitEntryBarrier, emitExitBarrier, srcStage, srcAccess, dstStage, dstAccess}`. | 3D-5, AC-5, PG-12 | `include/cynnl/vk/network.hpp` |
| V7 | **Compteur de pas sur GPU** : buffer `stepCounts` incrémenté par le kernel **seulement si `count>0`**. Adam, EMA, sync FP16/CoopVec et quantize sortent immédiatement si count=0 ; en mode direct, `recordTrainStep(sampleCount=0)` est un no-op. Ajout de `readStepCount`. Corrige aussi le rejeu d'un CB enregistré une fois. Test : 10 pas à 0 échantillon, état identique au bit près. | A, PG-1, RC-1 | `network_vk.cpp`, `optim_adam_ema.slang`, `sync_coop_weights.slang` |
| V8 | **Non-finis sur GPU** : flag et compteur atomique des non-finis par pas (slice exposé) ; option `skipStepOnNonFinite` (Adam et EMA sautés) ; loss scale dynamique dans un buffer GPU, avec la même règle que le CPU. | A, AC-4, PG-4, NM-6, TC-6 | `optim_adam_ema.slang`, kernels de loss, `network_vk.cpp` |
| V9 | **Contrats hôte/shader** : `outputDim > hiddenWidth` en CoopMat (stride = `max(paddedIn, hidden, align16(out))`, `useW64` exige `align16(out) ≤ 64`) ; plafond indirect CoopMat = `cappedMax`, séparé du stride ; `paramOffset` des slices aligné sur 8 en CPU **et** GPU (avec garde scalaire si l'offset est impair, pour les vieux fichiers) ; `encodedDim > 128` refusé (S1) avec garde `min()` côté shader ; troncatures 32 bits (`paramOffset`, `paramCount`) contrôlées. | A | `mlp_coopmat.slang`, `mlp_infer_fused_*.slang`, `cynnl_encodings.slang`, `network_vk.cpp` |
| V10 | **CoopMat** : accumulateur fp32 si `coopMatSupportsFp32Accum`, fp16 seulement si `Fp16Accum` est vérifié ; sortie stockée en fp32 (loss sans arrondi fp16, plus d'`inf` à 65504) ; `REQUIRE_FULL_SUBGROUPS` seulement si la feature est activée ; un pipeline optionnel qui échoue désactive ce backend sans faire échouer `create()`. | A, 3D-8, PG-4 | `mlp_coopmat.slang`, `mlp_infer_fused_coopmat.slang`, `network_vk.cpp` |
| V11 | **Robustesse de l'API** : `networkId` validé partout ; `recordInfer` non fusionné borné par la capacité du scratch ; variantes `[[nodiscard]] Status tryRecord*()` et `validateInfer/validateTrainStep() const` (slices non nuls, tailles, alignement `minStorageBufferOffsetAlignment`, chevauchements, `sampleCount ≤ max*BatchSize`, range ≤ `maxStorageBufferRange`). Si la validation échoue, rien n'est enregistré. | A, AC-3, KP-2 | `network.hpp`, `network_vk.cpp` |
| V12 | **Durée de vie** : `VkContext` est conservé par les objets via un `shared_ptr` interne, au lieu d'un `const VkContext*` qui pend après un move. État vide sûr après un move (`valid()`, no-op ou erreur au lieu de déréférencer un `impl_` nul). Moments Adam mis à zéro à `create()`. Tous les `VkResult` sont propagés (`vkWaitForFences`, begin/end, map, submit), avec `DeviceError`. | A, TC-1, TC-14, KP-P3 | `buffer.*`, `context.*`, `network_vk.cpp`, `profiler.*` |
| V13 | **Destruction différée** non propriétaire : `ctx.retire(std::move(resource), RetireToken)` / `ctx.collectGarbage(completedToken)`, avec un token = frame index ou une valeur de timeline semaphore. | 3D-4 | nouveau `include/cynnl/vk/retire.hpp` |
| V14 | **Profiler** : masquage avec `timestampValidBits`, bornes `maxQueries_` vérifiées. | A, TC-5 | `profiler.cpp` |

### Lot I — API d'intégration (P1)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| I1 | **Entraînement depuis un gradient externe**. CPU : `Result<float> trainStepFromOutputGrad(inputs, dLdOut, N, networkId, gradScale, lossForLogging)`. GPU : `recordTrainForward(cmd, frame, in, count\|countBuf, maxSamples)`, `trainOutputsBuffer()` (FP32 compact `[n][outputDim]`), `recordTrainBackward(cmd, frame, dLdOut, count\|countBuf, maxSamples, gradScale)` (rétropropagation + Adam + EMA + sync), plus le raccourci `recordTrainStepFromOutputGrad(...)` et ses variantes indirectes. Ajout de `LossType::External`. Tests : `dLdOut = 2(y−t)` avec `gradScale = 1/(N·D)` donne le même résultat que L2, en FP16 et en CoopMat, plus la parité CPU↔GPU. | KP-4, PG-2/3 | `network.*`, `network_vk.cpp`, `mlp_train_fp16.slang`, `mlp_coopmat.slang` |
| I2 | **Encodage indirect** : les lignes au-delà de `count` ne sont jamais lues, inutile de les remettre à zéro. Paramètre `countBase` / offset dans le buffer de comptage (format documenté : `uint32` aligné sur 4). | PG-3, NM-7 | `encode_kernels.slang`, `indirect_dispatch.slang` |
| I3 | **Workspace par frame** : `VkNetworkFrame` (scratch, accumulateur de loss, état des descripteurs). Surcharges `recordInfer/recordTrainStep(cmd, frame, …)` ; les surcharges actuelles utilisent un frame interne par défaut. Contrat : deux frames peuvent être en vol en même temps, et les mises à jour de poids sont sérialisées par l'appelant. Test : 3 frames en vol sans aucune erreur de validation. | AC-2, NM-6 | `network.hpp`, `network_vk.cpp` |
| I4 | **Plusieurs pas dans un CB** : K pas consécutifs dans un même command buffer, avec des entrées distinctes. Exemple et bench : 400 pas, soumission tous les 16 pas, loss identique à la version synchrone. | NM-6 | test + bench |
| I5 | **Lecture de loss asynchrone** : `recordLossReadback(cmd, frame, BufferSlice dst)` + historique de pertes optionnel. Loss accumulée de façon déterministe (voir N3). | AC-6, NM-6, KP-12 | `network_vk.cpp` |
| I6 | **Contrat d'inférence inline** : `InlineEvalDesc inlineEvalDesc(bool useEma)` (bloc POD std430 de taille fixe, avec `static_assert`) contenant dimensions, `sliceCount`, `numLayers`, `paddedEncDim`, `hiddenWidth`, layout CoopVec actif et paramètres d'activation, plus des offsets par couche ; exposé par `inlineDescBuffer(useEma)` et `inlineInferBindings(useEma)` (liste ordonnée de slices). Côté Slang : `cynnlEvalInlineFp16(desc, …)` et `cynnlEvalInlineCoopVec(desc, …)`. Garantie documentée que les buffers sont à jour à la fin de chaque `recordTrainStep*`, avec la barrière à poser. Test de parité batch↔inline avec une tolérance documentée. Exemple « client inline ». | 3D-3, AC-8, PG-6, RC-5, KP-5 | `cynnl_mlp_inline.slang`, `cynnl_coopvec.slang`, `network.*` |
| I7 | **Corriger `cynnlMlpEvalCoopVec`** : `numLayers==1` (entrée → sortie directe), `numLayers==0` rejeté ; génériques `<InN, HidN, OutN>` avec `OutN ∈ {16,32,48,64}` et contraintes à la compilation. CoopVec (fusionné et inline) jusqu'à 64 sorties. | KP-5, PG-5 | `cynnl_coopvec.slang`, `mlp_infer_fused_coopvec.slang`, `network_vk.cpp` |
| I8 | **`queryInlineCompatibility(const NetworkConfig&)`** et `supportsInlineBackend(backend, caps)` : compatibilité par chemin (FP16 / DP4a / CoopVec optimal), avec la raison en cas de refus. | 3D-3, KP-5 | `network.hpp` |
| I9 | **`VkNetwork::queryRequirements(ctx, createInfo)`** → backends retenus, taille max de batch par chunk, octets de scratch par échantillon, besoins en descripteurs. `recordInferChunked` / découpage automatique dans `recordInfer*` quand `maxSamples > maxInferBatchSize` ou que la plage dépasse `maxStorageBufferRange` (mode indirect compris, avec compteur décalé par chunk). | KP-6, RC-8, NM-7 | `network.*` |
| I10 | **Transferts sans blocage** : `recordUploadFromCpu(cmd, staging, cpu)`, `recordWeightsReadback(cmd, staging, WeightSet{Master\|Ema})`, `applyWeightsReadback(hostData, CpuNetwork&, WeightSet)` (vérifie la compatibilité puis appelle `syncDerivedWeights()`), `weightsReadbackBytes(WeightSet)`. `uploadFromCpu` et `downloadToCpu` en **une seule soumission**, sans oublier les moments ni le step. Accès par réseau : `mlpFloatParamsBuffer(net, useEma)`, avec la taille exacte documentée. | AC-6, RC-6, A | `network.*`, `network_vk.cpp` |
| I11 | **Compatibilité** : `Status checkCompatible(const NetworkConfig&, const NetworkConfig&)` (topologie, nombre de paramètres, activations, EMA), utilisée par `uploadFromCpu` et `applyWeightsReadback`. | AC-7, A | `config.*` |
| I12 | **Initialisation et réinitialisation GPU** : `MlpConfig::outputLayerInitScale` (défaut 1.0, identique CPU/GPU) ; `VkNetwork::recordReinitialize(cmd, seed)` (poids, moments, EMA et compteurs ; init par RNG identique au CPU) ; `uploadMlpParams(queue, pool, layer, weights, bias, updateEma)`. | RC-4, PG-7 | `config.hpp`, `network_vk.cpp`, nouveau kernel `init_params.slang` |
| I13 | **Échantillonnage dans un réservoir** : `recordTrainStepGather(cmd, poolIn, poolTargets, poolCountBuf, maxPool, batchSize, seed, sequentialIfFits)` + `CpuNetwork::trainStepGather` avec le même tirage (PCG déterministe). | RC-9 | `network.*`, nouveau kernel |
| I14 | **Épilogue fusionné** : interface Slang `ICynnlEpilogue` (générique) dans le kernel fusionné ; sinon, documenter le motif équivalent avec les modules inline. | NM-8 | `mlp_infer_fused_*.slang` |
| I15 | **Utilitaires publics** : `cynnl::vk::ComputeKernel` (SPIR-V → layout « N storage buffers + push constants S » → pipeline → bind par push descriptors ou arena → `dispatchLinear`), `VkPipelineCache` optionnel dans `ExternalVkContext` / `VkNetworkCreateInfo`. | KP-10, NM-9, PG-9/11, RC-2 | nouveau `include/cynnl/vk/compute_kernel.hpp` |
| I16 | **Soumission et mémoire** : `SubmitContext` (anneau de CB et de fences, `submitAsync` → ticket, `wait(ticket)`) ; `StagingRing` ; `submitOneShot` reste disponible mais repose dessus ; sous-allocateur par blocs (alignements, `bufferImageGranularity`) utilisé par `GpuBuffer` sans changer son API. | 3D-9, KP-9, TC-12/13, RC-6 | `buffer.*`, nouveaux `submit.hpp`, `allocator.hpp` |
| I17 | **Tolérances de parité** publiques par backend (`cynnl::parityTolerance(ExecutionBackend)`). En-tête partagé C++/Slang (`cynnl_shared.h`, macros) avec `static_assert(sizeof/offsetof)` sur `CynnlLayerDesc`, `CynnlCoopLayerMeta`, slices, push constants. Utilisé en interne pour montrer l'exemple. | KP-P3, RC | nouveau `include/cynnl/shared/cynnl_shared.h` |

### Lot N — Parité numérique CPU ↔ GPU (P1)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| N1 | **Adam GPU public** (module Slang `cynnl_optim.slang`), identique au CPU : correction de biais, epsilon hors racine, pas sauté si non fini (via le flag V8), décroissance découplée avec masque. Le chemin `untouched` reste aligné avec le CPU (décroissance de `v`). Test paramètre par paramètre. *Note : le CPU documente une décroissance découplée, mais SGD la couple (`optimizer.cpp:56`) ; à corriger ou documenter.* | TC-6, A | `optim_adam_ema.slang`, `optimizer.cpp` |
| N2 | **QAT unique** (décision §1.3) : module public `cynnlFakeQuant*` (forward + backward STE), implémentation GPU dans les kernels d'entraînement, identique à `Int8Dp4aEmulated` et à `cynnlMlpEvalDp4a`. Test de parité forward et backward. | TC-7, A | `mlp_train_fp16.slang`, `mlp_coopmat.slang`, `mlp.cpp`, nouveau `cynnl_qat.slang` |
| N3 | **Réductions** : `cynnlWaveReduceAdd`, `cynnlWorkgroupReduceSum` (WaveActiveSum + groupshared) et réduction déterministe en deux passes (partiels par groupe, puis passe ordonnée). `cynnlAtomicAddFloat` passe à l'atomique matériel s'il est activé (variante de shader). Loss et gradients MLP en mode déterministe sur option. Test : deux exécutions bit-exactes. | 3D-6, TC-11, KP-12, A | `cynnl_common.slang`, nouveau `cynnl_reduce.slang`, kernels |
| N4 | **Arrondis** : arrondi INT8 identique CPU/GPU (`sign(v)*floor(abs(v)+0.5)`) ; Frequency avec réduction d'argument exacte (`frac(x·2^k)`) sur CPU et GPU ; Frequency limitée à environ 16 octaves. | A | `cynnl_common.slang`, `encoding_analytic.cpp`, encodings Slang |
| N5 | **`grad_check`** : `failed = absErr > absTol + relTol·max(|a|,|n|)` (aujourd'hui `absTol` est sans effet). Ajouter les gradient-checks manquants : QAT, ReLU / LeakyReLU / HardSwish, bornes 0/1, multi-réseaux. | A | `grad_check.cpp`, `tests/cpu/*` |
| N6 | **Largeurs cachées** multiples de 16 jusqu'à 128 (ex. 48) : CPU, FP16 et CoopVec ; CoopMat limité aux largeurs qu'il supporte, avec repli FP16. Si un chemin ne peut pas suivre, le documenter précisément. | TC-8 | `config.cpp`, kernels |

### Lot C — CPU de référence (P2)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| C1 | **Pool de threads persistant** (paresseux, taille configurable, partitionnement déterministe conservé, exceptions propagées) derrière la même signature `parallelFor`, plus `parallelReduce`. Mode atomique et mode par worker déduits du nombre réel de workers, et non plus d'un seuil codé en dur. | A, 3D-10, TC-9 | `types.hpp`, nouveau `src/core/thread_pool.cpp` |
| C2 | **`infer` réentrant et sans allocation** : `CpuInferWorkspace` (dimensionné par `maxBatch`), `infer(inputs, outputs, n, workspace, useEma)`, idem pour `inferMultiNetwork` (échantillons regroupés par `networkId`). La version sans workspace est documentée non réentrante. Tests : stress à 8 threads identique au mono-thread ; compteur d'allocations (opérateur `new` remplacé). | A, KP-3, NM-2, AC-10 | `network.*`, `mlp.cpp`, `encoding_*.cpp` |
| C3 | **Forward par chunks / streaming** (pas d'allocation de `N×inputDim`). | TC-10 | `mlp.*`, `network.*` |
| C4 | **`trainStep` ciblé** : remise à zéro et `syncDerivedWeights` seulement pour le réseau entraîné, ou de façon paresseuse via un flag dirty. Loss scale commun encodage + MLP (bug d'écrasement corrigé). | A | `network.cpp` |
| C5 | **Gradients de grille** : buffers par thread et réduction ordonnée (déterministe) au lieu de CAS ; `std::atomic_ref<float>` là où l'atomique reste nécessaire. Poids FP16 pré-arrondis une seule fois ; plus de re-quantification INT8 par appel ; scratch Composite réutilisé. | A | `encoding_grid.cpp`, `mlp.cpp` |
| C6 | Test du multithread : gradients à N=4096 égaux à la somme des sous-lots de moins de 1024 échantillons. | A | `tests/cpu` |

### Lot P — Performance GPU (P2)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| P1 | MLP inline spécialisé à la compilation (`<let W : int>` 16/32/64/128, boucles déroulées), la version dynamique restant en repli. Test de parité spécialisé vs dynamique. | 3D-7, A | `cynnl_mlp_inline.slang` |
| P2 | `mainTrainBackward` FP16 : 64 à 256 échantillons par groupe avec accumulation en registres, ou passe dW de type split-K. Fin des 150 M CAS. | A | `mlp_train_fp16.slang` |
| P3 | Groupshared CoopMat : décalage de +8 halves pour éviter les conflits de banques (en respectant le budget de mémoire partagée). | A | `mlp_coopmat.slang`, `mlp_infer_fused_coopmat.slang` |
| P4 | Métadonnées (layers, gridLevels, slices, weightMask) en `DEVICE_LOCAL` via staging. | A | `network_vk.cpp` |
| P5 | Builder indirect en un seul dispatch ; remise à zéro des gradients fusionnée dans Adam (supprime les fills de 60 Mo). | A | `indirect_dispatch.slang`, `optim_adam_ema.slang` |
| P6 | `sEnc[64][130]` (16 640 o) ramené sous 16 Ko, la limite minimale de Vulkan. | A | `mlp_infer_fused_coopvec.slang` |

### Lot B — Build et distribution (P1, indépendant)

| ID | Travail | Sources | Fichiers |
|---|---|---|---|
| B1 | `cmake_minimum_required(3.23)`, `PROJECT_IS_TOP_LEVEL`, `target_compile_features(... PUBLIC cxx_std_20)`, `/MP` réservé aux générateurs Visual Studio, aucune option privée qui fuit en PUBLIC. | A, NM-5 | `CMakeLists.txt` |
| B2 | `slangc` : version épinglée, `file(DOWNLOAD … EXPECTED_HASH SHA256)` par plateforme, puis `file(ARCHIVE_EXTRACT)` (remplace `FetchContent_Populate`, CMP0169). Chemin et version exposés en variables de cache. Dépendances épinglées par SHA. | A, NM-4, TC-16 | `cmake/SlangCompile.cmake`, `FetchDeps.cmake` |
| B3 | **`cynnl_add_slang_shader` réutilisable** : chemins via `CMAKE_CURRENT_FUNCTION_LIST_DIR` ; le répertoire public de CyNNL toujours ajouté ; arguments `INCLUDE_DIRS`, `DEFINES`, `NAMESPACE`, `SYMBOL`, `PROFILE` ; `slangc -depfile` + `DEPFILE` (Ninja/Makefiles), sinon `DEPENDS` explicite sur tous les modules publics ; embarquement du SPIR-V. | KP-7, NM-4, PG-13, TC-16 | `cmake/SlangCompile.cmake`, `EmbedSpv.cmake` |
| B4 | `CYNNL_PUBLIC_SLANG_DEPS` exporté (propriété de cible + `PARENT_SCOPE`) ; propriété `CYNNL_PUBLIC_SLANG_DIR` conservée ; profil SPIR-V et capabilities requis par les modules publics documentés (corrige `E41012 profile implicitly upgraded`). | KP-7, NM-4 | `src/vk/CMakeLists.txt` |
| B5 | `install(TARGETS/EXPORT)` + `CyNNLConfig.cmake` + `ConfigVersion` (`find_package(CyNNL 0.3)`) ; cibles `cynnl::core` et `cynnl::vk` ; dépendances volk / Vulkan::Headers sans collision ; modules Slang et helpers CMake installés ; génération de `cynnl/version.hpp`. | A, NM-5, PG-13, RC-7, TC-15 | `CMakeLists.txt`, nouveau `cmake/CyNNLConfig.cmake.in` |
| B6 | Cible séparée `cynnl::vk_headless` (`HeadlessHost` : instance, device minimal via V2, queue compute, pool, filtre `CYNNL_VK_DEVICE`), réservée aux outils et tests ; le harness actuel migre dessus. | NM-3 | nouveau `src/vk_headless/` |
| B7 | `.clang-format` qui reflète le style actuel. | NM | racine |

### Lot D — Documentation et version (fin de chaque lot)

- VERSION.md / VERSION.fr.md 0.3.0, CHANGELOG (API ajoutées, ruptures, migration), README EN/FR, manuel CyDoc régénéré (la CI vérifie `git diff Documentation`).
- Documentation : contrats de thread et de synchronisation dans les en-têtes, format little-endian du `.cynnl`, `serializeNetwork`/`deserializeNetwork` présentés comme voie recommandée, limite de taille des batchs et des dispatchs.
- **Guide de migration par consommateur** (§4).

---

## 3. Ordre d'exécution recommandé

1. **T1–T2** (validation layers et features désactivables) : sans eux, les corrections V ne sont pas vérifiables.
2. **S1, S2, S3, S4, S7** et **V9** : ferment toutes les corruptions mémoire.
3. **V1, V2, V3, V4, V5, V7, V11, V12** : correction Vulkan (une base sûre pour les frames multiples).
4. **B1 à B5** en parallèle des étapes 2-3 (fichiers disjoints).
5. **C1, C2** en parallèle (fichiers CPU disjoints de V).
6. **V6, V8, V10, V13, I3, I1, I2, I5, I10, I11** : API d'intégration la plus demandée.
7. **I6 à I9, I15, I16, N1 à N5**.
8. **P*, C3 à C6, I12 à I14, N6, B6, B7** : performance et confort ; certains peuvent glisser en 0.3.x.
9. **D** à chaque étape, plus les benchmarks avant/après (RTX 3090 + iGPU AMD) pour N3, P1, P2 et I16.

Pistes parallélisables (sessions séparées possibles) : **S** (`src/core/serializer*`, `config*`), **B** (`cmake/`, `CMakeLists.txt`), **C** (`types.hpp`, `src/core/*` hors serializer), **V/I/N/P** (`src/vk`, `shaders`) en série sur un seul flux.

---

## 4. Ce que chaque consommateur pourra supprimer ou adopter (résumé)

| Consommateur | À adopter en 0.3 |
|---|---|
| **Cy3DGNE** | `enabledFeatures` dans `ExternalVkContext`, `dispatchLinear`/`cynnlLinearIndex`, `queryInlineCompatibility`, `retire`/`collectGarbage` pour le hot-swap, MLP inline spécialisé. |
| **CyNAC** | Push descriptors / `DescriptorArena` au lieu du pool maison, `VkNetworkFrame`, `recordWeightsReadback`/`applyWeightsReadback` au lieu du staging EMA maison, `checkCompatible` au lieu du réseau témoin, `serializeNetwork` au lieu des fichiers temporaires, `inlineInferBindings` + `cynnlEvalInline*`. |
| **CyNKP** | `trainStepFromOutputGrad`/`recordTrainStepFromOutputGrad` (fin des pseudo-cibles et du clip ±10), `cynnlMlpEvalCoopVec` corrigé (suppression de la boucle maison), `queryRequirements` + chunking (fin de la plage de 1,46 Go), `cynnl_add_slang_shader` (suppression de son SlangCompile), `SubmitContext`/`StagingRing` + sous-allocateur, `ComputeKernel`. |
| **CyNM** | `queryDeviceRequirements` (plus d'activation de toutes les features), `cynnl_add_slang_shader` avec `NAMESPACE`, `find_package(CyNNL)`, `recordLossReadback` + K pas par CB, `countBase`, `ComputeKernel`, `StatusCode::DeviceError`. |
| **CyNPG** | `recordTrainForward`/`trainOutputsBuffer`/`recordTrainBackward` (fin de la copie des kernels et des push constants internes), pas d'Adam sur lot vide, CoopVec jusqu'à 64 sorties, `inlineDescBuffer` + `cynnlEvalInlineFp16`, `uploadMlpParams`, `version.hpp`, `VkPipelineCache`. |
| **CyNRC** | `ImportCyNNL.cmake` remplacé par `add_subdirectory` (déjà possible en 0.2) ou `find_package`, `readStepCount` + compteur GPU, `outputLayerInitScale` + `recordReinitialize`, `inlineEvalDesc`, découpage indirect automatique, `recordTrainStepGather` (suppression de `prepare_train_batch`), `ComputeKernel` (suppression de leur anneau). |
| **CyNTC** | Module Adam public (suppression de `cyntc_adam.slang`), QAT `cynnlFakeQuant*` (schéma CPU/DP4a), pool de threads + `parallelReduce`, forward par chunks, sous-allocateur et `SubmitContext`, `find_package(CyNNL)` (fin de l'`execute_process`), features BC/ASTC dans les caps, largeur 48 (si N6 aboutit). |

---

## 5. Ruptures annoncées pour 0.3.0

1. **Validation plus stricte** : configs invalides refusées (plafonds, enums, `encodedDim ≤ 128`, NaN). Elles corrompaient la mémoire en 0.2.
2. **`VkNetwork::create` refuse `qat.enabled`** tant que N2 n'est pas livré : la QAT GPU était ignorée en silence.
3. **`save` refuse** `SaveFlags` sans W32M ni W16I ; **`load` refuse** l'absence d'EPRM quand l'encodage a des paramètres.
4. **Alignement des `paramOffset` de slices** sur 8 : le layout GPU change. Les fichiers `.cynnl` restent lisibles, car l'offset est recalculé au chargement.
5. **`HardwareCapabilities`** : avec `enabledFeatures` fourni, des backends peuvent être désactivés ; sans lui, comportement 0.2.
6. **`recordTrainStep*`** : le pas d'optimiseur n'avance plus quand le lot est vide (correction de comportement).
