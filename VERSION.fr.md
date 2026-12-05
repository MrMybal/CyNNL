# CyNNL 0.4.0

[English](VERSION.md) · [README](README.fr.md) · [Guide de migration](docs/migration-0.4.fr.md) · [Manifeste de construction](docs/BuildManifest.fr.md)

Cet état des sources utilise la version **0.4.0** déclarée par CMake et exposée par l’en-tête généré `<cynnl/version.hpp>` (`CYNNL_VERSION`, `cynnl::kVersionString`). Il n’établit aucun statut stable, alpha ou bêta ni aucune release binaire. CyDoc **0.2.0** est une dépendance documentaire distincte.

La 0.4.0 prépare CyNNL pour un moteur qui compile ses sources et possède le GPU : Cyngine et son moteur de rendu Cyveyl 2.3.0 (fiche de passation « Bibliothèques neuronales »). La plupart des changements sont additifs ; ce qui peut casser une construction 0.3 est listé dans [Ruptures](#ruptures) et dans le [guide de migration](docs/migration-0.4.fr.md). Les notes des versions précédentes sont dans l’historique git.

## Nouveautés de la 0.4.0

### Rien qui bloque dans une image

- Chaque transfert synchrone a une forme `record…` enregistrée dans la liste de commandes de l’hôte, avec une zone de transit que l’hôte possède (`StagingRange`) : `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordReinitialize`, `recordUploadMlpLayer`, `recordTrainStateReadback` + `decodeTrainState`. Les formes synchrones reposent sur le même code et donnent les mêmes bits.
- Poids gelés : `setWeightsFrozen(true)` fait que chaque appel d’entraînement n’enregistre rien (les sorties de la passe avant restent écrites), pour des images reproductibles ; `recordReinitialize(cmd, staging, seed)` ramène à un état connu.

### Le moteur possède les fils, la mémoire et les shaders

- `IParallelExecutor` / `setParallelExecutor` : le chemin processeur tourne sur les fils de l’hôte et n’en crée aucun ; `shutdownThreadPool()` libère le pool propre à CyNNL.
- `setHostAllocator` fait passer la mémoire processeur de longue durée (`cynnl::Vector<T>`, `HostAllocated`), avec `hostMemoryStats()`. `ExternalVkContext::allocationCallbacks` est donné à chaque création et destruction Vulkan ; `VkContext::deviceMemoryStats()` et `VkNetwork::allocatedDeviceMemoryBytes()` donnent la mémoire GPU.
- Aucune compilation de shader à l’exécution et aucun SPIR-V embarqué obligatoire : `SpirvLibrary` charge les programmes depuis un dossier ou la mémoire (`ExternalVkContext::shaderSource`) ; `spirvPrograms()` et `src/vk/programs.inc` en donnent la liste ; `CYNNL_EMBED_SPIRV=OFF` construit `cynnl_vk` sans eux.
- Les en-têtes Vulkan et volk sont ceux de Cyveyl (1.4.350, `VK_NO_PROTOTYPES`), dans `third_party/` ; rien n’est téléchargé à la configuration.

### Deux chemins à l’exécution, une interface en ligne

- Le chemin suit ce que le périphérique a **activé** (jamais le fabricant) ; `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` forcent les chemins sans ; `executionBackendName(activeInferBackend())` nomme celui qui sert.
- `cynnlEvalInline(desc, networkId, net, in, out)` existe dans `cynnl_inline_eval` (FP16) et `cynnl_inline_eval_coopvec` (CoopVec quand le réseau a ses poids CoopVec, FP16 sinon) avec la même signature : un shader de l’hôte compilé avec et sans `CYVEYL_COOPVEC=1` ne change rien d’autre. Le réseau arrive en tampons liés (`CynnlInlineBuffers`) ou en adresses (`CynnlInlineAddresses`, `VkNetworkCreateInfo::deviceAddressBuffers`, `inlineInferAddresses`).
- Les modules Slang publics prennent un stockage générique (`ICynnlArray<T>`, `ICynnlBytes`, `CynnlBytesAt`) et compilent avec les options de Cyveyl (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`).

### Images

- `VkNetworkCreateInfo::imageInference` + `recordInferImages` : jusqu’à quatre images d’entrée (RGBA16F, RG16F, R32F…) avec échelle et décalage par canal, une image de sortie, une région quelconque ; identique au bit près à `recordInfer`. `ComputeKernel` lie des images échantillonnées et de stockage (`ComputeKernelDesc::sampledImageCount` / `storageImageCount`).

### Conventions et construction

- Espace, unité, signe et résolution de chaque entrée et sortie sont écrits en tête de `<cynnl/vk/network.hpp>` : CyNNL n’a ni unité ni repère ; l’hôte ramène ses centimètres dans le domaine de chaque encodage.
- `CYNNL_CYNGINE_STRICT` / `CYNNL_CYNGINE_TIER` reproduisent les options de Cyngine et ses quatre paliers ; `scripts/validate_cyngine.py` les construit et les teste sous Windows et Linux (WSL). `docs/BuildManifest.fr.md` liste sources, définitions, programmes de shader, bibliothèques du système et dépendances. Les constructions regroupées (unity) sont supportées.

## Ruptures

1. **`cynnl::Vector<T>` :** les conteneurs de `CpuNetwork` et `OptimizerState::m` / `v` passent par l’allocateur de l’hôte ; le code qui les affecte à un `std::vector` copie explicitement ou prend un `std::span`.
2. **Slang :** `CynnlCoopLayerMeta` passe dans `cynnl_common` (réexporté par `cynnl_coopvec`) ; les fonctions publiques gagnent des génériques de stockage déduits (les appels compilent sans changement).
3. **Exigences du périphérique :** `shaderInt64` (avec `bufferDeviceAddress`) et `shaderStorageImageWriteWithoutFormat` sont demandés ; sans eux, seules les fonctions qui en ont besoin répondent `Unsupported`.
4. **Construction :** `cmake/FetchDeps.cmake` disparaît (dépendances dans `third_party/`).
5. **Pool de fils :** libéré par `shutdownThreadPool()` ou par l’installation d’un exécuteur (il vivait jusqu’à la fin du processus).

Les fichiers `.cynnl` écrits par la 0.3 restent lisibles, et un fichier entraîné sur un chemin se charge sur l’autre.

## Contenu

- Référence CPU C++20 avec encodages graphiques, petits MLP, entraînement, EMA, QAT et sauvegarde `.cynnl`.
- Runtime Vulkan/Slang optionnel avec backends d’inférence/entraînement selon les fonctionnalités disponibles, enregistrement direct/indirect, API d’entraînement en deux temps, entrées et sorties par images, et modules utilisables dans les shaders avec une même interface sur les deux chemins.
- Presets et paquet CMake, tests CPU/Vulkan, benchmark GPU et documentation anglaise/française.

## Limites connues

- L’hôte crée le périphérique Vulkan, active les fonctionnalités requises (voir `queryDeviceRequirements`) et gère la soumission, la synchronisation et la durée de vie du périphérique.
- Sans cache de pipelines, le pilote NVIDIA met plusieurs minutes à compiler la première fois les gros noyaux CoopVec (environ 3 min 30 pour `mlp_infer_coopvec` sur une RTX 3090) : garder un `VkPipelineCache` d’une exécution à l’autre ([manifeste de construction](docs/BuildManifest.fr.md)).
- `recordInferImages` ajoute deux passes de conversion autour de `recordInfer` ; lire des textures sans aucune passe de plus, c’est le chemin en ligne (`cynnlEvalInline` dans le shader de l’hôte).
- La QAT GPU utilise les kernels d’entraînement FP16 (pas de QAT par matrices coopératives).
- Par défaut, les réductions de gradients GPU utilisent des atomiques flottants et ne sont pas reproductibles au bit près d’une exécution à l’autre. `deterministicReductions` rend la perte et les gradients MLP reproductibles ; les gradients des encodages entraînables (grilles) restent atomiques. La référence CPU est déterministe.
- Les backends coopératifs exigent du matériel et des dimensions compatibles ; une demande peut utiliser un backend de repli. L’inférence par vecteurs coopératifs accepte les largeurs cachées 16, 32, 64 et 128 et jusqu’à 64 sorties. Les vecteurs coopératifs et INT8 servent à l’inférence, sans moteur d’entraînement distinct.
- Les modes CPU FP16 et INT8 émulent la précision d’inférence sans matériel GPU.
- La CI cible Windows et Linux. Validez directement les autres plateformes et périphériques. Les benchmarks décrivent une configuration et ne prédisent pas les performances sur d’autres machines.

## Problèmes

Cet état des sources ne contient pas de liste maintenue de chaque bug. Consultez ou signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNNL/issues), en indiquant votre configuration et le backend actif.
