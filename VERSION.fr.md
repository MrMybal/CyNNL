# CyNNL 0.3.0

[English](VERSION.md) · [README](README.fr.md) · [Guide de migration](docs/migration-0.3.fr.md)

Cet état des sources utilise la version **0.3.0** déclarée par CMake et exposée par l’en-tête généré `<cynnl/version.hpp>` (`CYNNL_VERSION`, `cynnl::kVersionString`). Il n’établit aucun statut stable, alpha ou bêta ni aucune release binaire. CyDoc **0.2.0** est une dépendance documentaire distincte.

La 0.3.0 est une version de correction et d’intégration, guidée par les rapports de sept bibliothèques qui utilisent CyNNL. La plupart des changements sont additifs ; les changements de comportement sont listés dans [Ruptures](#ruptures) et expliqués par consommateur dans le [guide de migration](docs/migration-0.3.fr.md).

## Nouveautés de la 0.3.0

### Sécurité, validation et sauvegarde

- `validateNetworkConfig` impose des plafonds à chaque dimension, nombre de niveaux, résolution, nombre de slices et nombre de paramètres, refuse les enums hors plage et les hyperparamètres non finis, et plafonne `encodedDim` à 128. `checkCompatible(a, b)` compare deux configurations avant un transfert de poids.
- Le lecteur `.cynnl` vérifie la taille et l’offset de chaque section avant lecture, et `save` écrit dans un fichier temporaire puis le renomme (remplacement atomique). `serializeNetwork` / `deserializeNetwork` travaillent en mémoire.
- `Result` est `[[nodiscard]]` ; `StatusCode::DeviceError` signale les échecs Vulkan.

### Correction Vulkan

- Chaque appel `record*` renvoie un `Status`, valide ses arguments et commence par une barrière d’entrée : des appels successifs dans le même command buffer n’ont pas besoin de barrière supplémentaire côté hôte. `setSyncScope` restreint la portée source de cette barrière et peut ajouter une barrière de sortie vers la passe suivante de l’hôte.
- L’état du pas d’optimiseur vit sur le GPU (64 mots par réseau) : un pas sans échantillon ou avec des gradients non finis est entièrement sauté (poids, moments et compteurs inchangés), le loss scale recule, et `readTrainState` / `trainStateBuffer` / `readStepCount` l’exposent.
- Les compteurs indirects peuvent se trouver à n’importe quel offset multiple de 4 ; les grands dispatchs sont repliés sous `maxComputeWorkGroupCount[0]` ; l’inférence non fusionnée est découpée en interne.
- `DescriptorArena`, avec `beginFrame(slot)` explicite, remplace l’anneau implicite de descripteurs quand `VK_KHR_push_descriptor` n’est pas activé (`VkNetworkCreateInfo::maxFramesInFlight`).
- L’entraînement par matrices coopératives accepte `outputDim > hiddenWidth` ; la largeur cachée peut être tout multiple de 16 dans [16, 128] sur tous les backends.
- `VkContext` est un handle partagé ; les accès hôte aux buffers et au profileur sont vérifiés. Les appels Vulkan en échec renvoient `StatusCode::DeviceError` avec le `VkResult` brut dans `Status::vkResult`.
- Les métadonnées en lecture seule du réseau utilisent de la mémoire device-local visible par l’hôte quand le device en propose.

### API d’intégration

- Entraînement en deux temps pour les pertes calculées par l’hôte : `recordTrainForward`, `trainOutputsBuffer`, `recordTrainBackward` (+ variantes `Indirect`) avec un `gradScale` explicite ; côté CPU, `trainStepFromOutputGrad` et `trainStepGather`.
- `queryRequirements` (octets device, octets par échantillon, limites de découpage, backends choisis) et `validateInfer` / `validateTrainStep` avant l’enregistrement.
- `recordWeightsReadback` / `applyWeightsReadback` (non bloquants, `WeightSet::Master|Ema|Both`), `recordLossReadback`, `lossBuffer(id)` par réseau, `mlpFloatParamsSlice(id)`, `encodingParamsSlice(id)`, `uploadMlpLayer`, `reinitialize(seed)`.
- `queryDeviceRequirements` liste les extensions et la chaîne de features à activer ; `ExternalVkContext::enabledFeatureChain` / `enabledExtensionNames` restreignent les capacités détectées à ce que l’hôte a réellement activé.
- `ComputeKernel` (pipeline, layout, push constants, liaison par push descriptors ou arena) est public pour les kernels des consommateurs ; `VkNetworkCreateInfo::pipelineCache` est utilisé.
- `<cynnl/vk/shader_types.hpp>` : miroirs C++ des structures Slang publiques des buffers (`EncodingSliceDesc`, `GridLevelDesc`, `LayerDesc`, `CoopLayerMeta`) avec contrôles de taille et d’offsets ; `VkNetwork` les utilise lui-même.
- Utilitaires de soumission et de mémoire ([guide](docs/vk-utilities.fr.md)) : `SubmitContext` (soumission asynchrone par tickets sur une queue de l’hôte), `StagingRing` (anneau de staging mappé en permanence, recyclé par tickets), `DeviceAllocator` + `GpuBuffer::createSuballocated` (sous-allocateur par blocs, sans VMA) et `RetireQueue` (destruction différée des ressources encore en vol).
- Contrat d’inférence inline ([guide](docs/inline-eval.fr.md)) : `InlineEvalDesc` / `InlineEvalDescBuffer`, `inlineInferBindings` et les évaluateurs Slang `cynnlEvalInlineFp16`, `cynnlEvalInlineDp4a` et `cynnlEvalInlineCoopVec` reproduisent `recordInfer` dans vos propres shaders ; `queryInlineCompatibility` / `supportsInlineBackend` indiquent quel chemin une configuration peut utiliser, et pourquoi pas.
- Module Slang public d’optimiseur `cynnl_optim.slang` (pas Adam/SGD/EMA par paramètre, l’arithmétique de l’optimiseur GPU) et `GatherKernel` (échantillonnage de réservoir sur GPU avec la règle CPU `gatherIndex`) pour `recordTrainStepIndirect`.
- `HeadlessHost` (bibliothèque d’aide optionnelle) crée une instance et un device avec les couches de validation pour les tests ; CyNNL lui-même ne crée ni ne détruit jamais `VkInstance`, `VkDevice` ou `VkQueue`.

### Kernels d’entraînement et d’inférence

- **QAT sur GPU :** `cfg.qat.enabled` s’entraîne désormais sur GPU avec le schéma de référence (poids fake-quantifiés par ligne, entrées de couche fake-quantifiées par échantillon en option, estimateur straight-through), sur les kernels d’entraînement FP16 ; les helpers Slang `cynnlFakeQuant` et associés l’exposent.
- **`VkNetworkCreateInfo::deterministicReductions` :** la perte et les gradients MLP sont sommés dans un ordre fixe à partir de partiels par workgroup et par tranche split-K : des entrées identiques donnent des mises à jour MLP identiques au bit près.
- **Évaluateurs MLP à largeur cachée fixe** (`cynnlMlpEvalFp16W<W>`, `cynnlMlpEvalDp4aW<W>` et leurs aiguilleurs `Auto`), utilisés par les kernels d’inférence FP16/DP4a et les évaluateurs inline, avec la largeur cachée en constante de spécialisation des pipelines de `VkNetwork` : sorties identiques au bit près, inférence FP16 de 1,2 à 7 fois plus rapide et DP4a jusqu’à 2 fois sur RTX 3090 ([détails](docs/inline-eval.fr.md)). `ComputeKernelDesc::specializationConstants` ouvre la spécialisation aux kernels des consommateurs.
- **Inférence par vecteurs coopératifs jusqu’à 64 sorties** (`cynnlMlpEvalCoopVecOut<HidN, OutN>`, fusionnée, non fusionnée et inline).
- Backward FP16 séparé en une passe par échantillon et une passe dW split-K (pas d’entraînement environ 1,6 fois plus rapides à 16K-32K échantillons sur RTX 3090), mémoire partagée des matrices coopératives décalée contre les conflits de banques (inférence CoopMat fusionnée jusqu’à 1,4 fois plus rapide), et buffer d’encodage CoopVec fusionné tenant dans le minimum Vulkan de 16 Ko.

### Référence CPU et parité numérique

- Pool de threads persistant avec partitionnement statique déterministe ; les gradients des grilles en multithread sont reproductibles au bit près.
- Inférence réentrante sans allocation avec `CpuInferWorkspace`, inférence par flux découpé (`inferChunked`), `tryInfer` / `tryTrainStep` vérifiés.
- `trainStep` ne met à jour que le réseau entraîné et utilise un seul loss scale partagé par le MLP et l’encodage : en cas de dépassement, rien ne change.
- CPU et GPU appliquent les mêmes règles numériques : les entrées d’encodage non finies deviennent 0, Frequency utilise une réduction d’argument exacte, INT8 arrondit à l’entier le plus éloigné de zéro en cas d’égalité et envoie NaN sur 0. Les tolérances de parité par backend sont publiées dans `<cynnl/core/parity.hpp>` ; la fake-quantization QAT de référence est dans `<cynnl/core/qat.hpp>`.

### Build et distribution

- `find_package(CyNNL)` avec les cibles exportées `cynnl::core`, `cynnl::vk` et `cynnl::volk`, en plus de `add_subdirectory`.
- `cynnl_add_slang_shader(... NAMESPACE OUTPUT_HEADER CAPABILITIES)` est utilisable depuis les projets consommateurs ; les dépendances Slang publiques sont exportées.
- Dépendances tierces épinglées et téléchargement de `slangc` vérifié par hash ; les warnings Slang sont des erreurs avec `CYNNL_WARNINGS_AS_ERRORS`.
- Presets `vk-debug`, `asan` et `tsan` ; la CI ajoute Debug, les sanitizers, un job Lavapipe avec couches de validation et un test de consommation du paquet.

## Ruptures

1. **Validation plus stricte.** Les configurations qui corrompaient la mémoire en 0.2 sont refusées (plafonds de dimensions et de paramètres, `encodedDim <= 128`, enums invalides, hyperparamètres NaN).
2. **La QAT GPU est appliquée.** Elle était ignorée en silence en 0.2 ; un réseau QAT s’entraîne désormais sur GPU avec des poids fake-quantifiés, sur les kernels d’entraînement FP16 même si CoopMat est demandé.
3. **Les `record*` renvoient un `Status`** au lieu de `void`, et refusent les arguments invalides (y compris `sampleCount > maxTrainBatchSize`) sans rien enregistrer.
4. **Les pas vides ou non finis sont sautés :** le compteur de pas de l’optimiseur n’avance plus sur un lot vide ni sur des gradients en dépassement.
5. **`lossBuffer(networkId)` est propre à chaque réseau**, et `readLastLoss` renvoie la perte du dernier réseau entraîné.
6. **Numérique des encodages :** les entrées non finies deviennent 0, et les sorties de Frequency changent pour les grands `|x|` (réduction d’argument exacte). La quantification INT8 arrondit à l’entier le plus éloigné de zéro en cas d’égalité.
7. **`save` refuse** des `SaveFlags` sans poids MLP FP32 ni FP16 ; **`load` refuse** un fichier sans paramètres d’encodage quand l’encodage a des paramètres entraînables.
8. **`HardwareCapabilities` :** quand l’hôte fournit `enabledFeatureChain`, les backends dont les features n’ont pas été activées sont désactivés. Sans elle, le comportement 0.2 est conservé.
9. **`trainStep` CPU** ne met à jour que le réseau entraîné, et un dépassement de gradient saute ensemble la mise à jour du MLP et celle de l’encodage.
10. **Choix de CoopVec :** le backend par vecteurs coopératifs n’est retenu que pour les largeurs cachées 16, 32, 64 et 128 (les autres largeurs étaient évaluées avec la mauvaise instanciation), et désormais jusqu’à 64 sorties.

Les fichiers `.cynnl` écrits par la 0.2 restent lisibles.

## Contenu

- Référence CPU C++20 avec encodages graphiques, petits MLP, entraînement, EMA, QAT et sauvegarde `.cynnl`.
- Runtime Vulkan/Slang optionnel avec backends d’inférence/entraînement selon les fonctionnalités disponibles, enregistrement direct/indirect, API d’entraînement en deux temps et modules utilisables dans les shaders.
- Presets et paquet CMake, tests CPU/Vulkan, benchmark GPU et documentation anglaise/française.

## Limites connues

- L’hôte crée le périphérique Vulkan, active les fonctionnalités requises (voir `queryDeviceRequirements`) et gère la soumission, la synchronisation et la durée de vie du périphérique.
- La QAT GPU utilise les kernels d’entraînement FP16 (pas de QAT par matrices coopératives).
- Par défaut, les réductions de gradients GPU utilisent des atomiques flottants et ne sont pas reproductibles au bit près d’une exécution à l’autre. `deterministicReductions` rend la perte et les gradients MLP reproductibles ; les gradients des encodages entraînables (grilles) restent atomiques. La référence CPU est déterministe.
- Les backends coopératifs exigent du matériel et des dimensions compatibles ; une demande peut utiliser un backend de repli. L’inférence par vecteurs coopératifs accepte les largeurs cachées 16, 32, 64 et 128 et jusqu’à 64 sorties. Les vecteurs coopératifs et INT8 servent à l’inférence, sans moteur d’entraînement distinct.
- Les modes CPU FP16 et INT8 émulent la précision d’inférence sans matériel GPU.
- La CI cible Windows et Linux. Validez directement les autres plateformes et périphériques. Les benchmarks décrivent une configuration et ne prédisent pas les performances sur d’autres machines.

## Problèmes

Cet état des sources ne contient pas de liste maintenue de chaque bug. Consultez ou signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNNL/issues), en indiquant votre configuration et le backend actif.
