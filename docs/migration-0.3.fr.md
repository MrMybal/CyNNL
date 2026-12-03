# Passer de CyNNL 0.2 à 0.3

[English](migration-0.3.md) · [Notes de version](../VERSION.fr.md)

L’essentiel de la 0.3 est additif : le code 0.2 continue de compiler. Ce guide liste les changements que chaque consommateur doit vérifier, puis ce que chaque consommateur connu peut adopter ou supprimer.

## 1. Changements à vérifier par tous

### Les `record*` renvoient un `Status`

`recordEncode`, `recordInfer*`, `recordTrainStep*` et les nouveaux appels d’entraînement en deux temps renvoient un `Status` (type `[[nodiscard]]`). L’ignorer produit un warning, qui devient une erreur avec warnings-as-errors. Un appel invalide n’enregistre **rien** :

```cpp
if (auto st = net.recordInfer(cmd, in, out, n); !st.ok()) {
    log(st.message); // rien n'a été enregistré
}
```

Utilisez `validateInfer` / `validateTrainStep` pour vérifier les arguments une fois, hors de la boucle de frame.

### Configurations refusées à la création

`validateNetworkConfig` (appelée par `CpuNetwork::create` et `VkNetwork::create`) refuse désormais les configurations qui débordaient des buffers en 0.2 : dimensions, niveaux ou résolutions trop grands, plus de paramètres que le plafond par réseau, `encodedDim > 128`, valeurs d’enum invalides et hyperparamètres non finis. La largeur cachée doit être un multiple de 16 dans [16, 128] (48, 80, 96 et 112 sont nouvelles). Si la création échoue, lisez `Status::message` : il nomme le premier champ fautif.

### QAT GPU et choix des backends

`qat.enabled = true` était ignoré en silence par `VkNetwork` en 0.2. Il s’applique désormais sur GPU : les poids sont fake-quantifiés par ligne (et les entrées de couche par échantillon si `qat.quantizeHiddenActivations` est activé) selon le schéma de `<cynnl/core/qat.hpp>`, et l’entraînement utilise les kernels FP16 même si CoopMat est demandé (`activeTrainBackend()` l’indique). Un réseau qui s’entraînait sans QAT en 0.2 s’entraîne différemment avec en 0.3 ; désactivez la QAT si vous dépendiez de l’ancien comportement.

Le backend d’inférence par vecteurs coopératifs n’est retenu que pour les largeurs cachées 16, 32, 64 et 128, et désormais jusqu’à 64 sorties (16 en 0.2). Les autres largeurs se replient sur CoopMat ou FP16.

Renseignez `VkNetworkCreateInfo::deterministicReductions = true` si vous avez besoin d’un entraînement GPU reproductible au bit près (la perte et les gradients MLP sont réduits dans un ordre fixe ; les gradients des encodages de grille entraînables restent atomiques). Cela coûte un buffer supplémentaire et deux petites passes par pas.

### Sémantique du pas d’entraînement

- Un pas sans échantillon ou avec des gradients non finis est **sauté** sur GPU comme sur CPU : poids, moments Adam et compteurs de pas ne changent pas, et le loss scale recule. Le code qui comptait les pas côté hôte doit lire `readStepCount` ou `readTrainState`.
- `recordTrainStep*` refuse `sampleCount > maxTrainBatchSize` ; les compteurs indirects sont bornés à cette valeur.
- `lossBuffer(networkId)` est un float de 4 octets par réseau ; `readLastLoss` renvoie la perte du dernier réseau entraîné.
- Sur CPU, `trainStep(networkId)` ne met à jour que ce réseau ; MLP et encodage partagent un seul loss scale et sont sautés ensemble en cas de dépassement.

### Synchronisation

Chaque `record*` commence par une barrière d’entrée compute/transfer : des appels CyNNL successifs dans un même command buffer n’ont pas besoin de barrière hôte entre eux. La barrière entre **vos** écritures et l’appel CyNNL qui les lit (et inversement) reste à votre charge quand elles utilisent d’autres stages ; voir les commentaires de `<cynnl/vk/network.hpp>`. `net.setSyncScope(scope)` permet de restreindre la barrière d’entrée (par exemple à `COMPUTE_SHADER` / `SHADER_WRITE` quand vos entrées viennent de passes compute, pour ne pas bloquer le travail graphique) et d’ajouter une barrière de sortie vers votre passe suivante.

Sans `VK_KHR_push_descriptor`, renseignez `VkNetworkCreateInfo::maxFramesInFlight` et appelez `net.beginFrame(frameIndex)` une fois par frame, après la fin de la frame qui utilisait ce slot. Sinon, le comportement 0.2 (anneau implicite borné) est conservé.

### Numérique

- Les entrées d’encodage non finies deviennent 0 sur tous les backends au lieu de propager NaN.
- L’encodage Frequency utilise une réduction d’argument exacte : les résultats changent légèrement aux octaves élevées, et une octave dont l’argument `|x|·2^(k-1)` atteint 2^24 donne désormais une phase nulle. Réentraînez ou revalidez les réseaux entraînés sur de grandes entrées non normalisées.
- La quantification INT8 arrondit à l’entier le plus éloigné de zéro en cas d’égalité et envoie NaN sur 0.
- Comparez CPU et GPU avec les tolérances de `<cynnl/core/parity.hpp>`.

### Sauvegarde

- `save` refuse des `SaveFlags` qui ne contiennent ni poids MLP FP32 ni FP16.
- `load` refuse un fichier sans paramètres d’encodage quand l’encodage a des paramètres entraînables.
- `save` écrit de façon atomique. Les fichiers 0.2 restent lisibles.

### Création du device

Appelez `queryDeviceRequirements` pour obtenir les extensions et la chaîne de features à activer, et passez la chaîne réellement utilisée à `ExternalVkContext::enabledFeatureChain` (et `enabledExtensionNames`). CyNNL désactive alors les backends dont vous n’avez pas activé les features, au lieu d’échouer à la création des pipelines. Sans cette chaîne, la détection 0.2 est conservée.

### Build

CMake 3.23 ou plus est requis. Préférez `find_package(CyNNL 0.3 CONFIG REQUIRED)` avec `cynnl::core` / `cynnl::vk` ; `add_subdirectory` fonctionne toujours. `#include <cynnl/version.hpp>` pour `CYNNL_VERSION`.

## 2. Par consommateur

### Cy3DGNE

- Passez `enabledFeatureChain` dans `ExternalVkContext` pour que les capacités correspondent au device créé.
- Utilisez `cynnlLinearGroupIndex` / `cynnlLinearThreadIndex` de `import cynnl;` pour les dispatchs repliés.
- Utilisez `queryRequirements` pour dimensionner les buffers avant la création.
- Utilisez `RetireQueue` pour le remplacement à chaud des réseaux : retirez l’ancien `VkNetwork` avec l’index de frame et appelez `collectGarbage(completedFrame)`.
- Évaluez les réseaux dans vos propres shaders avec le contrat inline ([inline-eval](inline-eval.fr.md)) : `makeInlineEvalDesc`, `inlineInferBindings` et `cynnlEvalInlineFp16` / `cynnlEvalInlineCoopVec`.

### CyNAC

- Supprimez le pool de descripteurs maison : activez `VK_KHR_push_descriptor`, ou renseignez `maxFramesInFlight` et appelez `beginFrame`.
- Remplacez le code de staging EMA par `recordWeightsReadback(cmd, dst, WeightSet::Ema)` + `applyWeightsReadback`.
- Remplacez le réseau témoin par `checkCompatible(a, b)`.
- Remplacez les fichiers temporaires par `serializeNetwork` / `deserializeNetwork`.

### CyNKP

- Remplacez les pseudo-cibles et le clip ±10 par l’API en deux temps : `recordTrainForward` → lire `trainOutputsBuffer()` → écrire dL/dOut → `recordTrainBackward(..., gradScale)`. Sur CPU, `trainStepFromOutputGrad`. `gradScaleMeanPerOutput(N, D)` reproduit la convention de moyenne L2.
- Remplacez la plage de 1,46 Go par `queryRequirements` (`maxSamplesPerRange`, `maxInferChunkSamples`) ; l’inférence non fusionnée est découpée en interne.
- Supprimez l’étape SlangCompile maison : utilisez `cynnl_add_slang_shader`.
- Utilisez le `ComputeKernel` public pour vos propres kernels.
- Remplacez le code de soumission et de staging par `SubmitContext` / `StagingRing`, et les allocations par buffer par `DeviceAllocator` + `GpuBuffer::createSuballocated` (voir [vk-utilities](vk-utilities.fr.md)).

### CyNM

- Utilisez `queryDeviceRequirements` au lieu d’activer toutes les features.
- Utilisez `cynnl_add_slang_shader(... NAMESPACE ...)` et `find_package(CyNNL)`.
- Enregistrez K pas d’entraînement par command buffer et lisez les pertes avec `recordLossReadback` (un float par pas et par réseau).
- Passez aux appels indirects une slice de compteur à n’importe quel offset multiple de 4.
- Gérez `StatusCode::DeviceError`.
- Activez `deterministicReductions` pour des entraînements reproductibles.

### CyNPG

- Supprimez les kernels copiés et les structures de push constants internes : utilisez `recordTrainForward` / `trainOutputsBuffer` / `recordTrainBackward`.
- Supprimez la garde hôte contre les lots vides : les pas vides sont sautés sur GPU.
- Utilisez `uploadMlpLayer` pour mettre à jour une couche et `VkNetworkCreateInfo::pipelineCache` pour le cache de pipelines.
- `#include <cynnl/version.hpp>` pour les vérifications de version.
- L’inférence par vecteurs coopératifs couvre désormais jusqu’à 64 sorties : les réseaux de 17 à 64 sorties ne se replient plus sur CoopMat ou FP16.
- Évaluez le réseau dans vos propres shaders avec le contrat inline ([inline-eval](inline-eval.fr.md)) au lieu d’une passe `recordInfer` séparée.

### CyNRC

- Remplacez `ImportCyNNL.cmake` par `find_package(CyNNL)` ou `add_subdirectory`.
- Remplacez le compteur de pas hôte par `readStepCount` ou `readTrainState`.
- Utilisez `MlpConfig::outputLayerInitScale` et `reinitialize(seed)` pour réinitialiser les réseaux.
- Passez directement les grands compteurs indirects : les dispatchs sont repliés automatiquement.
- Utilisez `trainStepGather` (CPU) et `<cynnl/core/gather.hpp>` au lieu de `prepare_train_batch` ; sur GPU, `GatherKernel` (`<cynnl/vk/gather_kernel.hpp>`) remplit le lot d’entraînement et son compteur indirect avec la même règle de sélection.
- Évaluez le cache de radiance dans la passe d’ombrage avec le contrat inline ([inline-eval](inline-eval.fr.md)).

### CyNTC

- Utilisez le pool de threads persistant (`<cynnl/core/thread_pool.hpp>`) et l’inférence découpée (`inferChunked`).
- Utilisez `find_package(CyNNL)` au lieu du build par `execute_process`.
- Utilisez la fake-quantization QAT de référence de `<cynnl/core/qat.hpp>` (schéma CPU/DP4a). Les réseaux GPU s’entraînent aussi avec QAT (kernels FP16) ; les helpers Slang `cynnlFakeQuant` / `cynnlInt8SymmetricScale` sont publics.
- Remplacez `cyntc_adam.slang` par `import cynnl_optim;` (`cynnlAdamStep`, la même arithmétique que l’optimiseur GPU).
- Décodez les textures avec `cynnlEvalInlineDp4a` / `cynnlEvalInlineFp16` dans vos propres shaders ([inline-eval](inline-eval.fr.md)).
- La largeur cachée 48 est désormais valide.
- Utilisez `DeviceAllocator` et `SubmitContext` au lieu d’une allocation et d’une soumission bloquante par buffer.
