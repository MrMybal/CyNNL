---
id: vulkan
title: Intégration dans un hôte Vulkan
description: Créer un contexte sans possession, choisir les backends et synchroniser les commandes.
section: Manuel
order: 4
parent: overview
sourceRevision: 1
---

## Compiler le runtime {#build}

Utilisez un pilote Vulkan 1.3 et les fonctionnalités requises activées sur le périphérique. Configurez et compilez :

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --test-dir build/vk-release --output-on-failure
```

`CYNNL_ENABLE_VULKAN`, `CYNNL_BUILD_TESTS` et `CYNNL_BUILD_BENCHMARKS` contrôlent les cibles. CMake récupère Vulkan-Headers 1.4.309 et volk `vulkan-sdk-1.4.309.0`. `CYNNL_SLANGC_PATH` choisit explicitement le compilateur Slang ; sinon CMake recherche `slangc` et peut télécharger 2026.23. Définissez `CYNNL_FETCH_SLANG=OFF` pour interdire ce téléchargement.

## Le périphérique appartient à l’hôte {#ownership}

Incluez `cynnl/vk/network.hpp`. L’hôte fournit une instance, un périphérique physique, un périphérique logique et une famille de files de calcul valides, ainsi que `vkGetInstanceProcAddr` facultatif. CyNNL ne crée ni ne détruit l’instance ou le périphérique. Interrogez et activez les fonctionnalités requises avant la création du périphérique ; leur détection ne peut pas les activer après coup.

Le code suivant est un fragment d’intégration : les handles Vulkan viennent du moteur de rendu et `cfg` est un `NetworkConfig` validé.

```cpp
cynnl::vk::ExternalVkContext ext{
    instance, physicalDevice, device, computeQueueFamily, vkGetInstanceProcAddr
};
auto contextResult = cynnl::vk::VkContext::create(ext);
if (!contextResult) { /* traiter contextResult.status().message */ return; }
auto ctx = std::move(contextResult).value();

cynnl::vk::VkNetworkCreateInfo info;
info.config = cfg;
info.maxBatchSize = 32768;
info.inferBackend = cynnl::ExecutionBackend::Auto;
info.trainBackend = cynnl::ExecutionBackend::Auto;
auto networkResult = cynnl::vk::VkNetwork::create(ctx, info);
if (!networkResult) { /* traiter networkResult.status().message */ return; }
auto net = std::move(networkResult).value();
```

Conservez `ctx` à une adresse stable et plus longtemps que les réseaux et objets `GpuBuffer` qui le référencent. Attendez la fin des commandes en cours avant de détruire ces ressources, puis détruisez-les avant le périphérique de l’hôte. Utilisez `enableTraining = false` pour un réseau d’inférence seule afin d’éviter le stockage d’entraînement.

## Inspecter les backends choisis {#backends}

`ctx.capabilities()` expose FP16, les produits scalaires entiers, les propriétés des matrices/vecteurs coopératifs et les sous-groupes. Les chemins coopératifs actuels exigent une dimension encodée avec remplissage ≤128. L’inférence par vecteurs coopératifs impose aussi une dimension de sortie ≤16 ; les matrices demandent la forme 16×16×16 et le comportement de sous-groupe compatibles. L’entraînement par matrices coopératives exige en plus l’accumulation FP32.

Auto préfère CoopVec compatible, puis CoopMat, puis FP16 en inférence. Une demande CoopVec explicite peut se replier sur CoopMat/FP16 ; CoopMat ou DP4a explicite peut se replier sur FP16. L’entraînement Auto choisit CoopMat compatible ou FP16. Utilisez `activeInferBackend()`, `activeTrainBackend()` et `isCoopVecOptimalLayoutActive()` pour observer le choix réel. Le nom du constructeur ne suffit pas à établir la compatibilité.

## Enregistrer et synchroniser les commandes {#recording}

`recordEncode`, `recordInfer`, `recordInferMlpOnly` et `recordTrainStep` enregistrent dans votre tampon de commandes. L’hôte le soumet. Un `BufferSlice` contient un `VkBuffer`, un décalage en octets et une taille en octets. Les entrées/sorties brutes sont des float32 regroupés par échantillon, avec assez de stockage pour le lot. Prévoyez l’usage storage buffer et l’alignement correct ; les chemins indirects demandent aussi l’usage indirect approprié.

```cpp
net.recordTrainStep(cmd, trainInputs, trainTargets, sampleCount);
ctx.barrierComputeToCompute(cmd);
net.recordInfer(cmd, queryInputs, queryOutputs, queryCount, true);
```

Pour un nombre d’échantillons produit sur GPU, `recordTrainStepIndirect` et `recordInferIndirect` acceptent un tampon compteur et une limite maximale. Gardez cette limite dans `maxBatchSize()` et allouez les tampons pour ce maximum. Un producteur qui écrit le compteur nécessite une synchronisation calcul vers indirect/calcul ; `barrierComputeToIndirectAndCompute()` est fourni. Gérez les transferts de possession et synchronisations entre files dans l’hôte. Une barrière calcul vers calcul ne couvre pas tous les transferts ou consommateurs graphiques.

## Transférer les poids {#weights}

Créez un réseau CPU correspondant, puis utilisez `uploadFromCpu(queue, pool, cpuNet)` ou `downloadToCpu(queue, pool, cpuNet)`. Ces fonctions soumettent des commandes synchrones. Sauvegardez le réseau CPU téléchargé avec l’[API de sauvegarde](doc:serialization). Évitez les relectures dans le chemin critique d’une image lorsque possible.
