---
id: overview
title: Présentation de CyNNL
description: Choisir une intégration CPU ou Vulkan pour de petits réseaux de rendu neuronal.
section: Manuel
order: 0
sourceRevision: 3
---

## Choisir un point de départ {#getting-started}

CyNNL 0.4.2 fournit des encodages différentiables, de petits réseaux entièrement connectés et des primitives d’entraînement. C’est une bibliothèque C++20 indépendante du moteur, avec runtime Slang/Vulkan optionnel. Les systèmes de rendu, comme les caches de radiance et représentations neuronales de textures, restent à construire autour de ces primitives.

- [Compiler un exemple CPU](doc:quickstart#build) sans Vulkan, Slang, Python ni CUDA.
- [Configurer les encodages et réseaux](doc:configuration) pour vos données.
- [Entraîner et évaluer](doc:training) avec paramètres maîtres FP32 et EMA/QAT optionnels.
- [Intégrer Vulkan](doc:vulkan) à un périphérique et à un circuit de commandes existants.
- [Utiliser les shaders intégrés](doc:shaders), [sauvegarder les poids](doc:serialization) ou [diagnostiquer un échec](doc:troubleshooting).

Pour passer de la version 0.3 à la version 0.4, utilisez `auto` ou `std::span` pour les vues sur les paramètres CPU. Le réseau stocke ses paramètres dans `cynnl::Vector<T>` avec l’allocateur de l’hôte. Consultez le [guide de migration vers la version 0.4](https://github.com/MrMybal/CyNNL/blob/main/docs/migration-0.4.fr.md).

## Choix d’exécution {#backends}

| Backend | Inférence | Entraînement |
| --- | --- | --- |
| CpuRef | FP32, FP16/INT8 émulés | Référence CPU en virgule flottante |
| GpuFp16 | Calcul Vulkan | Propagation avant/arrière et optimiseur Vulkan |
| GpuDp4a | Produits scalaires INT8 si disponibles | Backend d’entraînement choisi séparément |
| GpuCoopMat | Formes compatibles de matrices coopératives | Nécessite l’accumulation FP32 |
| GpuCoopVec | Vecteurs coopératifs NVIDIA ; dimensions compatibles | Backend d’entraînement choisi séparément |

Auto choisit un backend GPU compatible avec repli FP16. Il ne choisit pas automatiquement INT8. Inspectez `activeInferBackend()` et `activeTrainBackend()` plutôt que de supposer que le backend demandé a été retenu.

## Lire le manuel {#navigation}

Utilisez l’arbre des pages, le sommaire et la recherche. Les éditions anglaise et française traitent les mêmes sujets avec des identifiants de pages stables. Le dossier `Documentation/` complet s’ouvre localement avec `Documentation.html`, sans Node.js ni serveur. CyDoc 0.2.0 fournit le lecteur ; sa version est indépendante de CyNNL.

Consultez le [contexte des benchmarks](doc:benchmarks) et les [licences](doc:licensing) avant de comparer les résultats ou de redistribuer les composants.
