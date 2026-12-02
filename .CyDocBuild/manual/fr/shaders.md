---
id: shaders
title: Modules Slang publics
description: Importer les encodages et l’évaluation MLP dans les shaders de l’hôte.
section: Manuel
order: 5
parent: vulkan
sourceRevision: 2
---

## Importer les modules publics {#imports}

Ajoutez `shaders/public/` au chemin de recherche des modules Slang. Le module principal exporte les descripteurs communs, les encodages et les fonctions MLP ordinaires utilisables dans les shaders :

```hlsl
import cynnl;
// Facultatif si le matériel et le type de shader acceptent les vecteurs coopératifs :
import cynnl_coopvec;
```

`cynnl_mlp_inline` fournit `cynnlMlpEvalFp16` et `cynnlMlpEvalDp4a` ; `cynnl_coopvec` fournit `cynnlMlpEvalCoopVec`. N’incluez que les chemins et capacités nécessaires au shader. Le module spécialisé de vecteurs coopératifs n’est pas un repli matériel universel.

## Fournir les descripteurs et les poids {#buffers}

L’évaluation intégrée utilise des tampons et descripteurs fournis par l’hôte. Faites correspondre remplissage de la dimension encodée, décalages des couches, identifiants de réseaux, biais et paramètres d’activation avec le modèle transféré. Importer le module n’alloue ni ne transfère un réseau. Consultez les signatures Slang publiques et les kernels Vulkan comme exemples d’intégration ; conservez une conversion de disposition des poids cohérente avec le chemin choisi.

Intégrez l’évaluation dans un shader de calcul, de fragment ou de lancer de rayons seulement si ses opérations et fonctionnalités matérielles sont disponibles à cette étape. Les objets de configuration CPU ne deviennent pas automatiquement des descripteurs de shader. L’hôte gère les liaisons de descripteurs, les barrières et les dépendances graphique/calcul.

La version 0.2.0 expose des vues `BufferSlice` actives avec `encodingSlicesBuffer()`, `gridLevelsBuffer()`, `encodingParamsBuffer()`, `encodingParamsHalfBuffer()`, `mlpLayerDescsBuffer()` et les accesseurs de poids MLP. Utilisez le même choix `useEma` pour toutes les vues associées. Les accesseurs de vecteurs coopératifs renvoient les descripteurs, poids et biais correspondant à la disposition active. Traitez ces vues en lecture seule, conservez leur réseau propriétaire et synchronisez l’entraînement GPU avant les lectures des shaders ; demander une vue ne copie pas les données et ne transfère pas leur possession.

Pour les tables de grilles compactées, utilisez `cynnlEncodeHashGrid3DFp16` ou `cynnlEncodeCompositeFp16`. Conservez une représentation des paramètres cohérente avec la fonction d’encodage. CMake expose `CYNNL_PUBLIC_SLANG_DIR` comme variable de cache et propriété de cible pour le chemin de recherche des modules publics.

## Choisir le niveau d’intégration {#choice}

Commencez par [VkNetwork](doc:vulkan) si vous avez besoin de tampons de réseau gérés et d’inférence/entraînement par lots. Utilisez les fonctions Slang publiques quand l’évaluation doit s’intégrer directement à un shader existant. Ces fonctions évaluent les modèles ; elles ne remplacent pas l’optimiseur et l’API d’enregistrement d’entraînement par lots.
