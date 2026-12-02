---
id: shaders
title: Modules Slang publics
description: Importer les encodages et l’évaluation MLP dans les shaders de l’hôte.
section: Manuel
order: 5
parent: vulkan
sourceRevision: 1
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

## Choisir le niveau d’intégration {#choice}

Commencez par [VkNetwork](doc:vulkan) si vous avez besoin de tampons de réseau gérés et d’inférence/entraînement par lots. Utilisez les fonctions Slang publiques quand l’évaluation doit s’intégrer directement à un shader existant. Ces fonctions évaluent les modèles ; elles ne remplacent pas l’optimiseur et l’API d’enregistrement d’entraînement par lots.
