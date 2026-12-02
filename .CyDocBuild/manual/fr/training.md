---
id: training
title: Entraînement, EMA et quantification
description: Préparer les lots, choisir les pertes et contrôler les poids d’inférence.
section: Manuel
order: 3
parent: overview
sourceRevision: 1
---

## Préparer un lot {#batches}

Incluez `cynnl/core/network.hpp`. Pour N échantillons, allouez N × `inputDim()` flottants d’entrée, N × `outputDim()` flottants cibles et autant de capacité de sortie. Les tableaux sont contigus et regroupés par échantillon. `trainStep(inputs, targets, N, networkId)` renvoie une perte scalaire CPU ; `infer(inputs, outputs, N, useEmaWeights, mode, networkId)` écrit les prédictions.

Conservez une normalisation et un ordre des canaux identiques pour l’entraînement et l’évaluation. L’API de lots suppose des tampons correctement dimensionnés ; validez les données de l’application avant de transmettre les spans.

## Choisir la perte et l’optimiseur {#loss}

Les pertes disponibles sont L2, RelativeL2, L1, RelativeL1 et Huber. Les pertes relatives utilisent `lossEpsilon` pour stabiliser le dénominateur ; RelativeL2 exclut le dénominateur du chemin différentié de la prédiction. Huber utilise `huberDelta`. Choisissez selon l’échelle des cibles plutôt que de conserver involontairement RelativeL2 pour chaque tâche.

`OptimizerConfig` choisit Adam ou SGD avec momentum. `learningRate` contrôle les paramètres MLP et `encodingLearningRate` ceux des grilles entraînables. Adam utilise des poids maîtres FP32. La décroissance des poids, l’échelle de perte et son adaptation dynamique sont configurables. Commencez par un petit jeu déterministe et vérifiez que les pertes restent finies avant d’augmenter le lot ou le rythme des mises à jour.

## EMA et modification directe des paramètres {#ema}

L’EMA est activée par défaut avec décroissance 0,99 et démarrage à biais corrigé. L’inférence utilise l’EMA par défaut ; passez `false` à `useEmaWeights` pour évaluer les poids d’entraînement courants. Une réponse retardée de l’EMA est normale lors de l’adaptation en ligne.

`syncDerivedWeights()` reconstruit les représentations FP16/INT8 d’inférence. Appelez-la après modification directe des tampons maîtres ou EMA. Elle ne remplace pas l’optimiseur et ne recopie pas automatiquement des poids maîtres modifiés dans l’EMA. Évitez les mutations concurrentes d’un même `CpuNetwork` : il réutilise des tampons de travail même pour l’inférence.

## QAT et modes de précision {#qat}

Définissez `cfg.qat.enabled = true` avant la création pour la fausse quantification avec estimateur de gradient direct. La quantification optionnelle des activations cachées se contrôle séparément. Les modes CPU `Fp16Emulated` et `Int8Dp4aEmulated` permettent de comparer les effets numériques ; ce ne sont pas des backends Vulkan accélérés.

Avec Vulkan, [enregistrez l’entraînement](doc:vulkan#recording), puis insérez la dépendance requise avant l’inférence. Relisez la perte avec `readLastLoss()` seulement si nécessaire : les transferts synchrones peuvent bloquer une boucle temps réel.
