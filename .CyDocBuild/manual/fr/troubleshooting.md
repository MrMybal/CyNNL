---
id: troubleshooting
title: Dépannage
description: Résoudre les échecs de compilation, backends inattendus et problèmes numériques.
section: Manuel
order: 7
parent: overview
sourceRevision: 1
---

## La compilation échoue {#build}

| Symptôme | Vérification et correction |
| --- | --- |
| Ninja ou compilateur introuvable | Installez Ninja ; sous Windows rouvrez un terminal développeur x64, puis reconfigurez. |
| Échec de téléchargement FetchContent | Vérifiez l’accès aux dépôts/releases GitHub amont. Ne réutilisez un cache de dépendances que s’il correspond aux versions fixées. |
| `slangc` introuvable | Passez `CYNNL_SLANGC_PATH` vers un compilateur existant ou autorisez `CYNNL_FETCH_SLANG`. Le CPU seul n’a pas besoin de Slang. |
| Les tests CPU demandent Vulkan | Configurez `cpu-release` ou définissez `CYNNL_ENABLE_VULKAN=OFF`. |

## Le backend GPU demandé n’est pas actif {#backends}

Inspectez `ctx.capabilities()` et les méthodes de backend actif du réseau. Vérifiez les extensions du pilote, les fonctionnalités activées par l’hôte, le remplissage encodé, la dimension de sortie et les propriétés de matrice coopérative/sous-groupe. Revenez volontairement à FP16 pour isoler le problème. `CYNNL_VK_DEVICE` ne filtre que les tests/benchmarks fournis ; les applications hôtes choisissent leur périphérique physique.

## Les prédictions ou la perte sont inattendues {#numerics}

Vérifiez les tailles des tampons, l’ordre des échantillons/canaux, la normalisation et les identifiants de réseaux. Comparez un petit calcul CPU FP32. Utilisez la même perte et le même état des paramètres, puis distinguez les poids courants de l’EMA. Après modification directe, synchronisez les représentations dérivées. Réduisez le taux d’apprentissage et recherchez les cibles non finies avant d’incriminer la précision. Vérifiez la synchronisation et la soumission avant les relectures GPU.

## Un modèle ne se charge pas {#files}

Lisez `Result.status().message`. Vérifiez que le fichier existe, est complet, utilise un format accepté et n’a pas changé après écriture. Sauvegardez à nouveau depuis un modèle CPU connu plutôt que de contourner les contrôles de taille ou de somme de contrôle.

## Signaler un problème reproductible {#report}

Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNNL/issues). Indiquez la version de CyNNL, le système, le compilateur, le pilote, le backend actif, une configuration minimale et une petite reproduction sans données privées. Distinguez les problèmes de configuration des différences mesurées entre backends.
