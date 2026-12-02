---
id: configuration
title: Encodages et configuration du réseau
description: Choisir des dimensions, encodages, activations et nombres de réseaux valides.
section: Manuel
order: 2
parent: overview
sourceRevision: 1
---

## Configurer les caractéristiques d’entrée {#encodings}

Incluez `cynnl/core/config.hpp`. `EncodingConfig` propose des constructeurs pour Identity, Frequency, TriangleWave, OneBlob, SphericalHarmonics, Grid2D, HashGrid3D et Composite. Les propagations avant/arrière prennent en charge les dérivées des entrées ; les grilles entraînables accumulent aussi les gradients des paramètres.

| Constructeur | Entrées et paramètres |
| --- | --- |
| `makeIdentity(dim)` | Dimension d’entrée positive |
| `makeFrequency(dim, numFreqs, includeId)` | 1 à 32 fréquences |
| `makeTriangleWave(dim, numFreqs, includeId)` | 1 à 32 fréquences |
| `makeOneBlob(dim, numBins)` | 2 à 128 intervalles |
| `makeSphericalHarmonics(degree, normalize)` | Direction 3D ; degré 2, 3 ou 4 donnant 4, 9 ou 16 coefficients |
| `makeGrid2D(levels, features, baseRes, scale)` | 2D ; 1 à 32 niveaux ; 1, 2, 4 ou 8 caractéristiques par niveau |
| `makeHashGrid3D(levels, features, baseRes, scale, log2Size)` | 3D ; mêmes choix de niveaux/caractéristiques ; logarithme de taille de hachage de 4 à 24 |

Fournissez des coordonnées cohérentes avec la normalisation de votre scène ; les grilles s’emploient normalement dans un domaine unité. Ne mélangez pas des coordonnées d’entraînement en espace monde et des coordonnées d’inférence normalisées différemment.

## Combiner des entrées hétérogènes {#composite}

Cette disposition de sept composantes utilise la position au décalage 0, la direction au décalage 3 et un scalaire au décalage 6 :

```cpp
cynnl::NetworkConfig cfg;
cfg.encoding = cynnl::EncodingConfig::makeComposite(7, {
    {0, cynnl::EncodingConfig::makeHashGrid3D(12, 2, 16, 1.4f, 14)},
    {3, cynnl::EncodingConfig::makeSphericalHarmonics(3, true)},
    {6, cynnl::EncodingConfig::makeOneBlob(1, 8)}
}, true);
```

Les décalages des tranches visent les entrées brutes. Le dernier booléen aligne la sortie concaténée sur 16 éléments. Utilisez `computeEncodingOutputDim()` ou `encodedDim()` du réseau créé plutôt que de deviner le remplissage.

## Définir la topologie et la sortie {#mlp}

`MlpConfig.hiddenWidth` accepte 16/32/64/128, `hiddenLayers` accepte 1 à 6 et `outputDim` accepte 1 à 128. Les activations cachées et de sortie sont indépendantes : None, ReLU, LeakyReLU, HardSwish, SiLU, Sigmoid, Softplus et SafeExp. SafeExp borne l’exposant avec `safeExpMaxLog` pour produire une sortie HDR positive. Choisissez les activations selon la plage des cibles.

`NetworkConfig.networkCount` regroupe des paramètres indépendants de même topologie. La méthode CPU `inferMultiNetwork()` choisit un identifiant par échantillon ; les autres appels choisissent un réseau pour tout un lot. Les identifiants commencent à zéro et restent inférieurs à `networkCount`.

## Valider avant l’allocation {#validation}

Appelez `validateEncodingConfig()`, `validateMlpConfig()` ou `validateNetworkConfig()` et inspectez `Status.message`. La création valide aussi la configuration. Les API CPU et Vulkan renvoient `Result<T>` : testez-le avant `.value()`. Une configuration valide n’établit pas la compatibilité GPU coopérative ; [inspectez le backend actif](doc:vulkan#backends).
