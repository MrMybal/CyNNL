---
id: serialization
title: Sauvegarder et restaurer les réseaux
description: Utiliser le conteneur .cynnl versionné et choisir le contenu des sauvegardes.
section: Manuel
order: 6
parent: overview
sourceRevision: 1
---

## Sauvegarder un état {#save}

`CpuNetwork::save(path, flags)` renvoie un `Status` ; contrôlez-le avant d’annoncer la sauvegarde. `SaveFlags::Default` inclut les poids FP32, FP16, INT8 et EMA ainsi que les paramètres d’encodage. `SaveFlags::FullWithOptim` ajoute l’état de l’optimiseur pour poursuivre l’entraînement.

```cpp
auto status = net.save("model.cynnl", cynnl::SaveFlags::FullWithOptim);
if (!status) {
    std::cerr << status.message << '
';
    return 1;
}
auto restored = cynnl::CpuNetwork::load("model.cynnl");
if (!restored) {
    std::cerr << restored.status().message << '
';
    return 1;
}
```

Ce fragment poursuit une application disposant d’un `CpuNetwork net` et des en-têtes de flux standard. Les chemins sont résolus par le processus hôte. Séparez les gros modèles entraînés du suivi des sources par défaut.

## Sérialisation mémoire et disposition {#format}

Incluez `cynnl/core/serializer.hpp` pour `serializeNetwork()` et `deserializeNetwork()`, qui utilisent des vecteurs/spans d’octets. Le format v1 comporte un en-tête de 64 octets et des sections alignées sur 64 octets : META, ENCD, MLPC, W32M, W16I, W8QT, WEMA, EPRM, EEMA et OPTM. Les entrées de sections décrivent décalages, tailles et sommes de contrôle.

CRC32 détecte les corruptions accidentelles ; ce n’est pas un mécanisme d’authenticité. Conservez les validations de version et de taille au chargement. Une sauvegarde d’entraînement doit contenir les paramètres et états requis pour votre reprise, pas seulement une représentation d’inférence.

## Modèles Vulkan {#gpu}

Utilisez un réseau CPU compatible comme passerelle : [relisez les poids GPU](doc:vulkan#weights), sauvegardez-le, rechargez-le ensuite et transférez-le dans un réseau Vulkan correspondant. Synchronisez les commandes en cours avant les transferts. Le format ne sauvegarde ni handles de périphérique Vulkan, ni ensembles de descripteurs, ni tampons de commandes.
