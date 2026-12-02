---
id: licensing
title: Licences et distribution
description: Distinguer la licence de la bibliothèque des composants de compilation et du lecteur.
section: Manuel
order: 9
parent: overview
sourceRevision: 1
---

## CyNNL {#project}

CyNNL est sous licence MIT. Conservez la mention de copyright et l’autorisation dans les copies redistribuées ou portions substantielles. Le fichier LICENSE du dépôt contient les conditions complètes. La licence d’une dépendance ne remplace pas celle de l’application hôte.

## Dépendances {#dependencies}

Le runtime CPU utilise la bibliothèque standard C++ et les threads. doctest sert aux tests. Vulkan-Headers et volk appartiennent à la compilation Vulkan optionnelle. Slang compile les shaders pendant la construction ; conservez les notices des composants fournis si vous redistribuez cette chaîne d’outils.

CyDoc 0.2.0 fournit ce lecteur. Son paquet utilise marked, Prism et esbuild pour la compilation, la coloration et l’assemblage ; ils n’ajoutent aucune dépendance au runtime neuronal C++. Le manuel n’active aucun module média optionnel et ne nécessite pas Three.js. Les textes de licence se trouvent dans `DocData/assets/licenses/` à côté du lecteur. Distribuez le dossier Documentation complet.

[Sources et licence de CyNNL](https://github.com/MrMybal/CyNNL) · [Sources de CyDoc](https://github.com/MrMybal/CyDoc)
