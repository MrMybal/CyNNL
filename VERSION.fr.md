# CyNNL 0.4.2

[English](VERSION.md) · [README](README.fr.md) · [Guide de migration](docs/migration-0.4.fr.md) · [Manifeste de construction](docs/BuildManifest.fr.md)

Cet état des sources utilise la version **0.4.2** déclarée par CMake et exposée par l’en-tête généré `<cynnl/version.hpp>` (`CYNNL_VERSION`, `cynnl::kVersionString`). Il n’établit aucun statut stable, alpha ou bêta ni aucune release binaire. CyDoc **0.2.0** est une dépendance documentaire distincte.

La 0.4.0 prépare CyNNL pour un moteur qui compile ses sources et possède le GPU : Cyngine et son moteur de rendu Cyveyl 2.3.0 (fiche de passation « Bibliothèques neuronales »). La plupart des changements sont additifs ; ce qui peut casser une construction 0.3 est listé dans [Ruptures](#ruptures) et dans le [guide de migration](docs/migration-0.4.fr.md). Les notes des versions précédentes sont dans l’historique git.

## Non publié

- `HeadlessHost` laissait vivre son objet de messages de validation quand un autre hôte avait été créé
  après lui sans validation : le pointeur global de la fonction était alors nul. La fonction vient
  maintenant de l’instance.
- `HeadlessHostOptions::scalarBlockLayout` (nouveau, éteint par défaut) active cette fonction de l’appareil
  pour les programmes d’une bibliothèque bâtie sur CyNNL. CyNDL et CyNDO s’en servent.

## Changements de la 0.4.2

Corrections de l’audit du 2026-12-22. L’API ne fait que s’étendre et les fichiers `.cynnl` valides se
chargent comme avant.

- **B1, une sauvegarde qui échoue n’efface plus le fichier précédent** : `saveNetworkToFile` /
  `CpuNetwork::save` supprimait la cible quand le renommage échouait, puis réessayait ; si le second
  essai échouait aussi, le modèle précédent était perdu. La cible n’est plus que remplacée, en une
  seule étape. Le fichier temporaire a un nom propre à chaque sauvegarde (`<chemin>.<unique>.tmp`, et
  non plus `<chemin>.tmp`) : des sauvegardes simultanées vers un même chemin ne se gênent plus. Sous
  Windows, un fichier tenu par un autre programme est réessayé pendant une demi-seconde environ
  avant de rendre `IoError`. Sous Windows, une cible en lecture seule est maintenant laissée telle
  quelle (`IoError`) ; elle était effacée puis réécrite.
- **B2, l’entraînement CPU des grandes grilles est reproductible** (règle aussi A1) : au-delà de
  32 Mio de tampons de gradients par fil (524 288 paramètres de grille avec 16 fils), les niveaux
  restants d’une grille étaient additionnés par des atomiques, dans un ordre qui changeait à chaque
  exécution. Ils le sont maintenant dans l’ordre des échantillons, avec les bits d’un seul fil, à
  peu près à la même vitesse. Les résultats ne changent que pour ces grilles, qui ne donnaient
  jamais deux fois le même ; tout le reste garde ses bits.
- **O1, inférence CPU 2 à 8 fois plus rapide, nouveaux bits de référence** : les sommes
  matrice-vecteur passent par 8 voies fixes (SSE2 sur x64, NEON sur ARM64 : sans option ni
  détection) toujours réduites dans le même ordre. Un fil, 4 couches cachées ReLU (MSVC, Ryzen 9
  7900X) : 2,3 fois plus rapide avec 32 neurones, 3,7 avec 64, 7,8 avec 128. **Les derniers bits des résultats CPU, inférence
  et entraînement, changent une fois** : sur la référence enregistrée (48 valeurs), 9 valeurs bougent
  de 1 ulp (1,1e-7 en relatif). Les résultats GPU ne changent pas.
- **Les résultats CPU sont les mêmes sous Windows et Linux** : `exp`, `sin`, `cos` et `pow` ne
  viennent plus de la bibliothèque C, dont les derniers bits diffèrent, et CyNNL est compilé avec
  `-ffp-contract=off`. Des sommes de contrôle des activations, des encodages, de l’entraînement et de
  l’inférence sont maintenant testées. Les résolutions de grille ne changent pas.
- **O2, l’entraînement CPU ralentit beaucoup moins avec la taille de la grille** : l’optimiseur, l’EMA,
  le contrôle des gradients finis et les remises à zéro passent par tous les fils, et Adam par 4 voies.
  Chaque paramètre est mis à jour seul : mêmes bits, quel que soit le nombre de fils. Adam sur
  4 millions de paramètres : 10,8 → 1,7 ms (un fil : 4,8 ms) ; un pas de 4 096 échantillons sur une
  grille de 12,3 millions de paramètres : 83 → 34 ms (24 fils, B2 et O1 compris).
- **Les moments trop petits pour un flottant normal sont mis à zéro** (Adam et SGD, CPU) : ceux des
  cases de grille que plus aucun échantillon ne touche restaient pour toujours sur un tel nombre, ce
  qui rendait le pas jusqu’à 2,6 fois plus lent. Les paramètres ne bougent pas ; seuls les moments
  enregistrés peuvent différer, de moins de 1,2e-38.
- **B3, la décroissance des poids ne touche plus les grilles sur CPU** : `OptimizerConfig::weightDecay` ne
  s’applique qu’aux poids du MLP, comme toujours sur GPU. Avec Adam et les valeurs par défaut (1e-6 × 1e-2),
  elle n’avait aucun effet ; avec 1e-2, une valeur de grille qu’aucun échantillon ne touche perdait 10 %
  en 1 000 pas.
- **B4, des réseaux créés ensemble partent chacun de leur propre grille** : la grille initiale du réseau n
  était celle du réseau 0 décalée de n valeurs. **Les grilles initiales des réseaux 1, 2… changent** (CPU
  et GPU) ; le réseau 0, donc toute configuration à un seul réseau, garde ses bits, comme les poids du MLP.
- **B5, un gradient énorme ne fige plus de poids** : un gradient fini mais supérieur à 1,8e19 rendait
  infini le second moment d’Adam, et le poids ne bougeait plus jamais. Un pas dont un gradient dépasse
  `kMaxGradient` (1e18 une fois divisé par l’échelle de perte) est maintenant refusé en entier, exactement
  comme avec un NaN ou un infini : `false` / `StatusCode::OutOfRange`, échelle de perte réduite si elle est
  dynamique, `skippedSteps` sur GPU. Même règle sur CPU et sur GPU. `applyOptimizerStep` et les fonctions
  Slang `cynnlAdamStep` / `cynnlSgdStep`, qui ne contrôlent rien, bornent le gradient à cette limite.
  Ajouts : `kMaxGradient`, `gradientsUsable()` ; en Slang, `CYNNL_OPTIM_MAX_GRADIENT`,
  `cynnlOptimGradientUsable()`.
- **B6, les poids non finis sont refusés** : un fichier `.cynnl` avec un NaN ou un infini dans ses poids,
  ses paramètres d’encodage ou son état d’optimiseur se chargeait sans erreur. Il est maintenant refusé
  (`InvalidFormat`, avec le nom de la section). Enregistrer un tel réseau est refusé aussi
  (`InvalidArgument`) : un entraînement qui a divergé ne remplace plus le dernier bon fichier. Le format ne
  change pas ; un fichier valide se charge comme avant. Sans poids FP32, les poids FP16 au-delà de 65 504
  sont refusés.
- **B7, les entrées énormes ne donnent plus de NaN** : l’onde triangulaire multiplie son entrée par 2^k,
  ce qui débordait (3e38 : 7 sorties sur 8 en NaN) ; son entrée est maintenant bornée à ±2^24, au-delà de
  quoi tout flottant est un entier, de phase nulle : aucun résultat fini ne change. Les harmoniques
  sphériques sans normalisation avaient le même défaut dès 3e13 environ ; leur entrée, censée être un
  vecteur unitaire, est bornée à ±2^40. CPU et shaders.
- **B8, documenté** : les chemins coopératifs (`GpuCoopMat`, `GpuCoopVec`, les évaluateurs inline CoopVec)
  calculent la dernière couche en demi-précision : une sortie supérieure à 65 504 y est infinie, et juste
  ailleurs. Le chemin utilisé dépend du GPU : garder les cibles d’entraînement en dessous, ou imposer un
  autre chemin. `cynnl/vk/network.hpp` et `docs/inline-eval.fr.md` le disent, et un test le vérifie.
- **B9, une grille à une caractéristique ne décale plus les grilles suivantes (FP16, GPU)** : une grille à
  `featuresPerLevel = 1` et au nombre de valeurs impair fait commencer la suivante au milieu d’un mot de
  32 bits, ce que les lectures FP16 ignoraient : sorties fausses de l’inférence fusionnée, sur tous les
  chemins. Ces grilles sont maintenant lues valeur par valeur ; la disposition des paramètres ne change pas.
- **Fichiers en commun** (nouveau, `cynnl/core/file_io.hpp`) : la sauvegarde sûre de B1 est publique,
  `writeFileAtomically()`, avec `readWholeFile()` et les contrôles d’une table de sections qui ne peuvent pas
  déborder, `rangeWithin()`, `fileSection()`, `copySection()`. Les fichiers `.cynnl` et le cache de
  pipelines de `HeadlessHost` s’en servent.
- **Chargeur SPIR-V en commun** : `SpirvLibrary(programs)` sert la table de programmes de n’importe quelle
  librairie, plus seulement celle de CyNNL. Un fichier `.spv` présent mais illisible est maintenant une
  erreur de `loadDirectory()`, et non plus un fichier absent.
- **Import CMake en commun** (nouveau, `cmake/ImportCyNNL.cmake`, aussi dans le paquet installé) :
  `cynnl_import(FOR <librairie> VERSION <x.y.z> VULKAN <bool> DOCTEST <bool>)`. CyNNL n’est ajouté qu’une
  fois, quel que soit le nombre de librairies qui le demandent dans une même compilation. Remplace la copie
  que chaque librairie possède.
- **Grille périodique** (nouveau, à activer) : `EncodingConfig::periodic`, pour Grid2D
  (`makeGrid2D(..., true)`), fait se répéter la grille sans couture, sur CPU, sur tous les chemins GPU et dans
  les évaluateurs inline. Par défaut rien ne change : mêmes résultats, mêmes fichiers. Un réseau à grille
  périodique donne un fichier que la 0.4.1 et les versions précédentes refusent. `EncodingSliceDesc::pad0`
  devient `gridFlags`, en C++ et en Slang (même disposition).

## Changements de la 0.4.1

Demandés par Cyngine (fiche du 2026-12-13 et partie A de l’addenda pour CyNNL 0.4). Additifs : rien
de ce qui se construit contre la 0.4.0 n’a à changer, et aucun résultat numérique ne change.

- **Pipelines construites quand un réseau en a besoin** : `VkNetwork::create` ne construit que les
  pipelines du chemin du réseau (chemin d’inférence, fusionné ou non, entraînement s’il est
  activé) ; un noyau dont seul un autre appel se sert (dispatch indirect, `recordEncode`,
  `recordInferMlpOnly` d’un réseau fusionné…) est construit à son premier usage, avec les mêmes
  bits. 12 → 3 pipelines pour un réseau FP16 en inférence seule sur une RTX 3090, 25 → 10 avec
  l’entraînement. `VkNetwork::builtPipelineCount()`. Ce que coûte une création sans cache, et pourquoi
  un hôte garde `ExternalVkContext::pipelineCache` d’une exécution à l’autre :
  [vk-utilities.fr.md](docs/vk-utilities.fr.md#les-pipelines-et-leur-coût-041).
- **`CYNNL_MLP_FP16_AUTO_WIDTH_LIMIT`** (définition Slang, 128 par défaut) : borne les variantes à
  largeur fixe que tient `cynnlMlpEvalFp16Auto` ; un shader de l’hôte dont les réseaux font 64 de
  large au plus passe 64 (traceur de Cyngine : 1,35 → 0,87 Mo de SPIR-V). Les réseaux plus larges
  passent par l’évaluateur dynamique, mêmes bits.
- **Hôte de test** : `HeadlessHostOptions::pipelineCacheFile` (`CYNNL_VK_PIPELINE_CACHE`) garde les
  pipelines compilées dans un fichier ; `shaderSource` / `spirvDirectory` (`CYNNL_VK_SPIRV_DIR`)
  donnent les programmes de CyNNL à une construction sans SPIR-V embarqué. `externalContext()` porte
  maintenant les deux.
- **Tests** : un seul point d’accès aux programmes de test (`testSpirv(nom)` dans
  `tests/vulkan/test_programs.cpp`, lus depuis des fichiers ; la liste est dans le manifeste) ; le
  remplacement des `operator new` / `delete` globaux est dans un fichier à part
  (`tests/cpu/alloc_counter_new_delete.cpp`) derrière `tests/cpu/alloc_counter.hpp` ; les
  allocateurs de test se construisent pour Android sous l’API 28 (`posix_memalign`). Nouveaux cas
  Vulkan : la borne de largeur, les pipelines d’un réseau, le cache et le dossier SPIR-V de l’hôte
  de test (60 cas).

## Nouveautés de la 0.4.0

### Rien qui bloque dans une image

- Chaque transfert synchrone a une forme `record…` enregistrée dans la liste de commandes de l’hôte, avec une zone de transit que l’hôte possède (`StagingRange`) : `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordReinitialize`, `recordUploadMlpLayer`, `recordTrainStateReadback` + `decodeTrainState`. Les formes synchrones reposent sur le même code et donnent les mêmes bits.
- Poids gelés : `setWeightsFrozen(true)` fait que chaque appel d’entraînement n’enregistre rien (les sorties de la passe avant restent écrites), pour des images reproductibles ; `recordReinitialize(cmd, staging, seed)` ramène à un état connu.

### Le moteur possède les fils, la mémoire et les shaders

- `IParallelExecutor` / `setParallelExecutor` : le chemin processeur tourne sur les fils de l’hôte et n’en crée aucun ; `shutdownThreadPool()` libère le pool propre à CyNNL.
- `setHostAllocator` fait passer la mémoire processeur de longue durée (`cynnl::Vector<T>`, `HostAllocated`), avec `hostMemoryStats()`. `ExternalVkContext::allocationCallbacks` est donné à chaque création et destruction Vulkan ; `VkContext::deviceMemoryStats()` et `VkNetwork::allocatedDeviceMemoryBytes()` donnent la mémoire GPU.
- Aucune compilation de shader à l’exécution et aucun SPIR-V embarqué obligatoire : `SpirvLibrary` charge les programmes depuis un dossier ou la mémoire (`ExternalVkContext::shaderSource`) ; `spirvPrograms()` et `src/vk/programs.inc` en donnent la liste ; `CYNNL_EMBED_SPIRV=OFF` construit `cynnl_vk` sans eux.
- Les en-têtes Vulkan et volk sont ceux de Cyveyl (1.4.350, `VK_NO_PROTOTYPES`), dans `third_party/` ; rien n’est téléchargé à la configuration.

### Deux chemins à l’exécution, une interface en ligne

- Le chemin suit ce que le périphérique a **activé** (jamais le fabricant) ; `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` forcent les chemins sans ; `executionBackendName(activeInferBackend())` nomme celui qui sert.
- `cynnlEvalInline(desc, networkId, net, in, out)` existe dans `cynnl_inline_eval` (FP16) et `cynnl_inline_eval_coopvec` (CoopVec quand le réseau a ses poids CoopVec, FP16 sinon) avec la même signature : un shader de l’hôte compilé avec et sans `CYVEYL_COOPVEC=1` ne change rien d’autre. Le réseau arrive en tampons liés (`CynnlInlineBuffers`) ou en adresses (`CynnlInlineAddresses`, `VkNetworkCreateInfo::deviceAddressBuffers`, `inlineInferAddresses`).
- Les modules Slang publics prennent un stockage générique (`ICynnlArray<T>`, `ICynnlBytes`, `CynnlBytesAt`) et compilent avec les options de Cyveyl (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`).

### Images

- `VkNetworkCreateInfo::imageInference` + `recordInferImages` : jusqu’à quatre images d’entrée (RGBA16F, RG16F, R32F…) avec échelle et décalage par canal, une image de sortie, une région quelconque ; identique au bit près à `recordInfer`. `ComputeKernel` lie des images échantillonnées et de stockage (`ComputeKernelDesc::sampledImageCount` / `storageImageCount`).

### Conventions et construction

- Espace, unité, signe et résolution de chaque entrée et sortie sont écrits en tête de `<cynnl/vk/network.hpp>` : CyNNL n’a ni unité ni repère ; l’hôte ramène ses centimètres dans le domaine de chaque encodage.
- `CYNNL_CYNGINE_STRICT` / `CYNNL_CYNGINE_TIER` reproduisent les options de Cyngine et ses quatre paliers ; `scripts/validate_cyngine.py` les construit et les teste sous Windows et Linux (WSL). `docs/BuildManifest.fr.md` liste sources, définitions, programmes de shader, bibliothèques du système et dépendances. Les constructions regroupées (unity) sont supportées.

## Ruptures

1. **`cynnl::Vector<T>` :** les conteneurs de `CpuNetwork` et `OptimizerState::m` / `v` passent par l’allocateur de l’hôte ; le code qui les affecte à un `std::vector` copie explicitement ou prend un `std::span`.
2. **Slang :** `CynnlCoopLayerMeta` passe dans `cynnl_common` (réexporté par `cynnl_coopvec`) ; les fonctions publiques gagnent des génériques de stockage déduits (les appels compilent sans changement).
3. **Exigences du périphérique :** `shaderInt64` (avec `bufferDeviceAddress`) et `shaderStorageImageWriteWithoutFormat` sont demandés ; sans eux, seules les fonctions qui en ont besoin répondent `Unsupported`.
4. **Construction :** `cmake/FetchDeps.cmake` disparaît (dépendances dans `third_party/`).
5. **Pool de fils :** libéré par `shutdownThreadPool()` ou par l’installation d’un exécuteur (il vivait jusqu’à la fin du processus).

Les fichiers `.cynnl` écrits par la 0.3 restent lisibles, et un fichier entraîné sur un chemin se charge sur l’autre.

## Contenu

- Référence CPU C++20 avec encodages graphiques, petits MLP, entraînement, EMA, QAT et sauvegarde `.cynnl`.
- Runtime Vulkan/Slang optionnel avec backends d’inférence/entraînement selon les fonctionnalités disponibles, enregistrement direct/indirect, API d’entraînement en deux temps, entrées et sorties par images, et modules utilisables dans les shaders avec une même interface sur les deux chemins.
- Presets et paquet CMake, tests CPU/Vulkan, benchmark GPU et documentation anglaise/française.

## Limites connues

- L’hôte crée le périphérique Vulkan, active les fonctionnalités requises (voir `queryDeviceRequirements`) et gère la soumission, la synchronisation et la durée de vie du périphérique.
- Sans cache de pipelines, chaque pipeline qu’un réseau construit est compilée par le pilote (quelques secondes chacune, des minutes pour un noyau CoopVec non spécialisé) : garder un `VkPipelineCache` d’une exécution à l’autre et créer les réseaux pendant le chargement ([vk-utilities](docs/vk-utilities.fr.md#les-pipelines-et-leur-coût-041)).
- `recordInferImages` ajoute deux passes de conversion autour de `recordInfer` ; lire des textures sans aucune passe de plus, c’est le chemin en ligne (`cynnlEvalInline` dans le shader de l’hôte).
- La QAT GPU utilise les kernels d’entraînement FP16 (pas de QAT par matrices coopératives).
- Par défaut, les réductions de gradients GPU utilisent des atomiques flottants et ne sont pas reproductibles au bit près d’une exécution à l’autre. `deterministicReductions` rend la perte et les gradients MLP reproductibles ; les gradients des encodages entraînables (grilles) restent atomiques. La référence CPU est déterministe pour un nombre de fils donné, quelle que soit la taille des grilles.
- Les backends coopératifs exigent du matériel et des dimensions compatibles ; une demande peut utiliser un backend de repli. L’inférence par vecteurs coopératifs accepte les largeurs cachées 16, 32, 64 et 128 et jusqu’à 64 sorties. Les vecteurs coopératifs et INT8 servent à l’inférence, sans moteur d’entraînement distinct.
- Les modes CPU FP16 et INT8 émulent la précision d’inférence sans matériel GPU.
- La CI cible Windows et Linux. Validez directement les autres plateformes et périphériques. Les benchmarks décrivent une configuration et ne prédisent pas les performances sur d’autres machines.

## Problèmes

Cet état des sources ne contient pas de liste maintenue de chaque bug. Consultez ou signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNNL/issues), en indiquant votre configuration et le backend actif.
