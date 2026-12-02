# CyNNL 0.2.0

[English](VERSION.md) · [README](README.fr.md)

Cet état des sources utilise la version **0.2.0** déclarée par CMake. Il n’établit aucun statut stable, alpha ou bêta ni aucune release binaire. CyDoc **0.2.0** est une dépendance documentaire distincte.

## Nouveautés de la 0.2.0

- **Inférence fusionnée en une passe (`Encodage + MLP`)** : nouveaux kernels Slang fusionnés pour `GpuCoopVec`, `GpuCoopMat`, `GpuFp16` et `GpuDp4a` ainsi que tables `half2` FP16 compactes pour `HashGrid3D`/`Grid2D` synchronisées de manière sparse en fin de pas Adam/EMA (`enableFusedInference = true` par défaut ; `recordEncode` et `recordInferMlpOnly` conservés).
- **Séparation `maxInferBatchSize` / `maxTrainBatchSize`** : dans `VkNetworkCreateInfo` (repli automatique sur `maxBatchSize` si `0` pour une rétrocompatibilité totale), réduisant l’empreinte VRAM 1440p/4K de plusieurs centaines de Mo à quelques Mo.
- **Accesseurs `BufferSlice` lecture seule zéro-copie** : `VkNetwork` expose directement les buffers GPU vivants (poids online / EMA) ainsi que `cynnlEncodeHashGrid3DFp16` / `cynnlEncodeCompositeFp16` pour les shaders Slang inline (`import cynnl;` / `import cynnl_coopvec;`).
- **Intégration `add_subdirectory()` native & `VkNetwork()` out-of-line** : `${PROJECT_SOURCE_DIR}` partout dans CMake, exposition de `CYNNL_PUBLIC_SLANG_DIR`, désactivation automatique des tests/benchmarks en sous-projet et constructeur par défaut `VkNetwork::VkNetwork()` défini dans le `.cpp` (évite MSVC C2027/C2338).

## Contenu

- Référence CPU C++20 avec encodages graphiques, petits MLP, entraînement, EMA, QAT et sauvegarde `.cynnl`.
- Runtime Vulkan/Slang optionnel avec backends d’inférence/entraînement selon les fonctionnalités disponibles, enregistrement direct/indirect et modules utilisables dans les shaders.
- Presets CMake, tests CPU/Vulkan, benchmark GPU et documentation anglaise/française.

## Limites connues

- L’hôte crée le périphérique Vulkan, active les fonctionnalités requises et gère la soumission, la synchronisation et la durée de vie du périphérique.
- Les backends coopératifs exigent du matériel et des dimensions compatibles ; une demande peut utiliser un backend de repli. Les vecteurs coopératifs et INT8 servent à l’inférence, sans moteur d’entraînement distinct.
- Les modes CPU FP16 et INT8 émulent la précision d’inférence sans matériel GPU.
- Aucun paquet CMake installé ni binaire précompilé n’est fourni ici ; intégrez les sources avec `add_subdirectory`.
- La CI cible Windows et Linux. Validez directement les autres plateformes et périphériques. Les benchmarks décrivent une configuration et ne prédisent pas les performances sur d’autres machines.

## Problèmes

Cet état des sources ne contient pas de liste maintenue de chaque bug. Consultez ou signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNNL/issues), en indiquant votre configuration et le backend actif.
