# Évaluation inline, optimiseur public et gather GPU (CyNNL 0.3)

*English: [inline-eval.md](inline-eval.md)*

Cette page décrit les ajouts de la 0.3 qui permettent à un moteur hôte d'utiliser un
`VkNetwork` depuis ses propres shaders et kernels :

| Feuille de route | Quoi | C++ | Slang |
|---|---|---|---|
| I6 | Contrat d'inférence inline | `cynnl/vk/inline_eval.hpp` | `cynnl_inline_eval`, `cynnl_inline_eval_coopvec` |
| I8 | Requête de compatibilité inline | `cynnl/vk/inline_eval.hpp` | — |
| N1 | Optimiseur public par paramètre | — | `cynnl_optim` |
| I13 | Échantillonnage GPU dans un réservoir | `cynnl/vk/gather_kernel.hpp` | `cynnlGatherIndex` dans `cynnl_common` |
| I14 | Motif d'épilogue personnalisé | — | votre kernel + `cynnl_inline_eval` |

Tout repose sur l'API publique de `VkNetwork` : aucun état privé n'est lu.

## 1. Contrat d'inférence inline (I6)

### Le descripteur

`InlineEvalDesc` est un bloc de 128 octets composé uniquement de scalaires 32 bits (vérifié par
`static_assert`) : ses dispositions std140, std430 et scalaire sont identiques. Son miroir Slang
est `CynnlInlineEvalDesc` ; il se lie en `ConstantBuffer`, en élément de `StructuredBuffer` ou en
push constants.

| Champ | Signification |
|---|---|
| `version` | `kInlineEvalDescVersion` / `CYNNL_INLINE_EVAL_DESC_VERSION` (1) |
| `inputDim`, `encodedDim`, `paddedEncodedDim`, `outputDim` | dimensions (`paddedEncodedDim` = `encodedDim` arrondi au multiple de 16) |
| `hiddenWidth`, `numLayers` | forme du MLP (`numLayers` = couches cachées + 1) |
| `sliceCount` | entrées du buffer de slices d'encodage aplati |
| `networkCount` | nombre de réseaux du `VkNetwork` |
| `encParamStride`, `mlpParamStride` | éléments par réseau dans les buffers de paramètres d'encodage / MLP |
| `int8WeightByteStride`, `int8ScaleStride` | pas par réseau des buffers DP4a |
| `coopVecWeightByteStride`, `coopVecBiasHalfStride`, `coopVecOptimalLayout` | buffers CoopVec et leur disposition |
| `flags` | `kInlineFlagUseEma`, `kInlineFlagDp4aLive`, `kInlineFlagCoopVecLive`, `kInlineFlagHasEncParams` |
| `activeInferBackend` | backend du chemin batch (information) |
| `leakyAlpha`, `softplusBeta`, `safeExpMaxLog` | paramètres d'activation |

Les offsets par couche restent dans les buffers de descripteurs de couches (`CynnlLayerDesc`,
`CynnlCoopLayerMeta`) que lisent les évaluateurs : le descripteur ne porte que les pas par
réseau. Ces pas sont déduits de la taille des buffers publics (chacun contient `networkCount`
tranches égales) ; `makeInlineEvalDesc` échoue si une taille n'est pas un multiple de
`networkCount`.

### Côté hôte

```cpp
#include "cynnl/vk/inline_eval.hpp"

using namespace cynnl::vk;

// Descripteur dans un petit buffer visible de l'hôte (usages storage + uniform).
auto descBuf = InlineEvalDescBuffer::create(ctx, net, /*useEma=*/true).value();

// Buffers du réseau dans l'ordre documenté, puis le sous-ensemble utile à un évaluateur.
const InlineInferBindings b = inlineInferBindings(net, /*useEma=*/true);
std::vector<BufferSlice> bindings = {descBuf.slice()};
for (const BufferSlice& s : b.forPath(InlinePath::Fp16)) bindings.push_back(s);
bindings.push_back(myInputs);
bindings.push_back(myOutputs);
// ... à lier avec ComputeKernel (cynnl/vk/compute_kernel.hpp) ou vos propres descriptor sets.
```

`InlineBinding` (C++) et `CYNNL_INLINE_BINDING_*` (Slang) indexent la liste complète :

| Indice | Buffer | Type Slang |
|---|---|---|
| 0 `EncodingSlices` | `encodingSlicesBuffer()` | `StructuredBuffer<CynnlEncodingSliceDesc>` |
| 1 `GridLevels` | `gridLevelsBuffer()` | `StructuredBuffer<CynnlGridLevelDesc>` |
| 2 `EncodingParamsFp16` | `encodingParamsHalfBuffer(useEma)` | `ByteAddressBuffer` |
| 3 `MlpLayers` | `mlpLayerDescsBuffer()` | `StructuredBuffer<CynnlLayerDesc>` |
| 4 `MlpFp16` | `mlpFp16WeightsBuffer(useEma)` | `ByteAddressBuffer` |
| 5 `Int8Weights` | `mlpInt8WeightsBuffer(useEma)` | `ByteAddressBuffer` |
| 6 `Int8Scales` | `mlpInt8ScalesBuffer(useEma)` | `StructuredBuffer<float>` |
| 7 `MlpFp32` | `mlpFloatParamsBuffer(useEma)` | `StructuredBuffer<float>` |
| 8 `CoopLayers` | `mlpCoopVecLayerDescsBuffer()` | `StructuredBuffer<CynnlCoopLayerMeta>` |
| 9 `CoopWeights` | `mlpCoopVecWeightsBuffer(useEma)` | `ByteAddressBuffer` |
| 10 `CoopBiases` | `mlpCoopVecBiasesBuffer(useEma)` | `ByteAddressBuffer` |

`forPath()` conserve cet ordre relatif : FP16 = 0-4 ; DP4a = 0-3, 5, 6, 7 ; CoopVec = 0-2, 8, 9,
10. Ce sont des indices de liste, pas des numéros de binding Vulkan : la disposition est la vôtre.

### Côté shader

```slang
import cynnl;   // ré-exporte cynnl_inline_eval (évaluateurs FP16 + DP4a)

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gMlpFp16;

float3 shadeWithNetwork(float3 pos, float3 dir, uint networkId) {
    CynnlInlineEvalDesc desc = gDesc[0];
    float inVec[CYNNL_MAX_HIDDEN];
    inVec[0] = pos.x; inVec[1] = pos.y; inVec[2] = pos.z;
    inVec[3] = dir.x; inVec[4] = dir.y; inVec[5] = dir.z;
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, networkId, gSlices, gGridLevels, gEncParamsFp16, gLayers, gMlpFp16,
                        inVec, outVec);
    return float3(outVec[0], outVec[1], outVec[2]);
}
```

| Fonction | Module | Prérequis |
|---|---|---|
| `cynnlEvalInlineFp16(desc, networkId, slices, levels, encFp16, layers, mlpFp16, in, out)` | `cynnl_inline_eval` | tout GPU Vulkan 1.3 |
| `cynnlEvalInlineDp4a(desc, networkId, slices, levels, encFp16, layers, int8W, int8S, mlpFp32, in, out)` | `cynnl_inline_eval` | compiler avec la capability `sm_6_4` (SPIR-V 1.6), GPU DP4a |
| `cynnlEvalInlineCoopVec(desc, networkId, slices, levels, encFp16, coopLayers, coopW, coopB, in, out)` | `cynnl_inline_eval_coopvec` | capability `spvCooperativeVectorNV`, `VK_NV_cooperative_vector` |
| `cynnlInlineEncodeFp16(desc, networkId, slices, levels, encFp16, in, enc)` | `cynnl_inline_eval` | encodage seul |

Elles appellent les fonctions publiques existantes (`cynnlEncodeCompositeFp16`,
`cynnlMlpEvalFp16Auto`, `cynnlMlpEvalDp4aAuto`, `cynnlMlpEvalCoopVec`) avec les offsets du
descripteur : l'arithmétique est exactement celle des kernels batch fusionnés.

### Fraîcheur des buffers et barrières

* Chaque `recordTrainStep*` / `recordTrainBackward*` laisse les buffers FP16 d'encodage et de MLP
  (maîtres et EMA) à jour à son retour.
* Les buffers INT8 ne sont re-quantifiés que si `activeInferBackend() == GpuDp4a`
  (`kInlineFlagDp4aLive`) ; les buffers CoopVec ne sont re-synchronisés que si le réseau les
  maintient (`activeInferBackend()` vaut `GpuCoopVec` ou `GpuCoopMat`, ou `activeTrainBackend()`
  vaut `GpuCoopMat` : `kInlineFlagCoopVecLive`). `uploadFromCpu()` rafraîchit tous les formats.
* Les appels `VkNetwork::record*` commencent par leur propre barrière d'entrée, mais votre passe
  inline doit poser la sienne après eux : `COMPUTE_SHADER / SHADER_STORAGE_WRITE` →
  `<votre étage> / SHADER_STORAGE_READ`, par exemple :

```cpp
net.recordTrainStep(cmd, trainIn, trainTargets, n);
ctx.memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
// ... dessin avec l'évaluateur inline
```

(`ctx.barrierComputeToCompute(cmd)` suffit pour un consommateur compute.)

### Parité

`tests/vulkan/test_v03_inline_eval.cpp` compare `recordInfer` à des kernels clients
(`tests/vulkan/shaders/inline_eval_*_test.slang`) sur plusieurs réseaux, poids EMA et bruts,
après un entraînement GPU enregistré dans le même command buffer. Tolérance, en
`max |a - b| / max(1, |a|, |b|)` : 1e-4 en FP16 et CoopVec, 1e-3 en DP4a (un ulp peut faire
basculer un arrondi INT8). Sur une RTX 3090 les résultats sont identiques au bit près.

### Évaluateurs à largeur cachée fixe (P1)

`cynnl_mlp_inline` propose aussi des variantes des évaluateurs FP16 et DP4a spécialisées pour une
largeur cachée connue à la compilation, et des aiguilleurs qui en choisissent une d'après une
largeur connue à l'exécution :

| Fonction | Rôle |
|---|---|
| `cynnlMlpEvalFp16W<W>(numLayers, mlpOffset, layers, mlpFp16, act, buf)` | FP16, largeur cachée `W` |
| `cynnlMlpEvalDp4aW<W>(numLayers, int8WOffset, int8SOffset, biasOffset, layers, int8W, int8S, mlpFp32, act, buf)` | DP4a, largeur cachée `W` |
| `cynnlMlpEvalFp16Auto(hiddenWidth, ...)` / `cynnlMlpEvalDp4aAuto(hiddenWidth, ...)` | `switch` sur `hiddenWidth` jusqu'à `CYNNL_MLP_FP16_AUTO_MAX_WIDTH` (128) / `CYNNL_MLP_DP4A_AUTO_MAX_WIDTH` (64), évaluateur dynamique sinon |
| `cynnlMlpFp16FixedWidthOk(hiddenWidth, numLayers, mlpOffset, layers)` / `cynnlMlpDp4aFixedWidthOk(hiddenWidth, numLayers, layers)` | préconditions des variantes |
| `cynnlMlpIsFixedWidth(hiddenWidth)` | `hiddenWidth` est un `W` valide |

`W` vaut 16, 32, 48, 64, 80, 96, 112 ou 128 (toutes les largeurs acceptées par `VkNetwork`). Les
activations cachées vivent dans des tableaux `float[W]` indexés uniquement par des constantes,
donc en registres, et les boucles sur un vecteur caché sont déroulées ; la première couche
(largeur d'entrée dynamique) et la couche de sortie (largeur de sortie dynamique) gardent une
boucle dynamique de ce côté. Les opérations sont celles de `cynnlMlpEvalFp16` /
`cynnlMlpEvalDp4a`, dans le même ordre : les sorties sont identiques au bit près
(`tests/vulkan/test_v03_mlp_fixed_width.cpp` le vérifie pour chaque largeur). Seul
`buf[0, outputDim)` est défini au retour.

Une variante ne s'applique que si les descripteurs de couches correspondent à `W`
(`numLayers >= 2`, couches cachées `W -> W`, lignes FP16 commençant sur un demi pair, pas de ligne
INT8 égal à `W`) ; les aiguilleurs `Auto` le vérifient avec `cynnlMlp*FixedWidthOk` et se
rabattent sinon sur les évaluateurs dynamiques, dont la signature ne change pas. Tout `VkNetwork`
remplit ces conditions. Les kernels d'inférence des backends `GpuFp16` et `GpuDp4a` (fusionnés et
non fusionnés) ainsi que `cynnlEvalInlineFp16` / `cynnlEvalInlineDp4a` passent par les aiguilleurs
(`desc.hiddenWidth`, ou `layers[0].outDim` dans les kernels batch).

Coût : un shader qui appelle un aiguilleur contient toutes les variantes de son `switch` (environ
230 Ko de SPIR-V en FP16 et 170 Ko en DP4a au lieu de 10 à 15 Ko ; slangc met 1 à 2 s au lieu de
0,3 s ; sur une RTX 3090, le pilote compile les quatre kernels batch FP16 / DP4a en 2,6 s environ
au lieu de 0,5 s à la création du premier `VkNetwork`, puis les sert depuis son cache de shaders),
et le pilote alloue les registres pour la variante la plus gourmande, ce qui réduit
l'occupation pour toutes les largeurs. Avec les variantes 80 à 128, les kernels DP4a exécutaient
les largeurs 16 et 32 de 10 à 30 % plus lentement que l'évaluateur dynamique, d'où la limite de 64
de l'aiguilleur DP4a ; les kernels FP16 gagnent à toutes les largeurs. Appelez directement
`cynnlMlpEvalFp16W<W>` / `cynnlMlpEvalDp4aW<W>` si la largeur est fixe dans votre shader : seule
cette variante est compilée.

Sur une RTX 3090 (médiane de 3 exécutions, `cynnl-bench --sections=infer,fused --backends=fp16,dp4a`) :

| MLP seul (`recordInferMlpOnly`, 3,68 M échantillons) | FP16 | DP4a |
|---|---|---|
| 3x16 | 2,87 -> 2,35 ms (1,2x) | 3,26 -> 2,80 ms (1,2x) |
| 2x32 | 9,23 -> 6,95 ms (1,3x) | 7,52 -> 5,69 ms (1,3x) |
| 3x48 | 35,7 -> 16,8 ms (2,1x) | 17,1 -> 11,7 ms (1,5x) |
| 3x64 | 96,7 -> 30,8 ms (3,1x) | 25,9 -> 18,1 ms (1,4x) |
| 4x64 | 134 -> 44,2 ms (3,0x) | 39,8 -> 21,1 ms (1,9x) |
| 3x128 | 705 -> 101 ms (7,0x) | 56,0 -> 95,9 ms (0,6x, évaluateur dynamique) |

| `recordInfer` fusionné (3,68 M échantillons) | FP16 | DP4a |
|---|---|---|
| NRC Ultra (HashGrid + SH + OneBlob -> 4x64) | 137 -> 53,2 ms (2,6x) | 36,8 -> 18,0 ms (2,0x) |
| NRC Lite (TriangleWave + SH -> 2x32) | 8,85 -> 10,2 ms (0,87x) | 5,77 -> 4,40 ms (1,3x) |
| NTC 2D (Grid2D -> 3x64) | 79,2 -> 22,3 ms (3,6x) | 21,7 -> 11,2 ms (1,9x) |

Les deux ralentissements venaient de l'allocation de registres décrite plus haut : le réseau DP4a
de largeur 128 gardait l'évaluateur dynamique mais partageait le kernel avec les variantes jusqu'à
64, et le kernel FP16 fusionné d'un petit réseau limité par l'ALU (NRC Lite) perdait de
l'occupation à cause de la variante de largeur 128. `VkNetwork` les supprime désormais : ses
kernels batch lisent la largeur cachée dans la constante de spécialisation 0
(`ComputeKernelDesc::specializationConstants`), si bien que le pilote réduit le `switch` à une
seule variante et dimensionne les registres pour elle. Les kernels DP4a sont toujours spécialisés
et aiguillent alors sur toutes les largeurs (`cynnlMlpEvalDp4aAutoUpTo(hiddenWidth, maxAutoWidth,
...)`, la forme bornée de `cynnlMlpEvalDp4aAuto`) ; les kernels FP16 ne sont spécialisés que
jusqu'à la largeur 32, car un kernel FP16 spécialisé était environ 2 fois plus lent à partir de la
largeur 48 sur la RTX 3090. Mesuré face aux kernels non spécialisés dans les mêmes conditions (GPU
chargé par un autre processus, donc des temps absolus plus élevés que ci-dessus) : DP4a 3x128
1,7x, FP16 3x16 4,5x, NRC Lite FP16 fusionné 10,2 -> 5,3 ms, et aucune largeur plus lente. Faites
de même dans vos kernels avec `[vk::constant_id(N)] const uint` quand un pipeline sert un seul
réseau.

## 2. Requête de compatibilité (I8)

```cpp
const InlineCompatibility c = queryInlineCompatibility(cfg, ctx.capabilities());
if (!c.coopVec.supported) {
    log("Chemin inline CoopVec indisponible : %s", c.coopVec.reason.c_str());
}
const bool dp4aOk = supportsInlineBackend(ExecutionBackend::GpuDp4a, ctx.capabilities());
```

Limites vérifiées (la première qui échoue devient `reason`) :

* tous les chemins : configuration valide (`validateNetworkConfig`), `inputDim`, dimension
  encodée, `hiddenWidth` et `outputDim` <= 128 (`CYNNL_MAX_HIDDEN`), au plus 6 couches cachées,
  support FP16 du GPU ;
* DP4a : `VK_KHR_shader_integer_dot_product` ;
* CoopVec : `VK_NV_cooperative_vector`, `outputDim <= 64`, dimension encodée arrondie à 16
  <= 128, `hiddenWidth` dans {16, 32, 64, 128} (les instanciations de `cynnlMlpEvalCoopVec`) ;
  `coopVecOptimalLayout` indique si le GPU propose la disposition InferencingOptimal.

`supportsInlineBackend()` vaut vrai pour `GpuFp16`, `GpuDp4a` et `GpuCoopVec` quand le GPU a la
fonctionnalité ; `GpuCoopMat` (coopératif au niveau du subgroup, pas par thread), `CpuRef` et
`Auto` n'ont pas d'évaluateur inline.

Les évaluateurs CoopVec, comme les chemins `GpuCoopVec` et `GpuCoopMat`, calculent la dernière couche en
demi-précision : une sortie supérieure à 65 504 y devient infinie, alors qu'elle est juste avec les
évaluateurs FP16 et DP4a. Mettre les cibles d'entraînement à une échelle qui garde les sorties en dessous
(exposition, logarithme), ou s'en tenir à ces derniers.

## 3. Module d'optimiseur public (N1)

`shaders/public/cynnl_optim.slang` (ré-exporté par `cynnl`) reproduit l'arithmétique par
paramètre du kernel d'optimisation GPU de CyNNL, documentée comme identique à
`cynnl::stepOptimizer` / `cynnl::updateEma` sur le CPU :

* gradients divisés par l'échelle de loss : `g = grad * (1 / max(lossScale, 1e-12))` ;
* Adam : correction de biais à partir du nombre de pas (`bc = max(1 - beta^t, 1e-12)`), epsilon
  hors de la racine, décroissance découplée `p *= 1 - lr * wd` là où le masque est actif ;
* SGD + momentum : décroissance L2 couplée `g += wd * p` là où le masque est actif ;
* EMA `e = beta e + (1 - beta) p`, avec `beta = min(decay, (1 + t) / (10 + t))` quand le warmup
  avec correction de biais est actif.

```slang
import cynnl_optim;

[[vk::push_constant]] ConstantBuffer<MyPC> pc; // uint count, uint step, float lossScale, CynnlOptimParams params

[shader("compute")] [numthreads(64, 1, 1)]
void myOptimizer(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.count) return;
    // step = pas appliqués Y COMPRIS celui-ci (t >= 1). Sauter tout le pas si un gradient n'est
    // pas fini, comme stepOptimizer.
    CynnlOptimStepScalars k = cynnlOptimStepScalars(pc.params, pc.step, cynnlInvLossScale(pc.lossScale));
    float p = gParams[i], m = gM[i], v = gV[i], e = gEma[i];
    cynnlOptimUpdateParam(CYNNL_OPTIM_ADAM, p, m, v, e, /*emaEnabled=*/true, gGrads[i],
                          /*decayMask=*/gMask[i] != 0u, pc.params, k);
    gParams[i] = p; gM[i] = m; gV[i] = v; gEma[i] = e;
}
```

Briques de base : `cynnlAdamStep`, `cynnlSgdStep`, `cynnlEmaUpdate`,
`cynnlOptimAppliesWeightDecay`. `cynnlOptimUpdateParam` contient aussi le chemin rapide
« untouched » du kernel (gradient nul, premier moment nul, pas de décroissance, EMA égale au
poids) : le poids ne peut pas bouger et le `v` d'Adam décroît comme sur le CPU, mais la mise à
jour de l'EMA est sautée.

Différences connues avec le CPU (quelques ulp) : `pow()` en float pour les corrections de biais
(double sur le CPU) et l'EMA sautée des poids non touchés. `tests/vulkan/test_v03_optim_module.cpp`
vérifie Adam et SGD, masque et EMA actifs ou non, 1000 paramètres x 12 pas, paramètre par
paramètre (`p`, `m`, `v`, EMA, indicateur de changement) avec
`|gpu - cpu| <= 1e-6 + 1e-5 |cpu|`.

## 4. Échantillonnage GPU dans un réservoir (I13)

`GatherKernel` construit un batch d'entraînement à partir d'un réservoir d'échantillons sur le
GPU avec exactement la règle de `CpuNetwork::trainStepGather` :

* `count` = `poolCount` direct, ou `min(*poolCountSlice, maxPool)` lu sur le GPU ;
* `count == 0` ou `batchSize == 0` : batch vide ;
* `sequentialIfFits && count <= batchSize` : lignes `0..count-1` du réservoir dans l'ordre
  (batch = `count`) ;
* sinon la ligne `i` = `pool[gatherIndex(seed, i, count)]` (avec remise), batch = `batchSize`.

La taille du batch est écrite dans `outCount`, qui alimente `recordTrainStepIndirect` :

```cpp
#include "cynnl/vk/gather_kernel.hpp"

auto gather = GatherKernel::create(ctx).value();

GatherRecordInfo gi{};
gi.poolInputs = poolIn;            // FP32 [maxPool][inputDim]
gi.poolTargets = poolTargets;      // FP32 [maxPool][outputDim]
gi.poolCountSlice = poolCountWord; // uint32 écrit par une passe GPU précédente (ou gi.poolCount)
gi.maxPool = maxPool;
gi.batchSize = 4096;
gi.seed = frameIndex;
gi.sequentialIfFits = true;
gi.inputDim = net.inputDim();
gi.targetDim = net.outputDim();
gi.outInputs = batchIn;            // FP32 [batchSize][inputDim]
gi.outTargets = batchTargets;      // FP32 [batchSize][outputDim]
gi.outCount = batchCountWord;      // uint32

gather.record(cmd, gi);
net.recordTrainStepIndirect(cmd, batchIn, batchTargets, batchCountWord, gi.batchSize);
```

On entraîne ainsi sur les mêmes échantillons que `cpuNet.trainStepGather(pool..., count,
batchSize, seed, sequentialIfFits)`. `record()` commence par la même barrière d'entrée que
`VkNetwork::record*` : la passe qui a rempli le réservoir et le pas d'entraînement suivant n'ont
pas besoin de barrière hôte supplémentaire. Les slices de compteur demandent un offset aligné sur
4 octets (aucun autre alignement) ; les slices de données suivent
`minStorageBufferOffsetAlignment`. Avec `maxFramesInFlight > 0` dans `create()`, appeler
`beginFrame(slot)` une fois par frame (utilisé seulement sans `VK_KHR_push_descriptor`).

Le hash est disponible dans les shaders via `cynnlPcgHash`, `cynnlGatherSeed`,
`cynnlGatherIndexFromSeed` et `cynnlGatherIndex(seedLo, seedHi, i, poolCount)` de
`cynnl_common`, identiques au bit près à `cynnl::pcgHash` / `cynnl::gatherIndex`.
`tests/vulkan/test_v03_gather_kernel.cpp` compare les lignes et compteurs obtenus à la règle CPU
pour plusieurs graines et tailles de réservoir, compteurs directs et GPU, `sequentialIfFits` dans
les deux sens, puis entraîne sur un batch obtenu par gather.

## 5. Épilogue personnalisé (I14)

Les kernels fusionnés de `recordInfer` écrivent les sorties brutes du réseau. Pour les
post-traiter dans la même passe (activation de sortie, décodage en lobe de BRDF, mélange avec un
repli, écriture dans une image), écrivez votre propre kernel autour d'un évaluateur inline au
lieu de lancer `recordInfer` puis une seconde passe : l'évaluateur exécute l'arithmétique du
kernel fusionné, et l'épilogue est du code Slang ordinaire sur `outVec`.

```slang
import cynnl;

struct MaterialPC { uint sampleCount; uint networkId; float exposure; };
[[vk::push_constant]] ConstantBuffer<MaterialPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gMlpFp16;
[[vk::binding(6, 0)]] StructuredBuffer<float4>                 gQueries;   // vos données
[[vk::binding(7, 0)]] RWTexture2D<float4>                      gOutImage;  // votre sortie

[shader("compute")]
[numthreads(64, 1, 1)]
void mainMaterial(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= pc.sampleCount) return;
    CynnlInlineEvalDesc desc = gDesc[0];

    float inVec[CYNNL_MAX_HIDDEN];
    float4 q = gQueries[s];
    inVec[0] = q.x; inVec[1] = q.y; inVec[2] = q.z; inVec[3] = q.w;

    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, pc.networkId, gSlices, gGridLevels, gEncParamsFp16, gLayers,
                        gMlpFp16, inVec, outVec);

    // Épilogue : ce que vous voulez, en registres, avant l'unique écriture.
    float3 rgb = exp(float3(outVec[0], outVec[1], outVec[2])) * pc.exposure;
    gOutImage[uint2(s % 1024u, s / 1024u)] = float4(rgb, 1.0);
}
```

Compilez-le depuis votre projet avec
`cynnl_add_slang_shader(NAME my_material SOURCE ... ENTRY mainMaterial STAGE compute DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS})`
et liez-le avec `ComputeKernel` (`cynnl/vk/compute_kernel.hpp`) ou vos propres descriptor sets,
avec les buffers de `inlineInferBindings(net, useEma).forPath(InlinePath::Fp16)`. Remplacez
`cynnlEvalInlineFp16` par `cynnlEvalInlineDp4a` ou `cynnlEvalInlineCoopVec` (avec leurs bindings
et capacités) quand `queryInlineCompatibility` autorise ces chemins. Les règles de barrière de
[Fraîcheur des buffers et barrières](#fraîcheur-des-buffers-et-barrières) s'appliquent.

CyNNL n'ajoute pas d'interface générique `ICynnlEpilogue` à ses propres kernels fusionnés : ils
sont compilés dans CyNNL, un épilogue consommateur ne pourrait donc pas y être injecté sans les
recompiler, et le chemin inline ci-dessus donne le même résultat en une seule passe.
