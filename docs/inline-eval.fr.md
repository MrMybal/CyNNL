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
`cynnlMlpEvalFp16`, `cynnlMlpEvalDp4a`, `cynnlMlpEvalCoopVec`) avec les offsets du descripteur :
l'arithmétique est exactement celle des kernels batch fusionnés.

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
