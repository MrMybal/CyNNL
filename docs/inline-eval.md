# Inline evaluation, public optimizer and GPU gather (CyNNL 0.3)

*Français : [inline-eval.fr.md](inline-eval.fr.md)*

This page covers the v0.3 additions that let a host engine use a `VkNetwork` from its own
shaders and kernels:

| Roadmap | What | C++ | Slang |
|---|---|---|---|
| I6 | Inline inference contract | `cynnl/vk/inline_eval.hpp` | `cynnl_inline_eval`, `cynnl_inline_eval_coopvec` |
| I8 | Inline compatibility query | `cynnl/vk/inline_eval.hpp` | — |
| N1 | Public per-parameter optimizer | — | `cynnl_optim` |
| I13 | GPU reservoir gather | `cynnl/vk/gather_kernel.hpp` | `cynnlGatherIndex` in `cynnl_common` |
| I14 | Custom epilogue pattern | — | your kernel + `cynnl_inline_eval` |

Everything is built on `VkNetwork`'s public API: no private state is read.

## 1. Inline inference contract (I6)

### The descriptor

`InlineEvalDesc` is a 128-byte block of 32-bit scalars (`static_assert`ed), so its std140,
std430 and scalar layouts are identical. The Slang mirror is `CynnlInlineEvalDesc`; bind it as a
`ConstantBuffer`, a `StructuredBuffer` element or push constants.

| Field | Meaning |
|---|---|
| `version` | `kInlineEvalDescVersion` / `CYNNL_INLINE_EVAL_DESC_VERSION` (1) |
| `inputDim`, `encodedDim`, `paddedEncodedDim`, `outputDim` | dimensions (`paddedEncodedDim` = `encodedDim` rounded up to 16) |
| `hiddenWidth`, `numLayers` | MLP shape (`numLayers` = hidden layers + 1) |
| `sliceCount` | entries of the flattened encoding slice buffer |
| `networkCount` | networks in the `VkNetwork` |
| `encParamStride`, `mlpParamStride` | elements per network in the encoding / MLP parameter buffers |
| `int8WeightByteStride`, `int8ScaleStride` | per-network strides of the DP4a buffers |
| `coopVecWeightByteStride`, `coopVecBiasHalfStride`, `coopVecOptimalLayout` | CoopVec buffers and their layout |
| `flags` | `kInlineFlagUseEma`, `kInlineFlagDp4aLive`, `kInlineFlagCoopVecLive`, `kInlineFlagHasEncParams` |
| `activeInferBackend` | backend of the batch path (information) |
| `leakyAlpha`, `softplusBeta`, `safeExpMaxLog` | activation parameters |

Per-layer offsets stay in the layer descriptor buffers (`CynnlLayerDesc`, `CynnlCoopLayerMeta`)
that the evaluators read, so the descriptor only carries per-network strides. The strides are
derived from the sizes of the public buffers (each holds `networkCount` equal slices);
`makeInlineEvalDesc` fails if a size is not a multiple of `networkCount`.

### Host side

```cpp
#include "cynnl/vk/inline_eval.hpp"

using namespace cynnl::vk;

// Descriptor in a small host-visible buffer (storage + uniform usage).
auto descBuf = InlineEvalDescBuffer::create(ctx, net, /*useEma=*/true).value();

// Network buffers in the documented order, then the subset one evaluator needs.
const InlineInferBindings b = inlineInferBindings(net, /*useEma=*/true);
std::vector<BufferSlice> bindings = {descBuf.slice()};
for (const BufferSlice& s : b.forPath(InlinePath::Fp16)) bindings.push_back(s);
bindings.push_back(myInputs);
bindings.push_back(myOutputs);
// ... bind them with ComputeKernel (cynnl/vk/compute_kernel.hpp) or your own descriptor sets.
```

`InlineBinding` (C++) and `CYNNL_INLINE_BINDING_*` (Slang) index the full list:

| Index | Buffer | Slang type |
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

`forPath()` keeps that relative order: FP16 = 0-4; DP4a = 0-3, 5, 6, 7; CoopVec = 0-2, 8, 9, 10.
These are list indices, not Vulkan binding numbers: you choose your own layout.

### Shader side

```slang
import cynnl;   // re-exports cynnl_inline_eval (FP16 + DP4a evaluators)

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

| Function | Module | Requirements |
|---|---|---|
| `cynnlEvalInlineFp16(desc, networkId, slices, levels, encFp16, layers, mlpFp16, in, out)` | `cynnl_inline_eval` | any Vulkan 1.3 GPU |
| `cynnlEvalInlineDp4a(desc, networkId, slices, levels, encFp16, layers, int8W, int8S, mlpFp32, in, out)` | `cynnl_inline_eval` | compile with capability `sm_6_4` (SPIR-V 1.6), DP4a device |
| `cynnlEvalInlineCoopVec(desc, networkId, slices, levels, encFp16, coopLayers, coopW, coopB, in, out)` | `cynnl_inline_eval_coopvec` | capability `spvCooperativeVectorNV`, `VK_NV_cooperative_vector` |
| `cynnlInlineEncodeFp16(desc, networkId, slices, levels, encFp16, in, enc)` | `cynnl_inline_eval` | encoding only |

They call the existing public functions (`cynnlEncodeCompositeFp16`, `cynnlMlpEvalFp16`,
`cynnlMlpEvalDp4a`, `cynnlMlpEvalCoopVec`) with the offsets from the descriptor, so they run
exactly the arithmetic of the fused batch kernels.

### Freshness and barriers

* Every `recordTrainStep*` / `recordTrainBackward*` leaves the FP16 encoding and MLP buffers
  (master and EMA) up to date when it returns.
* The INT8 buffers are re-quantized only when `activeInferBackend() == GpuDp4a`
  (`kInlineFlagDp4aLive`); the CoopVec buffers are re-synced only when the network keeps them
  (`activeInferBackend()` is `GpuCoopVec` or `GpuCoopMat`, or `activeTrainBackend()` is
  `GpuCoopMat`: `kInlineFlagCoopVecLive`). `uploadFromCpu()` refreshes every format.
* `VkNetwork::record*` calls start with their own entry barrier, but your inline pass needs a
  barrier of its own after them: `COMPUTE_SHADER / SHADER_STORAGE_WRITE` →
  `<your stage> / SHADER_STORAGE_READ`, e.g.

```cpp
net.recordTrainStep(cmd, trainIn, trainTargets, n);
ctx.memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
// ... draw with the inline evaluator
```

(`ctx.barrierComputeToCompute(cmd)` is enough for a compute consumer.)

### Parity

`tests/vulkan/test_v03_inline_eval.cpp` compares `recordInfer` with client kernels
(`tests/vulkan/shaders/inline_eval_*_test.slang`) over several networks, EMA and raw weights,
after GPU training recorded in the same command buffer. Tolerance, as
`max |a - b| / max(1, |a|, |b|)`: 1e-4 for FP16 and CoopVec, 1e-3 for DP4a (one ulp can flip an
INT8 rounding). On an RTX 3090 the results are bit-identical.

## 2. Compatibility query (I8)

```cpp
const InlineCompatibility c = queryInlineCompatibility(cfg, ctx.capabilities());
if (!c.coopVec.supported) {
    log("CoopVec inline path unavailable: %s", c.coopVec.reason.c_str());
}
const bool dp4aOk = supportsInlineBackend(ExecutionBackend::GpuDp4a, ctx.capabilities());
```

Limits checked (the first failing one is the `reason`):

* all paths: valid configuration (`validateNetworkConfig`), `inputDim`, encoded dimension,
  `hiddenWidth` and `outputDim` <= 128 (`CYNNL_MAX_HIDDEN`), at most 6 hidden layers, device FP16
  support;
* DP4a: `VK_KHR_shader_integer_dot_product`;
* CoopVec: `VK_NV_cooperative_vector`, `outputDim <= 64`, encoded dimension rounded up to 16
  <= 128, `hiddenWidth` in {16, 32, 64, 128} (the instantiations of `cynnlMlpEvalCoopVec`);
  `coopVecOptimalLayout` tells whether the device offers the InferencingOptimal layout.

`supportsInlineBackend()` is true for `GpuFp16`, `GpuDp4a` and `GpuCoopVec` when the device has
the feature; `GpuCoopMat` (subgroup-cooperative, not per thread), `CpuRef` and `Auto` have no
inline evaluator.

## 3. Public optimizer module (N1)

`shaders/public/cynnl_optim.slang` (re-exported by `cynnl`) reproduces the per-parameter
arithmetic of CyNNL's GPU optimizer kernel, documented as matching `cynnl::stepOptimizer` /
`cynnl::updateEma` on the CPU:

* gradients divided by the loss scale: `g = grad * (1 / max(lossScale, 1e-12))`;
* Adam: bias corrections from the step count (`bc = max(1 - beta^t, 1e-12)`), epsilon outside the
  square root, decoupled weight decay `p *= 1 - lr * wd` where the mask is set;
* SGD + momentum: coupled L2 weight decay `g += wd * p` where the mask is set;
* EMA `e = beta e + (1 - beta) p`, with `beta = min(decay, (1 + t) / (10 + t))` when the
  bias-corrected warmup is on.

```slang
import cynnl_optim;

[[vk::push_constant]] ConstantBuffer<MyPC> pc; // uint count, uint step, float lossScale, CynnlOptimParams params

[shader("compute")] [numthreads(64, 1, 1)]
void myOptimizer(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.count) return;
    // step = steps applied INCLUDING this one (t >= 1). Skip the whole step when any gradient is
    // non-finite, like stepOptimizer.
    CynnlOptimStepScalars k = cynnlOptimStepScalars(pc.params, pc.step, cynnlInvLossScale(pc.lossScale));
    float p = gParams[i], m = gM[i], v = gV[i], e = gEma[i];
    cynnlOptimUpdateParam(CYNNL_OPTIM_ADAM, p, m, v, e, /*emaEnabled=*/true, gGrads[i],
                          /*decayMask=*/gMask[i] != 0u, pc.params, k);
    gParams[i] = p; gM[i] = m; gV[i] = v; gEma[i] = e;
}
```

Building blocks: `cynnlAdamStep`, `cynnlSgdStep`, `cynnlEmaUpdate`,
`cynnlOptimAppliesWeightDecay`. `cynnlOptimUpdateParam` also contains the kernel's "untouched"
fast path (zero gradient, zero first moment, no decay, EMA equal to the weight): the weight cannot
move and Adam's `v` decays as on the CPU, but the EMA update is skipped.

Known differences with the CPU (a few ulp): float `pow()` for the bias corrections (double on the
CPU) and the skipped EMA of untouched weights. `tests/vulkan/test_v03_optim_module.cpp` checks
Adam and SGD, mask and EMA on/off, 1000 parameters x 12 steps, parameter by parameter
(`p`, `m`, `v`, EMA, changed flag) with `|gpu - cpu| <= 1e-6 + 1e-5 |cpu|`.

## 4. GPU reservoir gather (I13)

`GatherKernel` builds a training batch from a sample pool on the GPU with exactly the rule of
`CpuNetwork::trainStepGather`:

* `count` = the direct `poolCount`, or `min(*poolCountSlice, maxPool)` read on the GPU;
* `count == 0` or `batchSize == 0`: empty batch;
* `sequentialIfFits && count <= batchSize`: pool rows `0..count-1` in order (batch = `count`);
* otherwise row `i` = `pool[gatherIndex(seed, i, count)]` (with replacement), batch = `batchSize`.

The batch size is written to `outCount`, which feeds `recordTrainStepIndirect`:

```cpp
#include "cynnl/vk/gather_kernel.hpp"

auto gather = GatherKernel::create(ctx).value();

GatherRecordInfo gi{};
gi.poolInputs = poolIn;            // FP32 [maxPool][inputDim]
gi.poolTargets = poolTargets;      // FP32 [maxPool][outputDim]
gi.poolCountSlice = poolCountWord; // uint32 written by an earlier GPU pass (or set gi.poolCount)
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

This trains on the same samples as `cpuNet.trainStepGather(pool..., count, batchSize, seed,
sequentialIfFits)`. `record()` starts with the same entry barrier as `VkNetwork::record*`, so the
pass that filled the pool and the following train step need no extra host barrier. Count slices
need a 4-byte aligned offset (any alignment otherwise); data slices follow
`minStorageBufferOffsetAlignment`. With `maxFramesInFlight > 0` in `create()`, call
`beginFrame(slot)` once per frame (only used without `VK_KHR_push_descriptor`).

The hash is available to shaders as `cynnlPcgHash`, `cynnlGatherSeed`,
`cynnlGatherIndexFromSeed` and `cynnlGatherIndex(seedLo, seedHi, i, poolCount)` in
`cynnl_common`, bit-exact with `cynnl::pcgHash` / `cynnl::gatherIndex`.
`tests/vulkan/test_v03_gather_kernel.cpp` checks the gathered rows and counts against the CPU
rule for several seeds and pool counts, direct and GPU counts, `sequentialIfFits` both ways,
then trains on a gathered batch.

## 5. Custom epilogue (I14)

The fused `recordInfer` kernels write the raw network outputs. When you need to post-process
them in the same pass (an output activation, a decode into a BRDF lobe, a blend with a
fallback, a write to an image), write your own kernel around an inline evaluator instead of
running `recordInfer` and then a second pass: the evaluator runs the arithmetic of the fused
kernel, and the epilogue is ordinary Slang code on `outVec`.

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
[[vk::binding(6, 0)]] StructuredBuffer<float4>                 gQueries;   // your data
[[vk::binding(7, 0)]] RWTexture2D<float4>                      gOutImage;  // your output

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

    // Epilogue: anything you want, in registers, before the only write.
    float3 rgb = exp(float3(outVec[0], outVec[1], outVec[2])) * pc.exposure;
    gOutImage[uint2(s % 1024u, s / 1024u)] = float4(rgb, 1.0);
}
```

Build it from your project with
`cynnl_add_slang_shader(NAME my_material SOURCE ... ENTRY mainMaterial STAGE compute DEPENDS ${CYNNL_PUBLIC_SLANG_DEPS})`
and bind it with `ComputeKernel` (`cynnl/vk/compute_kernel.hpp`) or your own descriptor sets,
using the buffers of `inlineInferBindings(net, useEma).forPath(InlinePath::Fp16)`. Swap
`cynnlEvalInlineFp16` for `cynnlEvalInlineDp4a` or `cynnlEvalInlineCoopVec` (with their
bindings and capabilities) when `queryInlineCompatibility` allows those paths. The barrier rules
of [Freshness and barriers](#freshness-and-barriers) apply.

CyNNL does not add a generic `ICynnlEpilogue` interface to its own fused kernels: those kernels
are compiled inside CyNNL, so a consumer epilogue could not be injected without recompiling
them, and the inline path above gives the same single-pass result.
