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

They call the existing public functions (`cynnlEncodeCompositeFp16`, `cynnlMlpEvalFp16Auto`,
`cynnlMlpEvalDp4aAuto`, `cynnlMlpEvalCoopVec`) with the offsets from the descriptor, so they run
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

### Fixed hidden width evaluators (P1)

`cynnl_mlp_inline` also has variants of the FP16 and DP4a evaluators specialized for a hidden
width known at compile time, and dispatchers that pick one from a runtime width:

| Function | Role |
|---|---|
| `cynnlMlpEvalFp16W<W>(numLayers, mlpOffset, layers, mlpFp16, act, buf)` | FP16, hidden width `W` |
| `cynnlMlpEvalDp4aW<W>(numLayers, int8WOffset, int8SOffset, biasOffset, layers, int8W, int8S, mlpFp32, act, buf)` | DP4a, hidden width `W` |
| `cynnlMlpEvalFp16Auto(hiddenWidth, ...)` / `cynnlMlpEvalDp4aAuto(hiddenWidth, ...)` | `switch` on `hiddenWidth` up to `CYNNL_MLP_FP16_AUTO_MAX_WIDTH` (128) / `CYNNL_MLP_DP4A_AUTO_MAX_WIDTH` (64), dynamic evaluator otherwise |
| `cynnlMlpFp16FixedWidthOk(hiddenWidth, numLayers, mlpOffset, layers)` / `cynnlMlpDp4aFixedWidthOk(hiddenWidth, numLayers, layers)` | preconditions of the variants |
| `cynnlMlpIsFixedWidth(hiddenWidth)` | `hiddenWidth` is a valid `W` |

`W` is one of 16, 32, 48, 64, 80, 96, 112, 128 (every width `VkNetwork` accepts). The hidden
activations live in `float[W]` arrays indexed by constants only, so they stay in registers, and
the loops over a hidden vector are unrolled; the first layer (runtime input width) and the output
layer (runtime output width) keep a runtime loop on that side. The operations are those of
`cynnlMlpEvalFp16` / `cynnlMlpEvalDp4a`, in the same order: the outputs are bit-identical
(`tests/vulkan/test_v03_mlp_fixed_width.cpp` checks it for every width). Only `buf[0, outputDim)`
is defined on return.

A variant may run only when the layer descriptors match `W` (`numLayers >= 2`, hidden layers
`W -> W`, FP16 rows starting on an even half, INT8 row stride `W`); the `Auto` dispatchers check
it with `cynnlMlp*FixedWidthOk` and fall back to the dynamic evaluators, which keep their
signature. Every `VkNetwork` matches. The inference kernels of the `GpuFp16` and `GpuDp4a`
backends (fused and unfused) and `cynnlEvalInlineFp16` / `cynnlEvalInlineDp4a` use the
dispatchers (`desc.hiddenWidth`, or `layers[0].outDim` in the batch kernels).

Cost: a shader that calls a dispatcher contains every variant of its `switch` (about 230 KB of
SPIR-V for FP16 and 170 KB for DP4a instead of 10-15 KB; slangc takes 1-2 s instead of 0.3 s;
on an RTX 3090 the driver compiles the four FP16 / DP4a batch kernels in about 2.6 s instead of
0.5 s when the first `VkNetwork` is created, then serves them from its shader cache),
and the driver allocates registers for the most demanding variant, which lowers the occupancy of
every width. With the 80-128 variants, the DP4a kernels ran widths 16 and 32 10-30 % slower than
the dynamic evaluator, hence the 64 limit of the DP4a dispatcher; the FP16 kernels gain at every
width. Call `cynnlMlpEvalFp16W<W>` / `cynnlMlpEvalDp4aW<W>` directly when the width is fixed in
your shader: only that variant is compiled.

On an RTX 3090 (median of 3 runs, `cynnl-bench --sections=infer,fused --backends=fp16,dp4a`):

| MLP only (`recordInferMlpOnly`, 3.68M samples) | FP16 | DP4a |
|---|---|---|
| 3x16 | 2.87 -> 2.35 ms (1.2x) | 3.26 -> 2.80 ms (1.2x) |
| 2x32 | 9.23 -> 6.95 ms (1.3x) | 7.52 -> 5.69 ms (1.3x) |
| 3x48 | 35.7 -> 16.8 ms (2.1x) | 17.1 -> 11.7 ms (1.5x) |
| 3x64 | 96.7 -> 30.8 ms (3.1x) | 25.9 -> 18.1 ms (1.4x) |
| 4x64 | 134 -> 44.2 ms (3.0x) | 39.8 -> 21.1 ms (1.9x) |
| 3x128 | 705 -> 101 ms (7.0x) | 56.0 -> 95.9 ms (0.6x, dynamic evaluator) |

| Fused `recordInfer` (3.68M samples) | FP16 | DP4a |
|---|---|---|
| NRC Ultra (HashGrid + SH + OneBlob -> 4x64) | 137 -> 53.2 ms (2.6x) | 36.8 -> 18.0 ms (2.0x) |
| NRC Lite (TriangleWave + SH -> 2x32) | 8.85 -> 10.2 ms (0.87x) | 5.77 -> 4.40 ms (1.3x) |
| NTC 2D (Grid2D -> 3x64) | 79.2 -> 22.3 ms (3.6x) | 21.7 -> 11.2 ms (1.9x) |

The two slowdowns came from the register allocation described above: the DP4a 128-wide network
kept the dynamic evaluator but shared the kernel with the variants up to 64, and the fused FP16
kernel of a small ALU-bound network (NRC Lite) lost occupancy to the 128-wide variant.
`VkNetwork` now removes both: its batch kernels read the hidden width from specialization
constant 0 (`ComputeKernelDesc::specializationConstants`), so the driver folds the `switch` to
one variant and sizes the registers for it. The DP4a kernels are always specialized and then
switch over every width (`cynnlMlpEvalDp4aAutoUpTo(hiddenWidth, maxAutoWidth, ...)`, the bounded
form of `cynnlMlpEvalDp4aAuto`); the FP16 kernels are specialized up to width 32 only, because a
specialized FP16 kernel ran about 2x slower from width 48 up on the RTX 3090. Measured against the
unspecialized kernels in the same conditions (GPU under external load, so absolute times are
higher than above): DP4a 3x128 1.7x, FP16 3x16 4.5x, NRC Lite fused FP16 10.2 -> 5.3 ms, and no
width slower. Do the same in your own kernels with `[vk::constant_id(N)] const uint` when one
pipeline serves one network.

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

The CoopVec evaluators, like the `GpuCoopVec` and `GpuCoopMat` backends, compute the last layer in half
precision: an output beyond 65 504 comes out infinite there, and correct with the FP16 and DP4a ones.
Scale the training targets so that outputs stay below (exposure, logarithm), or keep to the latter.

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
