---
id: training
title: Training, EMA and quantization
description: Prepare batches, choose losses and control inference weights.
section: Manual
order: 3
parent: overview
revision: 1
---

## Prepare a batch {#batches}

Include `cynnl/core/network.hpp`. For N samples, allocate N × `inputDim()` input floats, N × `outputDim()` target floats and the same output capacity. Arrays are contiguous and sample-major. `trainStep(inputs, targets, N, networkId)` returns a CPU scalar loss; `infer(inputs, outputs, N, useEmaWeights, mode, networkId)` writes predictions.

Use one consistent normalization and channel order for training and evaluation. The batch API assumes correctly sized buffers; validate your application data before passing spans.

## Choose loss and optimizer {#loss}

Available losses are L2, RelativeL2, L1, RelativeL1 and Huber. Relative losses use `lossEpsilon` to stabilize their denominator; RelativeL2 keeps the denominator out of the differentiated prediction path. Huber uses `huberDelta`. Choose a loss matching the target scale rather than leaving RelativeL2 accidentally enabled for every task.

`OptimizerConfig` selects Adam or momentum SGD. `learningRate` controls MLP parameters and `encodingLearningRate` controls trainable grids. Adam uses FP32 master weights. Weight decay, loss scale and dynamic loss scaling are configurable. Begin with a small deterministic dataset and inspect finite losses before increasing the batch or step rate.

## EMA and direct parameter edits {#ema}

EMA is enabled by default with decay 0.99 and bias-corrected warmup. Inference uses EMA by default; pass `false` for `useEmaWeights` to evaluate current training weights. Delayed EMA response is expected during online adaptation.

`syncDerivedWeights()` rebuilds FP16/INT8 inference representations. Call it after directly changing master or EMA parameter buffers. It does not replace optimizer updates or copy a manually edited master buffer into EMA for you. Avoid concurrently mutating one `CpuNetwork`: it reuses scratch storage even for inference.

## QAT and precision modes {#qat}

Set `cfg.qat.enabled = true` before creation for fake quantization with a straight-through gradient estimator. Optional hidden activation quantization is controlled separately. CPU `Fp16Emulated` and `Int8Dp4aEmulated` modes help compare numerical effects; they are not accelerated Vulkan backends.

On Vulkan, [record training](doc:vulkan#recording), then insert the required dependency before inference. Read back losses through `readLastLoss()` only when needed: synchronous transfers can stall a real-time loop.
