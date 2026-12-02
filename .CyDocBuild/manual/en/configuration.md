---
id: configuration
title: Encodings and network configuration
description: Select valid dimensions, encodings, activations and network counts.
section: Manual
order: 2
parent: overview
revision: 1
---

## Configure input features {#encodings}

Include `cynnl/core/config.hpp`. `EncodingConfig` has builders for Identity, Frequency, TriangleWave, OneBlob, SphericalHarmonics, Grid2D, HashGrid3D and Composite. Forward and backward operations support input derivatives; trainable grids also accumulate parameter gradients.

| Builder | Input and parameters |
| --- | --- |
| `makeIdentity(dim)` | Positive input dimension |
| `makeFrequency(dim, numFreqs, includeId)` | 1–32 frequencies |
| `makeTriangleWave(dim, numFreqs, includeId)` | 1–32 frequencies |
| `makeOneBlob(dim, numBins)` | 2–128 bins |
| `makeSphericalHarmonics(degree, normalize)` | 3D direction; degree 2, 3 or 4 yields 4, 9 or 16 coefficients |
| `makeGrid2D(levels, features, baseRes, scale)` | 2D; 1–32 levels; 1, 2, 4 or 8 features per level |
| `makeHashGrid3D(levels, features, baseRes, scale, log2Size)` | 3D; same level/feature choices; log2 hash size 4–24 |

Provide coordinates consistent with your scene normalization; grid use normally maps coordinates into a unit domain. Do not mix world-space training coordinates and differently normalized inference coordinates.

## Combine heterogeneous inputs {#composite}

This seven-component layout uses position at offset 0, direction at offset 3 and a scalar at offset 6:

```cpp
cynnl::NetworkConfig cfg;
cfg.encoding = cynnl::EncodingConfig::makeComposite(7, {
    {0, cynnl::EncodingConfig::makeHashGrid3D(12, 2, 16, 1.4f, 14)},
    {3, cynnl::EncodingConfig::makeSphericalHarmonics(3, true)},
    {6, cynnl::EncodingConfig::makeOneBlob(1, 8)}
}, true);
```

Slice offsets address raw inputs. The final boolean aligns the concatenated output to 16 elements. Use `computeEncodingOutputDim()` or the created network's `encodedDim()` rather than guessing padding.

## Set topology and output behavior {#mlp}

`MlpConfig.hiddenWidth` accepts 16/32/64/128, `hiddenLayers` accepts 1–6, and `outputDim` accepts 1–128. Hidden and output activations are independent: None, ReLU, LeakyReLU, HardSwish, SiLU, Sigmoid, Softplus and SafeExp. SafeExp clamps the exponent using `safeExpMaxLog` for positive HDR output. Select activations according to the target range.

`NetworkConfig.networkCount` packs independent parameter sets sharing one topology. CPU `inferMultiNetwork()` selects one ID per sample; other calls select one network ID for a batch. IDs are zero-based and must stay below `networkCount`.

## Validate before allocation {#validation}

Call `validateEncodingConfig()`, `validateMlpConfig()` or `validateNetworkConfig()` and inspect the returned `Status.message`. Creation also validates configuration. CPU and Vulkan expose `Result<T>`: test it before calling `.value()`. Configuration validity does not establish cooperative GPU compatibility; [inspect the active backend](doc:vulkan#backends).
