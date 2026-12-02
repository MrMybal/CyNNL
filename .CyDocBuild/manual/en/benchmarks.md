---
id: benchmarks
title: Benchmark context and measurements
description: Interpret the existing RTX 3090 measurements and run the benchmark on your device.
section: Manual
order: 8
parent: overview
revision: 1
---

## Compare like-for-like workloads {#method}

The values below are retained from the project's existing measurements, not universal targets. They describe the stated device, driver, topology, batch sizes and backend. They are not new measurements from documentation generation. Performance varies with enabled features, memory placement, clocks, batch size and network shape.

Build with `CYNNL_BUILD_BENCHMARKS=ON` and Vulkan enabled. Run the `cynnl-bench` executable under `build/vk-release/bench/` (with `.exe` on Windows). `CYNNL_VK_DEVICE` filters the harness device by name. Allow the supplied warmup and compare timestamped GPU work, not only host submission time.

## Existing measurements {#measurements}

NVIDIA GeForce RTX 3090 (Vulkan Timestamp Queries, `DEVICE_LOCAL` VRAM)

Measured via `cynnl-bench` on **NVIDIA GeForce RTX 3090** (Vulkan 1.4.341, driver `610.47`, median GPU timestamp duration across runs after warmup).

### 1. Pure MLP Inference (`1M`, `1440p = 3.68M`, `4K = 8.29M` samples)

| MLP | Backend | 1.00M (ms) | 1440p 3.68M (ms) | 4K 8.29M (ms) | Peak Throughput |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **2×32** | `GpuFp16` | 2.856 | 10.389 | 23.829 | 354.8 M evals/s |
| **2×32** | `GpuDp4a` | 2.069 | 8.135 | 18.369 | 483.3 M evals/s |
| **2×32** | `GpuCoopMat` | 0.644 | 2.777 | 6.093 | 1 552.3 M evals/s |
| **2×32** | **`GpuCoopVec`** *(Optimal)* | **0.609** | **2.628** | **5.774** | **1 641.1 M evals/s** |
| **3×64** | `GpuFp16` | 42.052 | 158.694 | 357.239 | 23.8 M evals/s |
| **3×64** | `GpuDp4a` | 9.070 | 33.600 | 75.914 | 110.3 M evals/s |
| **3×64** | **`GpuCoopMat`** | **2.365** | **9.153** | **21.038** | **422.8 M evals/s** |
| **3×64** | `GpuCoopVec` *(Optimal)* | 3.264 | 12.555 | 29.007 | 306.4 M evals/s |
| **4×64** | `GpuFp16` | 51.809 | 195.278 | 438.346 | 19.3 M evals/s |
| **4×64** | `GpuDp4a` | 10.874 | 40.808 | 92.337 | 92.0 M evals/s |
| **4×64** | **`GpuCoopMat`** | **3.321** | **12.230** | **27.674** | **301.4 M evals/s** |
| **4×64** | `GpuCoopVec` *(Optimal)* | 3.549 | 13.772 | 31.271 | 281.8 M evals/s |

### 2. Graphical Input Encodings (`1.00M` & `1440p = 3.68M` samples)

| Encoding | Output Dim | 1.00M (ms) | 1440p 3.68M (ms) | Throughput (1440p) |
| :--- | ---: | ---: | ---: | ---: |
| `SphericalHarmonics` ($L = 3$) | 9 | 0.108 | 0.370 | **9 968.8 M evals/s** |
| `OneBlob` (16 bins) | 16 | 0.322 | 1.380 | **2 671.1 M evals/s** |
| `MultiResGrid2D` (8L × 2F) | 16 | 0.422 | 1.743 | **2 114.6 M evals/s** |
| `MultiResHashGrid3D` (16L × 2F, $2^{15}$) | 32 | 3.752 | 14.468 | 254.8 M evals/s |
| `Composite NRC` (`HashGrid3D 16L + SH3 + OneBlob 16`) | 64 | 5.058 | 19.383 | 190.2 M evals/s |

### 3. NRC Real-Time Online Training (`MLP 4×64 -> SafeExp -> RelativeL2 -> Backward + Adam + EMA`)

Pipeline: `Composite(HashGrid3D 12L×2F + SH3 + OneBlob 8) -> MLP 4×64 -> SafeExp -> RelativeL2 -> Backward + Adam + EMA + CoopWeight Sync` (plus `NRC-Lite` using `TriangleWave` instead of `HashGrid3D`).

| Training Configuration | Samples | 1 step (ms) | 4 steps (ms) | Speedup vs `GpuFp16` |
| :--- | ---: | ---: | ---: | ---: |
| `GpuFp16` (Full HashGrid3D NRC) | 16 384 | 4.030 | 16.144 | 1.00× |
| `GpuFp16` (Full HashGrid3D NRC) | 32 768 | 7.448 | 30.104 | 1.00× |
| **`GpuCoopMat` (Full HashGrid3D NRC)** | **16 384** | **0.484** | **2.147** | **7.52×** |
| **`GpuCoopMat` (Full HashGrid3D NRC)** | **32 768** | **0.790** | **3.646** | **8.26×** |
| **`GpuCoopMat` (NRC-Lite `TriangleWave`)** | **16 384** | **0.423** | **1.892** | — |
| **`GpuCoopMat` (NRC-Lite `TriangleWave`)** | **32 768** | **0.677** | **3.119** | — |
