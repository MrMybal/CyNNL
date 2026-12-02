---
id: troubleshooting
title: Troubleshooting
description: Resolve build failures, unexpected backends and numerical problems.
section: Manual
order: 7
parent: overview
revision: 1
---

## Build fails {#build}

| Symptom | Check and remedy |
| --- | --- |
| Ninja or compiler not found | Install Ninja; on Windows reopen an x64 developer shell, then configure again. |
| FetchContent download fails | Check access to upstream GitHub repositories/releases. Reuse an existing dependency cache only when it matches the pinned versions. |
| `slangc` not found | Pass `CYNNL_SLANGC_PATH` to an existing compiler or allow `CYNNL_FETCH_SLANG`. A CPU-only build does not need Slang. |
| CPU tests accidentally require Vulkan | Configure `cpu-release` or set `CYNNL_ENABLE_VULKAN=OFF`. |

## A requested GPU backend is not active {#backends}

Inspect `ctx.capabilities()` and the network's active backend getters. Check driver extensions, device features enabled by the host, encoded padding, output dimension and cooperative matrix/subgroup properties. Fall back to FP16 deliberately while isolating the problem. `CYNNL_VK_DEVICE` only filters the supplied harness/benchmark; host applications choose their own physical device.

## Predictions or loss are unexpected {#numerics}

Verify buffer sizes, sample/channel order, coordinate normalization and network IDs. Compare a small CPU FP32 run. Use the same loss and parameter state, and distinguish current weights from EMA. After direct parameter edits, synchronize derived representations. Reduce learning rate and inspect non-finite targets before blaming precision. Match synchronization and submitted work before GPU readbacks.

## A model fails to load {#files}

Read `Result.status().message`. Check that the file exists, is complete, has a supported format and has not been changed after writing. Re-save from a known CPU model rather than bypassing checksum or size checks.

## Report a reproducible issue {#report}

Use the [issue tracker](https://github.com/MrMybal/CyNNL/issues). Provide CyNNL version, operating system, compiler, driver, active backend, minimal configuration and a small non-private reproduction. Distinguish configuration problems from measured backend differences.
