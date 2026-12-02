---
id: licensing
title: Licenses and distribution
description: Distinguish the host library license from optional build and reader components.
section: Manual
order: 9
parent: overview
revision: 1
---

## CyNNL {#project}

CyNNL is MIT-licensed. Preserve its copyright and permission notice in redistributed copies or substantial portions. The repository's LICENSE contains the complete terms. The license of a dependency does not replace the license of the host application.

## Dependencies {#dependencies}

The CPU runtime uses the C++ standard library and threads. doctest is for tests. Vulkan-Headers and volk belong to the optional Vulkan build. Slang compiles shaders during the build; retain its distributed component notices when redistributing that toolchain.

CyDoc 0.2.0 provides this reader. Its package uses marked, Prism and esbuild for compilation/highlighting/bundling; these do not add dependencies to the neural C++ runtime. The manual enables no optional media modules and does not require Three.js. License texts are distributed under `DocData/assets/licenses/` next to the reader. Ship the complete Documentation directory.

[CyNNL source and license](https://github.com/MrMybal/CyNNL) · [CyDoc source](https://github.com/MrMybal/CyDoc)
