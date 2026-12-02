# CyNNL 0.1.0

[Français](VERSION.fr.md) · [README](README.md)

This source snapshot uses **0.1.0**, as declared by CMake. No stable/alpha/beta designation or binary release is established by this snapshot. CyDoc **0.2.0** is a separate documentation dependency.

## Included

- C++20 CPU reference with graphical encodings, tiny MLPs, training, EMA, QAT and `.cynnl` persistence.
- Optional Vulkan/Slang runtime with feature-dependent inference/training backends, direct/indirect recording and inline shader modules.
- CMake presets, CPU/Vulkan tests, GPU benchmark and English/French documentation.

## Known limitations

- The host creates the Vulkan device, enables required features, and manages submission, synchronization and device lifetime.
- Cooperative backends require compatible hardware and dimensions; requests can fall back. Cooperative vector and INT8 are inference paths, not separate training engines.
- CPU FP16 and INT8 modes emulate inference precision without GPU hardware.
- No installed CMake package or prebuilt binary is supplied here; integrate sources with `add_subdirectory`.
- CI targets Windows and Linux. Validate other platforms/devices directly. Benchmark values describe one configuration and do not predict performance elsewhere.

## Issues

This snapshot does not contain a maintained bug-by-bug list. Consult or report reproducible problems in the [issue tracker](https://github.com/MrMybal/CyNNL/issues), including your configuration and active backend.
