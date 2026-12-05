# Third-party code

Everything CyNNL builds or includes from outside is here, with its licence, so that a build never
downloads anything (`FETCHCONTENT_FULLY_DISCONNECTED=ON` works out of the box). CyNNL compiles
none of it with its own warning flags: the headers are included as system headers and `volk.c`
is compiled in its own target.

| Directory | Project | Version | Licence | Used by |
|---|---|---|---|---|
| `vulkan-headers/` | [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) (`include/` only) | 1.4.350 | Apache-2.0 OR MIT (`LICENSE.md`) | `cynnl_vk` (`VK_NO_PROTOTYPES`) |
| `volk/` | [volk](https://github.com/zeux/volk) (`volk.c`, `volk.h`) | 1.4.350 (`VOLK_HEADER_VERSION 350`) | MIT (`LICENSE.md`) | `cynnl_volk` |
| `doctest/` | [doctest](https://github.com/doctest/doctest) (`doctest.h`) | 2.4.11 | MIT (`LICENSE.txt`) | tests only |

The Vulkan headers and volk are the copies Cyveyl 2.3.0 ships (`Cyveyl/third_party`), so CyNNL and
the renderer compile against the same Vulkan API version. A host that already has its own targets
replaces them (see `cmake/Deps.cmake`): a `Vulkan::Headers` and a `volk::volk` (or `volk`) target
defined before CyNNL is configured are used instead, or `CYNNL_VULKAN_HEADERS_DIR` /
`CYNNL_VOLK_DIR` point to other copies.

To update one: replace the files, keep the licence, change the version in this table and in
`docs/BuildManifest.md`.
