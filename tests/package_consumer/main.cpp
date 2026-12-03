// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Package consumer smoke test: version header, cynnl::core, embedded SPIR-V and (when built
// against a Vulkan-enabled CyNNL) link-time use of cynnl::vk + the bundled volk loader.

#include <cynnl/core/types.hpp>
#include <cynnl/version.hpp>

#include "consumer_eval_spv.hpp"

#if defined(CYNNL_CONSUMER_HAS_VK)
#include <cynnl/vk/context.hpp>
#endif

#include <cstdint>
#include <cstdio>

static_assert(CYNNL_VERSION_MAJOR == 0 && CYNNL_VERSION_MINOR >= 3, "CyNNL >= 0.3 expected");
static_assert(cynnl::kVersion == CYNNL_VERSION);

int main() {
    if (cynnl::halfBitsToFloat(cynnl::floatToHalfBits(1.5f)) != 1.5f) {
        std::fprintf(stderr, "cynnl::core FP16 round trip failed\n");
        return 1;
    }

    const auto spv = consumer::spv::getConsumerEvalSpv();
    if (spv.empty() || spv[0] != 0x07230203u) {
        std::fprintf(stderr, "embedded SPIR-V is invalid\n");
        return 2;
    }

#if defined(CYNNL_CONSUMER_HAS_VK)
    // Force link-time references into cynnl_vk and volk without needing a Vulkan device.
    using CreateFn = cynnl::Result<cynnl::vk::VkContext> (*)(const cynnl::vk::ExternalVkContext&);
    const CreateFn volatile createFn = &cynnl::vk::VkContext::create;
    if (createFn == nullptr) {
        return 3;
    }
    const uint32_t loaderVersion = volkGetInstanceVersion(); // 0: volk not initialized
    std::printf("cynnl::vk linked (volk instance version %u)\n", loaderVersion);
#endif

    std::printf("CyNNL %s consumer OK (%zu SPIR-V words)\n", cynnl::kVersionString, spv.size());
    return 0;
}
