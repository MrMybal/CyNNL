// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "vk_test_harness.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    int res = context.run();
    if (context.shouldExit()) {
        return res;
    }

    // With CYNNL_VK_VALIDATION=1 any validation / synchronization-validation error fails the run.
    auto& h = cynnl::vk::test::VkTestHarness::shared();
    if (h.ok() && h.host()->validationEnabled()) {
        const uint32_t errors = h.validationErrorCount();
        std::printf("[CyNNL-VK] Validation: %u error(s), %u warning(s)\n", errors,
                    h.host()->validationWarningCount());
        if (errors > 0u) {
            std::printf("[CyNNL-VK] Last validation error: %s\n", h.host()->lastValidationError().c_str());
            if (res == 0) res = 1;
        }
    }
    return res;
}
