// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "vk_test_harness.hpp"

namespace cynnl::vk::test {

VkTestHarness::~VkTestHarness() {
    shutdown();
}

VkTestHarness& VkTestHarness::shared() {
    static VkTestHarness instance;
    static bool attempted = false;
    if (!attempted) {
        attempted = true;
        std::string err;
        if (!instance.init(&err)) {
            instance.initError_ = err;
        }
    }
    return instance;
}

bool VkTestHarness::init(std::string* outError) {
    shutdown();

    HeadlessHostOptions opt;
    opt.readEnvironment = true; // CYNNL_VK_VALIDATION, CYNNL_VK_DEVICE, CYNNL_VK_DISABLE
    opt.printDeviceSummary = true;
    auto res = HeadlessHost::create(opt);
    if (!res.ok()) {
        if (outError) *outError = res.status().message;
        return false;
    }
    host_ = std::move(res.value());
    initialized_ = true;
    return true;
}

void VkTestHarness::shutdown() noexcept {
    host_.reset();
    initialized_ = false;
}

} // namespace cynnl::vk::test
