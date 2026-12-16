// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "vk_test_harness.hpp"

#include "cynnl/vk/shader_source.hpp"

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
    // v0.4.1: compiled pipelines kept from one run to the next (CYNNL_VK_PIPELINE_CACHE=off: none),
    // and CyNNL's programs read from the build's folder when cynnl_vk embeds none.
    opt.pipelineCacheFile = testPipelineCacheFile();
    if (!hasEmbeddedSpirv()) opt.spirvDirectory = librarySpirvDirectory();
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
