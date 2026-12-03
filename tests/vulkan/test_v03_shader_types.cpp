// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// cynnl/vk/shader_types.hpp (roadmap I17): the C++ mirrors have the layout of the public Slang
// structs. Element 1 of each buffer is read (so the array stride is checked too) and every field
// must come back in declaration order.

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/shader_types.hpp"
#include "shader_types_test_spv.hpp"
#include "vk_test_harness.hpp"

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

// Fills every 32-bit word of `count` structs with base + word index, so a field read at the wrong
// offset (or with the wrong stride) returns a different number.
template <typename T>
std::vector<T> makeTagged(uint32_t base, uint32_t count = 2) {
    static_assert(sizeof(T) % 4 == 0);
    std::vector<T> v(count);
    std::vector<uint32_t> words(count * sizeof(T) / 4);
    for (uint32_t i = 0; i < words.size(); ++i) words[i] = base + i;
    std::memcpy(v.data(), words.data(), words.size() * 4);
    return v;
}

template <typename T>
std::vector<float> asFloats(const std::vector<T>& v) {
    std::vector<float> f(v.size() * sizeof(T) / 4);
    std::memcpy(f.data(), v.data(), f.size() * 4);
    return f;
}

} // namespace

TEST_CASE("Vulkan v0.3: shader_types.hpp mirrors the public Slang descriptor structs") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    const auto slices = makeTagged<EncodingSliceDesc>(1000);
    const auto levels = makeTagged<GridLevelDesc>(2000);
    const auto layers = makeTagged<LayerDesc>(3000);
    const auto coop = makeTagged<CoopLayerMeta>(4000);
    auto sBuf = h.makeHostStorageBuffer(asFloats(slices));
    auto gBuf = h.makeHostStorageBuffer(asFloats(levels));
    auto lBuf = h.makeHostStorageBuffer(asFloats(layers));
    auto cBuf = h.makeHostStorageBuffer(asFloats(coop));
    auto outBuf = h.makeEmptyHostStorageBuffer(40 * sizeof(uint32_t));

    ComputeKernelDesc kd{};
    kd.spirv = cynnl::shaders::getShaderTypesTestSpv();
    kd.entryPoint = "mainShaderTypes";
    kd.storageBufferCount = 5;
    auto kRes = ComputeKernel::create(h.ctx(), kd);
    REQUIRE_MESSAGE(kRes.ok(), kRes.status().message);
    auto arenaRes = DescriptorArena::create(h.ctx());
    REQUIRE(arenaRes.ok());
    const std::vector<BufferSlice> bufs = {sBuf.slice(), gBuf.slice(), lBuf.slice(), cBuf.slice(), outBuf.slice()};
    Status bindSt = Status::success();
    REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        bindSt = kRes.value().bind(cmd, bufs, nullptr, 0, &arenaRes.value(), BindingHint::Transient);
        if (bindSt.ok()) kRes.value().dispatch(cmd, 1);
        h.ctx().barrierToHost(cmd);
    }).ok());
    REQUIRE(bindSt.ok());

    std::vector<uint32_t> out(40);
    REQUIRE(outBuf.downloadHost(out.data(), out.size() * sizeof(uint32_t)).ok());
    // Element 1 starts at word sizeof(T)/4 of each tagged array.
    for (uint32_t i = 0; i < 12; ++i) CHECK(out[i] == 1000u + 12u + i);
    for (uint32_t i = 0; i < 4; ++i) CHECK(out[12 + i] == 2000u + 4u + i);
    for (uint32_t i = 0; i < 12; ++i) CHECK(out[16 + i] == 3000u + 12u + i);
    for (uint32_t i = 0; i < 12; ++i) CHECK(out[28 + i] == 4000u + 12u + i);

    // The named fields land where the Slang code reads them.
    CHECK(out[5] == slices[1].paramOffset);
    CHECK(out[15] == levels[1].isDense);
    CHECK(out[24] == layers[1].quantRowStride);
    CHECK(out[36] == coop[1].optWeightByteOff);
}
