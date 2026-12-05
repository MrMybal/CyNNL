// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.4 one inline interface for both paths (handoff request 11): tests/vulkan/shaders/
// inline_common_test.slang is ONE source built like Cyveyl's path tracers, with and without
// CYVEYL_COOPVEC, reaching the network through bound buffers or device addresses. Every variant is
// compared with VkNetwork::recordInfer on the same weights:
//   - a variant on the network's own path: <= 1e-4 (same arithmetic as the batch kernels);
//   - the FP16 variant against a CoopVec network: within parityTolerance(GpuCoopVec) (one model,
//     both paths).

#include "cynnl/core/network.hpp"
#include "cynnl/core/parity.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "vk_test_harness.hpp"
#include "inline_common_test_spv.hpp"
#include "inline_common_test_addr_spv.hpp"
#include "inline_common_test_coopvec_spv.hpp"
#include "inline_common_test_coopvec_addr_spv.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

struct InlineCommonPC {
    uint32_t sampleCount;
    uint32_t networkId;
    InlineInferAddresses net;
};
static_assert(sizeof(InlineCommonPC) == 96, "push constants of inline_common_test.slang");

constexpr uint32_t kSpvCapabilityCooperativeVectorNV = 5394u;
constexpr uint32_t kSpvOpCapability = 17u;

struct Variant {
    const char* name;
    bool coopVec;
    bool addresses;
    std::span<const uint32_t> spirv;
};

std::vector<Variant> variants() {
    return {
        {"fp16 / buffers", false, false, cynnl::shaders::getInlineCommonTestSpv()},
        {"fp16 / addresses", false, true, cynnl::shaders::getInlineCommonTestAddrSpv()},
        {"coopvec / buffers", true, false, cynnl::shaders::getInlineCommonTestCoopvecSpv()},
        {"coopvec / addresses", true, true, cynnl::shaders::getInlineCommonTestCoopvecAddrSpv()},
    };
}

bool declaresCapability(std::span<const uint32_t> spv, uint32_t capability) {
    size_t i = 5;
    while (i < spv.size()) {
        const uint32_t count = spv[i] >> 16u;
        if ((spv[i] & 0xFFFFu) == kSpvOpCapability && count >= 2u && spv[i + 1] == capability) {
            return true;
        }
        if (count == 0u) {
            break;
        }
        i += count;
    }
    return false;
}

NetworkConfig makeConfig() {
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(5, {
        {0, EncodingConfig::makeHashGrid3D(6, 2, 16, 1.5f, 12)},
        {3, EncodingConfig::makeFrequency(2, 4)},
    }, true);
    cfg.mlp.hiddenWidth = 64;
    cfg.mlp.hiddenLayers = 2;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::Sigmoid;
    cfg.loss = LossType::L2;
    cfg.optimizer.learningRate = 5e-3f;
    cfg.optimizer.lossScale = 64.0f;
    cfg.ema.enabled = false;
    cfg.networkCount = 2;
    cfg.seed = 2026;
    return cfg;
}

float maxRelDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
        const float denom = std::max(1.0f, std::max(std::abs(a[i]), std::abs(b[i])));
        mx = std::max(mx, std::abs(a[i] - b[i]) / denom);
    }
    return mx;
}

void checkNetwork(VkTestHarness& h, ExecutionBackend backend) {
    const HardwareCapabilities& caps = h.ctx().capabilities();
    const NetworkConfig cfg = makeConfig();
    auto cpu = CpuNetwork::create(cfg);
    REQUIRE(cpu.ok());

    VkNetworkCreateInfo vci;
    vci.config = cfg;
    vci.maxBatchSize = 256;
    vci.inferBackend = backend;
    vci.trainBackend = ExecutionBackend::GpuFp16;
    vci.enableTraining = false;
    vci.deviceAddressBuffers = true;
    auto vkRes = VkNetwork::create(h.ctx(), vci);
    REQUIRE_MESSAGE(vkRes.ok(), vkRes.status().message);
    VkNetwork& net = vkRes.value();
    REQUIRE(net.activeInferBackend() == backend);
    REQUIRE(net.uploadFromCpu(h.queue(), h.commandPool(), cpu.value()).ok());

    auto descRes = InlineEvalDescBuffer::create(h.ctx(), net, false);
    REQUIRE(descRes.ok());
    InlineEvalDescBuffer& descBuf = descRes.value();
    CHECK(((descBuf.desc().flags & kInlineFlagCoopVecReady) != 0u) == (backend == ExecutionBackend::GpuCoopVec));

    const InlineInferBindings bindings = inlineInferBindings(net, false);
    auto addrRes = inlineInferAddresses(net, false);
    REQUIRE_MESSAGE(addrRes.ok(), addrRes.status().message);
    const InlineInferAddresses addresses = addrRes.value();
    CHECK(addresses.mlpFp16 == bindings[InlineBinding::MlpFp16].address);
    CHECK(addresses.coopWeights != 0u);

    constexpr uint32_t N = 157; // edge lanes
    const uint32_t inDim = net.inputDim();
    const uint32_t outDim = net.outputDim();
    std::vector<float> in(static_cast<size_t>(N) * inDim);
    Rng rng(99);
    for (auto& x : in) x = rng.nextUniform(0.0f, 1.0f);
    auto inBuf = h.makeHostStorageBuffer(in);
    auto refBuf = h.makeEmptyHostStorageBuffer(static_cast<VkDeviceSize>(N) * outDim * sizeof(float));
    auto outBuf = h.makeEmptyHostStorageBuffer(static_cast<VkDeviceSize>(N) * outDim * sizeof(float));
    auto arenaRes = DescriptorArena::create(h.ctx());
    REQUIRE(arenaRes.ok());

    using B = InlineBinding;
    const std::vector<BufferSlice> bufs = {
        descBuf.slice(),
        bindings[B::EncodingSlices], bindings[B::GridLevels], bindings[B::EncodingParamsFp16],
        bindings[B::MlpLayers], bindings[B::MlpFp16],
        bindings[B::CoopLayers], bindings[B::CoopWeights], bindings[B::CoopBiases],
        inBuf.slice(), outBuf.slice()};

    for (const Variant& v : variants()) {
        CAPTURE(v.name);
        CAPTURE(executionBackendName(backend));
        CHECK(declaresCapability(v.spirv, kSpvCapabilityCooperativeVectorNV) == v.coopVec);
        if (v.coopVec && !caps.supportsCoopVec) {
            continue; // the host loads the CoopVec variant only where the device enabled it
        }
        if (v.addresses && !caps.supportsInt64) {
            continue;
        }
        ComputeKernelDesc kd{};
        kd.spirv = v.spirv;
        kd.entryPoint = "mainInlineCommon";
        kd.storageBufferCount = static_cast<uint32_t>(bufs.size());
        kd.pushConstantBytes = sizeof(InlineCommonPC);
        auto kRes = ComputeKernel::create(h.ctx(), kd);
        REQUIRE_MESSAGE(kRes.ok(), kRes.status().message);
        ComputeKernel& kernel = kRes.value();

        for (uint32_t networkId = 0; networkId < cfg.networkCount; ++networkId) {
            const InlineCommonPC pc{N, networkId, addresses};
            Status bindStatus = Status::success();
            REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
                (void)net.recordInfer(cmd, inBuf.slice(), refBuf.slice(), N, false, networkId);
                h.ctx().barrierComputeToCompute(cmd);
                bindStatus = kernel.bind(cmd, bufs, &pc, sizeof(pc), &arenaRes.value(), BindingHint::Transient);
                if (bindStatus.ok()) kernel.dispatch(cmd, (N + 63u) / 64u);
            }).ok());
            REQUIRE(bindStatus.ok());
            std::vector<float> ref(static_cast<size_t>(N) * outDim), got(ref.size());
            REQUIRE(refBuf.downloadHost(ref.data(), ref.size() * sizeof(float)).ok());
            REQUIRE(outBuf.downloadHost(got.data(), got.size() * sizeof(float)).ok());
            const float diff = maxRelDiff(ref, got);
            CAPTURE(networkId);
            CAPTURE(diff);
            // The CoopVec variant on a CoopVec network, and every variant on an FP16 network (the
            // CoopVec variant falls back to FP16 there), run the batch path's arithmetic.
            const bool samePath = (backend == ExecutionBackend::GpuFp16) || v.coopVec;
            CHECK(diff <= (samePath ? 1e-4f : parityTolerance(ExecutionBackend::GpuCoopVec)));
        }
    }
}

} // namespace

TEST_CASE("v0.4: cynnlEvalInline, one source in both Cyveyl variants") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    if (!h.ctx().capabilities().supportsBufferDeviceAddress) {
        MESSAGE("bufferDeviceAddress not enabled: skipped");
        return;
    }
    SUBCASE("FP16 network") {
        checkNetwork(h, ExecutionBackend::GpuFp16);
    }
    SUBCASE("CoopVec network") {
        if (!h.ctx().capabilities().supportsCoopVec) {
            MESSAGE("no VK_NV_cooperative_vector: CoopVec network skipped");
            return;
        }
        checkNetwork(h, ExecutionBackend::GpuCoopVec);
    }
}

TEST_CASE("v0.4: inlineInferAddresses needs deviceAddressBuffers") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());
    VkNetworkCreateInfo vci;
    vci.config = makeConfig();
    vci.maxBatchSize = 64;
    vci.enableTraining = false;
    auto net = VkNetwork::create(h.ctx(), vci);
    REQUIRE(net.ok());
    CHECK_FALSE(inlineInferAddresses(net.value(), false).ok());
}
