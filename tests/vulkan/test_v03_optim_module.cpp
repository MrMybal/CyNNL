// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// v0.3 public optimizer module (roadmap N1, shaders/public/cynnl_optim.slang): a host kernel calling
// cynnlOptimUpdateParam over N parameters for several steps, compared parameter by parameter with the
// CPU reference cynnl::stepOptimizer + cynnl::updateEma (include/cynnl/core/optimizer.hpp).
//
// Tolerance, per value: |gpu - cpu| <= kAbsTol + kRelTol * |cpu| with kAbsTol = 1e-6, kRelTol = 1e-5.
// Sources of difference: float pow() for the bias corrections (double on the CPU, < 1 ulp after
// rounding), SPIR-V division / sqrt precision (2.5 ulp / inherited from inversesqrt), FMA contraction
// by the GPU compiler, and the EMA of "untouched" parameters (skipped on the GPU, recomputed on the
// CPU: one ulp). Over 12 steps with |p| <= ~1 the worst case measured on an RTX 3090 uses about a
// quarter of this budget (|d| ~ 2.5e-7).

#include "cynnl/core/optimizer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "vk_test_harness.hpp"
#include "optim_test_spv.hpp"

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

struct OptimParamsGpu { // CynnlOptimParams
    float learningRate;
    float beta1;
    float beta2;
    float epsilon;
    float momentum;
    float weightDecay;
    float emaDecay;
    uint32_t emaBiasWarmup;
};

struct OptimTestPC {
    uint32_t paramCount;
    uint32_t optimizerType;
    uint32_t emaEnabled;
    uint32_t step;
    float lossScale;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    OptimParamsGpu params;
};
static_assert(sizeof(OptimTestPC) == 64);

constexpr float kAbsTol = 1e-6f;
constexpr float kRelTol = 1e-5f;

struct Scenario {
    OptimizerConfig opt;
    EmaConfig ema;
    bool useMask = true;
    uint32_t steps = 12;
    uint32_t seed = 1;
};

float maxViolation(const std::vector<float>& gpu, const std::vector<float>& cpu) {
    // Largest |gpu - cpu| / (kAbsTol + kRelTol |cpu|): <= 1 passes.
    float worst = 0.0f;
    for (size_t i = 0; i < cpu.size(); ++i) {
        if (!std::isfinite(gpu[i])) return 1e9f;
        const float lim = kAbsTol + kRelTol * std::abs(cpu[i]);
        worst = std::max(worst, std::abs(gpu[i] - cpu[i]) / lim);
    }
    return worst;
}

void runScenario(VkTestHarness& h, const Scenario& sc) {
    constexpr uint32_t kN = 1000; // not a multiple of 64
    const bool adam = sc.opt.type == OptimizerType::Adam;
    CAPTURE(adam);
    CAPTURE(sc.useMask);
    CAPTURE(sc.ema.enabled);

    Rng rng(9000u + sc.seed);
    std::vector<float> params(kN), ema(kN), zeros(kN, 0.0f);
    std::vector<uint8_t> maskU8(kN, 1u);
    std::vector<uint32_t> maskU32(kN, 1u);
    std::vector<bool> untouched(kN, false);
    for (uint32_t i = 0; i < kN; ++i) {
        params[i] = rng.nextUniform(-1.0f, 1.0f);
        ema[i] = params[i]; // VkNetwork / CpuNetwork start with EMA == master
        if (sc.useMask) {
            maskU8[i] = (rng.nextUniform(0.0f, 1.0f) < 0.5f) ? 1u : 0u;
            maskU32[i] = maskU8[i];
        }
        // Sparse entries that never receive a gradient: the untouched fast path (needs no decay).
        untouched[i] = (maskU32[i] == 0u || sc.opt.weightDecay == 0.0f) && rng.nextUniform(0.0f, 1.0f) < 0.15f;
    }

    auto paramsBuf = h.makeHostStorageBuffer(params);
    auto mBuf = h.makeHostStorageBuffer(zeros);
    auto vBuf = h.makeHostStorageBuffer(zeros);
    auto emaBuf = h.makeHostStorageBuffer(ema);
    auto gradBuf = h.makeHostStorageBuffer(zeros);
    auto maskBuf = h.makeHostStorageBuffer(maskU32);
    auto changedBuf = h.makeEmptyHostStorageBuffer(kN * sizeof(uint32_t));

    ComputeKernelDesc kd{};
    kd.spirv = cynnl::shaders::getOptimTestSpv();
    kd.entryPoint = "mainOptimTest";
    kd.storageBufferCount = 7;
    kd.pushConstantBytes = sizeof(OptimTestPC);
    auto kRes = ComputeKernel::create(h.ctx(), kd);
    REQUIRE(kRes.ok());
    auto arenaRes = DescriptorArena::create(h.ctx());
    REQUIRE(arenaRes.ok());
    const std::vector<BufferSlice> bufs = {paramsBuf.slice(), mBuf.slice(), vBuf.slice(), emaBuf.slice(),
                                           gradBuf.slice(), maskBuf.slice(), changedBuf.slice()};

    OptimizerState st;
    st.init(kN, sc.opt);
    REQUIRE(st.currentLossScale == sc.opt.lossScale);
    const std::span<const uint8_t> cpuMask = sc.useMask ? std::span<const uint8_t>(maskU8)
                                                        : std::span<const uint8_t>();

    float worstP = 0.0f, worstM = 0.0f, worstV = 0.0f, worstE = 0.0f;
    std::vector<float> grads(kN);
    std::vector<float> prevP = params, prevM = zeros, prevE = ema; // GPU state before the step
    for (uint32_t step = 1; step <= sc.steps; ++step) {
        CAPTURE(step);
        for (uint32_t i = 0; i < kN; ++i) {
            // Raw, loss-scaled gradients; some exact zeros on touched parameters too.
            const bool zero = untouched[i] || rng.nextUniform(0.0f, 1.0f) < 0.05f;
            grads[i] = zero ? 0.0f : rng.nextUniform(-1.0f, 1.0f) * sc.opt.lossScale;
        }
        REQUIRE(gradBuf.uploadHost(grads.data(), grads.size() * sizeof(float)).ok());

        // CPU reference
        REQUIRE(stepOptimizer(params, grads, st, sc.opt, sc.opt.learningRate, cpuMask));
        REQUIRE(st.step == step);
        updateEma(ema, params, sc.ema, st.step);

        // GPU: the public module
        OptimTestPC pc{};
        pc.paramCount = kN;
        pc.optimizerType = static_cast<uint32_t>(sc.opt.type);
        pc.emaEnabled = sc.ema.enabled ? 1u : 0u;
        pc.step = step;
        pc.lossScale = sc.opt.lossScale;
        pc.params = {sc.opt.learningRate, sc.opt.beta1, sc.opt.beta2, sc.opt.epsilon, sc.opt.momentum,
                     sc.opt.weightDecay, sc.ema.decay, sc.ema.biasCorrectedWarmup ? 1u : 0u};
        Status bindSt = Status::success();
        REQUIRE(submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            bindSt = kRes.value().bind(cmd, bufs, &pc, sizeof(pc), &arenaRes.value(), BindingHint::Transient);
            if (bindSt.ok()) kRes.value().dispatch(cmd, (kN + 63u) / 64u);
            h.ctx().barrierToHost(cmd);
        }).ok());
        REQUIRE(bindSt.ok());

        std::vector<float> gP(kN), gM(kN), gV(kN), gE(kN);
        std::vector<uint32_t> changed(kN);
        REQUIRE(paramsBuf.downloadHost(gP.data(), kN * sizeof(float)).ok());
        REQUIRE(mBuf.downloadHost(gM.data(), kN * sizeof(float)).ok());
        REQUIRE(vBuf.downloadHost(gV.data(), kN * sizeof(float)).ok());
        REQUIRE(emaBuf.downloadHost(gE.data(), kN * sizeof(float)).ok());
        REQUIRE(changedBuf.downloadHost(changed.data(), kN * sizeof(uint32_t)).ok());

        worstP = std::max(worstP, maxViolation(gP, params));
        worstM = std::max(worstM, maxViolation(gM, st.m));
        if (adam) worstV = std::max(worstV, maxViolation(gV, st.v));
        if (sc.ema.enabled) worstE = std::max(worstE, maxViolation(gE, ema));

        for (uint32_t i = 0; i < kN; ++i) {
            const bool applyWd = sc.opt.weightDecay > 0.0f && maskU32[i] != 0u;
            const bool fastPath = grads[i] == 0.0f && prevM[i] == 0.0f && !applyWd &&
                                  (!sc.ema.enabled || prevE[i] == prevP[i]);
            CHECK(changed[i] == (fastPath ? 0u : 1u));
            if (untouched[i]) {
                // Fast path: unchanged parameter (bit-exact with the CPU), second moment stays 0.
                CHECK(gP[i] == params[i]);
                CHECK(gV[i] == 0.0f);
                CHECK(gM[i] == 0.0f);
            }
        }
        prevP = gP;
        prevM = gM;
        prevE = gE;
    }
    MESSAGE("cynnl_optim parity (" << std::string(adam ? "Adam" : "SGD") << ", mask=" << sc.useMask << ", ema="
            << sc.ema.enabled << "): worst |d|/(abs+rel*|cpu|) p=" << worstP << " m=" << worstM
            << " v=" << worstV << " ema=" << worstE);
    CHECK(worstP <= 1.0f);
    CHECK(worstM <= 1.0f);
    CHECK(worstV <= 1.0f);
    CHECK(worstE <= 1.0f);
}

} // namespace

TEST_CASE("Vulkan v0.3 N1: cynnl_optim matches the CPU optimizer parameter by parameter") {
    auto& h = VkTestHarness::shared();
    REQUIRE_MESSAGE(h.ok(), h.initError());

    Scenario adam{};
    adam.opt.type = OptimizerType::Adam;
    adam.opt.learningRate = 1e-2f;
    adam.opt.beta1 = 0.9f;
    adam.opt.beta2 = 0.99f;
    adam.opt.epsilon = 1e-15f;
    adam.opt.weightDecay = 1e-2f;
    adam.opt.lossScale = 128.0f;
    adam.ema.enabled = true;
    adam.ema.decay = 0.95f;
    adam.ema.biasCorrectedWarmup = true;
    adam.seed = 1;
    runScenario(h, adam);

    Scenario adamNoMask = adam; // decay on every parameter, EMA without warmup, eps = 1e-8
    adamNoMask.useMask = false;
    adamNoMask.opt.epsilon = 1e-8f;
    adamNoMask.ema.biasCorrectedWarmup = false;
    adamNoMask.seed = 2;
    runScenario(h, adamNoMask);

    Scenario adamNoEma = adam; // no weight decay, no EMA
    adamNoEma.opt.weightDecay = 0.0f;
    adamNoEma.ema.enabled = false;
    adamNoEma.seed = 3;
    runScenario(h, adamNoEma);

    Scenario sgd{};
    sgd.opt.type = OptimizerType::SGD;
    sgd.opt.learningRate = 5e-2f;
    sgd.opt.momentum = 0.9f;
    sgd.opt.weightDecay = 1e-2f; // coupled L2 on masked parameters
    sgd.opt.lossScale = 32.0f;
    sgd.ema.enabled = true;
    sgd.ema.decay = 0.9f;
    sgd.seed = 4;
    runScenario(h, sgd);

    Scenario sgdNoMask = sgd;
    sgdNoMask.useMask = false;
    sgdNoMask.opt.momentum = 0.0f;
    sgdNoMask.seed = 5;
    runScenario(h, sgdNoMask);
}
