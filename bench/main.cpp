// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// cynnl-bench: Vulkan Timestamp Query benchmark suite for CyNNL
//   1. Pure MLP inference (1M, 1440p 3.68M, 4K 8.29M) across 3x16, 2x32, 3x48, 3x64, 4x64, 3x128
//      on GpuFp16, GpuDp4a, GpuCoopMat, GpuCoopVec.
//   2. Graphical encoding throughput (HashGrid3D 16L, Grid2D, SH L=3, OneBlob, Composite NRC).
//   3. Online NRC training target (1 & 4 steps on 16,384 & 32,768 samples:
//      Composite(HashGrid3D + SH + OneBlob) -> MLP 4x64 -> RelativeL2 -> CoopMat + Adam + EMA).
//   4. End-to-end unfused vs fused inference.
// Options: --backends=fp16,dp4a,coopmat,coopvec restricts sections 1 and 4 to those backends
// (section 4 defaults to CoopMat / CoopVec); --sections=infer,encoding,training,fused selects the
// sections; --fused-only (alias --v02) skips sections 1 and 2.

#include "cynnl/core/network.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace cynnl;
using namespace cynnl::vk;
using namespace cynnl::vk::test;

namespace {

// Command-line selection (empty = everything the device supports).
struct BenchOptions {
    std::vector<ExecutionBackend> backends; // --backends=fp16,dp4a,coopmat,coopvec
    bool infer = true;                      // --sections=infer,encoding,training,fused
    bool encoding = true;
    bool training = true;
    bool fused = true;
    std::string error;
};

std::vector<std::string> splitCommaList(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        const size_t end = s.find(',', start);
        const std::string tok = s.substr(start, (end == std::string::npos) ? std::string::npos : end - start);
        if (!tok.empty()) out.push_back(tok);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return out;
}

BenchOptions parseBenchOptions(int argc, char** argv) {
    BenchOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--v02" || arg == "--fused-only") {
            o.infer = false;
            o.encoding = false;
        } else if (arg.rfind("--backends=", 0) == 0) {
            for (const auto& tok : splitCommaList(arg.substr(11))) {
                if (tok == "fp16") o.backends.push_back(ExecutionBackend::GpuFp16);
                else if (tok == "dp4a") o.backends.push_back(ExecutionBackend::GpuDp4a);
                else if (tok == "coopmat") o.backends.push_back(ExecutionBackend::GpuCoopMat);
                else if (tok == "coopvec") o.backends.push_back(ExecutionBackend::GpuCoopVec);
                else o.error = "unknown backend '" + tok + "'";
            }
        } else if (arg.rfind("--sections=", 0) == 0) {
            o.infer = o.encoding = o.training = o.fused = false;
            for (const auto& tok : splitCommaList(arg.substr(11))) {
                if (tok == "infer") o.infer = true;
                else if (tok == "encoding") o.encoding = true;
                else if (tok == "training") o.training = true;
                else if (tok == "fused") o.fused = true;
                else o.error = "unknown section '" + tok + "'";
            }
        } else {
            o.error = "unknown argument '" + arg + "'";
        }
    }
    return o;
}

// Keeps the backends of `defaults` (in that order) when no --backends filter is given, otherwise
// the requested ones the device supports.
std::vector<ExecutionBackend> selectBackends(const BenchOptions& opt, const HardwareCapabilities& caps,
                                             const std::vector<ExecutionBackend>& defaults) {
    if (opt.backends.empty()) return defaults;
    std::vector<ExecutionBackend> out;
    for (ExecutionBackend b : opt.backends) {
        const bool ok = (b == ExecutionBackend::GpuFp16) ||
                        (b == ExecutionBackend::GpuDp4a && caps.supportsDp4a) ||
                        (b == ExecutionBackend::GpuCoopMat && caps.canUseCoopMat16x16x16) ||
                        (b == ExecutionBackend::GpuCoopVec && caps.supportsCoopVec);
        if (ok && std::find(out.begin(), out.end(), b) == out.end()) out.push_back(b);
    }
    return out;
}

const char* backendName(ExecutionBackend b) {
    switch (b) {
    case ExecutionBackend::CpuRef:     return "CpuRef";
    case ExecutionBackend::GpuFp16:    return "GpuFp16";
    case ExecutionBackend::GpuDp4a:    return "GpuDp4a";
    case ExecutionBackend::GpuCoopMat: return "GpuCoopMat";
    case ExecutionBackend::GpuCoopVec: return "GpuCoopVec";
    case ExecutionBackend::Auto:       return "Auto";
    }
    return "Unknown";
}

// Allocate DEVICE_LOCAL buffer and fill with random floats via staging copy
GpuBuffer makeDeviceBufferFilled(const VkTestHarness& h, size_t floatCount, float lo, float hi, uint64_t seed) {
    const VkDeviceSize bytes = std::max<VkDeviceSize>(16, floatCount * sizeof(float));
    auto devRes = GpuBuffer::create(
        h.ctx(), bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!devRes.ok()) {
        std::cerr << "Failed to allocate device buffer (" << (bytes >> 20) << " MB): "
                  << devRes.status().message << "\n";
        return {};
    }
    auto devBuf = std::move(devRes.value());

    // Fill via chunked staging (up to 64 MB staging chunk) so 8.29M x 64 works easily
    const size_t chunkFloats = std::min<size_t>(floatCount, 16u * 1024u * 1024u);
    std::vector<float> hostChunk(chunkFloats);
    Rng rng(seed);
    for (auto& x : hostChunk) x = rng.nextUniform(lo, hi);

    auto stgRes = GpuBuffer::create(
        h.ctx(), chunkFloats * sizeof(float),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return {};
    auto stg = std::move(stgRes.value());
    (void)stg.uploadHost(hostChunk.data(), chunkFloats * sizeof(float));

    (void)submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
        size_t offsetFloats = 0;
        while (offsetFloats < floatCount) {
            const size_t n = std::min(chunkFloats, floatCount - offsetFloats);
            VkBufferCopy cp{0, offsetFloats * sizeof(float), n * sizeof(float)};
            h.ctx().table().vkCmdCopyBuffer(cmd, stg.handle(), devBuf.handle(), 1, &cp);
            offsetFloats += n;
        }
    });
    return devBuf;
}

GpuBuffer makeDeviceBufferEmpty(const VkTestHarness& h, VkDeviceSize bytes) {
    auto res = GpuBuffer::create(
        h.ctx(), std::max<VkDeviceSize>(16, bytes),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    return res.ok() ? std::move(res.value()) : GpuBuffer{};
}

// Measures median GPU time in milliseconds using Vulkan Timestamp Queries
double measureGpuMs(const VkTestHarness& h, const VkTimestampProfiler& prof,
                    int warmupRuns, int measuredRuns,
                    const std::function<void(VkCommandBuffer)>& workFn) {
    for (int w = 0; w < warmupRuns; ++w) {
        (void)submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            workFn(cmd);
        });
    }

    std::vector<double> samplesMs;
    samplesMs.reserve(measuredRuns);
    for (int r = 0; r < measuredRuns; ++r) {
        (void)submitOneShot(h.ctx(), h.queue(), h.commandPool(), [&](VkCommandBuffer cmd) {
            prof.reset(cmd, 2);
            prof.writeTimestamp(cmd, 0, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
            workFn(cmd);
            prof.writeTimestamp(cmd, 1, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
        });
        auto ticks = prof.readResults(2);
        if (ticks.ok()) {
            samplesMs.push_back(prof.ticksToMs(ticks.value()[0], ticks.value()[1]));
        }
    }
    if (samplesMs.empty()) return 0.0;
    std::sort(samplesMs.begin(), samplesMs.end());
    return samplesMs[samplesMs.size() / 2];
}

void runPureInferenceBench(const VkTestHarness& h, const VkTimestampProfiler& prof, const BenchOptions& opt) {
    std::cout << "\n=========================================================================================\n";
    std::cout << "1. PURE MLP INFERENCE BENCHMARK (DEVICE_LOCAL VRAM, Vulkan Timestamp Queries)\n";
    std::cout << "=========================================================================================\n";

    struct MlpSpec { const char* name; uint32_t inDim; uint32_t layers; uint32_t width; };
    const MlpSpec specs[] = {
        {"3x16", 16, 3, 16},
        {"2x32", 32, 2, 32},
        {"3x48", 48, 3, 48},
        {"3x64", 64, 3, 64},
        {"4x64", 64, 4, 64},
        {"3x128", 64, 3, 128}
    };

    struct BatchSpec { const char* label; uint32_t count; };
    const BatchSpec batches[] = {
        {"1.00M",       1000000u},
        {"3.68M (1440p)", 3686400u},
        {"8.29M (4K)",    8294400u}
    };

    const auto& caps = h.ctx().capabilities();
    std::vector<ExecutionBackend> backends = {ExecutionBackend::GpuFp16};
    if (caps.supportsDp4a) backends.push_back(ExecutionBackend::GpuDp4a);
    if (caps.canUseCoopMat16x16x16) backends.push_back(ExecutionBackend::GpuCoopMat);
    if (caps.supportsCoopVec) backends.push_back(ExecutionBackend::GpuCoopVec);
    backends = selectBackends(opt, caps, backends);

    // Pre-allocate max DEVICE_LOCAL input (8.29M x 64) and output (8.29M x 3) once
    constexpr uint32_t kMaxSamples = 8294400u;
    auto encInBuf = makeDeviceBufferFilled(h, static_cast<size_t>(kMaxSamples) * 64u, -1.0f, 1.0f, 101);
    auto outBuf = makeDeviceBufferEmpty(h, static_cast<VkDeviceSize>(kMaxSamples) * 3u * sizeof(float));

    std::printf("%-7s | %-14s | %-11s | %9s | %12s\n",
                "MLP", "Samples", "Backend", "Time (ms)", "M evals/s");
    std::printf("--------+----------------+-------------+-----------+-------------\n");

    for (const auto& sp : specs) {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeIdentity(sp.inDim);
        cfg.mlp.hiddenWidth = sp.width;
        cfg.mlp.hiddenLayers = sp.layers;
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = Activation::ReLU;
        cfg.mlp.outputActivation = Activation::None;
        cfg.mlp.useBias = true;
        cfg.seed = 42;

        auto cpuRes = CpuNetwork::create(cfg);
        if (!cpuRes.ok()) continue;

        for (ExecutionBackend b : backends) {
            VkNetworkCreateInfo vci;
            vci.config = cfg;
            vci.maxBatchSize = kMaxSamples;
            vci.inferBackend = b;
            vci.trainBackend = ExecutionBackend::GpuFp16;
            vci.enableTraining = false;

            auto vkRes = VkNetwork::create(h.ctx(), vci);
            if (!vkRes.ok()) continue;
            auto& vkNet = vkRes.value();
            (void)vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value());

            for (const auto& bs : batches) {
                const VkDeviceSize inBytes = static_cast<VkDeviceSize>(bs.count) * sp.inDim * sizeof(float);
                const VkDeviceSize outBytes = static_cast<VkDeviceSize>(bs.count) * 3u * sizeof(float);
                const double ms = measureGpuMs(h, prof, 3, 7, [&](VkCommandBuffer cmd) {
                    vkNet.recordInferMlpOnly(cmd, encInBuf.slice(0, inBytes), outBuf.slice(0, outBytes),
                                             bs.count, true, 0);
                });
                const double mEvalsPerSec = (ms > 0.0) ? (static_cast<double>(bs.count) / (ms * 1e3)) : 0.0;
                std::printf("%-7s | %-14s | %-11s | %9.3f | %12.1f\n",
                            sp.name, bs.label, backendName(vkNet.activeInferBackend()), ms, mEvalsPerSec);
            }
        }
        std::printf("--------+----------------+-------------+-----------+-------------\n");
    }
}

void runEncodingBench(const VkTestHarness& h, const VkTimestampProfiler& prof) {
    std::cout << "\n=========================================================================================\n";
    std::cout << "2. GRAPHICAL ENCODINGS BENCHMARK (1.00M & 3.68M 1440p samples, DEVICE_LOCAL VRAM)\n";
    std::cout << "=========================================================================================\n";

    struct EncCase { const char* name; EncodingConfig cfg; };
    std::vector<EncCase> cases;
    cases.push_back({"HashGrid3D (16L x 2F, 2^15)", EncodingConfig::makeHashGrid3D(16, 2, 16, 1.4f, 15)});
    cases.push_back({"Grid2D (8L x 2F)",            EncodingConfig::makeGrid2D(8, 2, 16, 1.5f)});
    cases.push_back({"SphericalHarmonics (L=3)",    EncodingConfig::makeSphericalHarmonics(3, true)});
    cases.push_back({"OneBlob (16 bins)",           EncodingConfig::makeOneBlob(1, 16)});
    cases.push_back({"Composite NRC (HG16+SH3+OB16)", EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(16, 2, 16, 1.4f, 15)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 16)}
    }, true)});

    constexpr uint32_t kBatch1M = 1000000u;
    constexpr uint32_t kBatch1440p = 3686400u;
    auto inBuf = makeDeviceBufferFilled(h, static_cast<size_t>(kBatch1440p) * 7u, 0.05f, 0.95f, 202);
    auto outBuf = makeDeviceBufferEmpty(h, static_cast<VkDeviceSize>(kBatch1440p) * 64u * sizeof(float));

    std::printf("%-30s | %6s | %11s | %11s | %12s\n",
                "Encoding", "OutDim", "1M (ms)", "1440p (ms)", "1440p M/s");
    std::printf("-------------------------------+--------+-------------+-------------+-------------\n");

    for (const auto& ec : cases) {
        NetworkConfig cfg;
        cfg.encoding = ec.cfg;
        cfg.mlp.hiddenWidth = 32;
        cfg.mlp.hiddenLayers = 1;
        cfg.mlp.outputDim = 3;

        auto cpuRes = CpuNetwork::create(cfg);
        if (!cpuRes.ok()) continue;

        VkNetworkCreateInfo vci{cfg, kBatch1440p, ExecutionBackend::GpuFp16, ExecutionBackend::GpuFp16, false};
        auto vkRes = VkNetwork::create(h.ctx(), vci);
        if (!vkRes.ok()) continue;
        auto& vkNet = vkRes.value();
        (void)vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value());

        const double ms1M = measureGpuMs(h, prof, 3, 7, [&](VkCommandBuffer cmd) {
            vkNet.recordEncode(cmd,
                inBuf.slice(0, static_cast<VkDeviceSize>(kBatch1M) * vkNet.inputDim() * sizeof(float)),
                outBuf.slice(0, static_cast<VkDeviceSize>(kBatch1M) * vkNet.encodedDim() * sizeof(float)),
                kBatch1M, true, 0);
        });
        const double ms1440 = measureGpuMs(h, prof, 3, 7, [&](VkCommandBuffer cmd) {
            vkNet.recordEncode(cmd,
                inBuf.slice(0, static_cast<VkDeviceSize>(kBatch1440p) * vkNet.inputDim() * sizeof(float)),
                outBuf.slice(0, static_cast<VkDeviceSize>(kBatch1440p) * vkNet.encodedDim() * sizeof(float)),
                kBatch1440p, true, 0);
        });
        const double mPerSec = (ms1440 > 0.0) ? (static_cast<double>(kBatch1440p) / (ms1440 * 1e3)) : 0.0;
        std::printf("%-30s | %6u | %11.3f | %11.3f | %12.1f\n",
                    ec.name, vkNet.encodedDim(), ms1M, ms1440, mPerSec);
    }
}

void runNrcOnlineTrainingBench(const VkTestHarness& h, const VkTimestampProfiler& prof) {
    std::cout << "\n=========================================================================================\n";
    std::cout << "3. NRC ONLINE TRAINING BENCHMARK (Composite(HashGrid3D + SH3 + OneBlob) -> MLP 4x64\n";
    std::cout << "   -> SafeExp -> RelativeL2 -> Backward + Adam + EMA)\n";
    std::cout << "=========================================================================================\n";

    // Standard real-time NRC config: 12-level HashGrid3D (2^14 entries/level, 2F) + SH3 + OneBlob(8) -> 48 -> MLP 4x64
    NetworkConfig cfg;
    cfg.encoding = EncodingConfig::makeComposite(7, {
        {0, EncodingConfig::makeHashGrid3D(12, 2, 16, 1.4f, 14)},
        {3, EncodingConfig::makeSphericalHarmonics(3, true)},
        {6, EncodingConfig::makeOneBlob(1, 8)}
    }, true);
    cfg.mlp.hiddenWidth = 64;
    cfg.mlp.hiddenLayers = 4;
    cfg.mlp.outputDim = 3;
    cfg.mlp.hiddenActivation = Activation::ReLU;
    cfg.mlp.outputActivation = Activation::SafeExp;
    cfg.mlp.safeExpMaxLog = 8.0f;
    cfg.loss = LossType::RelativeL2;
    cfg.lossEpsilon = 1e-2f;
    cfg.optimizer.type = OptimizerType::Adam;
    cfg.optimizer.learningRate = 1e-2f;
    cfg.optimizer.encodingLearningRate = 1e-2f;
    cfg.optimizer.lossScale = 128.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.99f;
    cfg.seed = 2026;

    auto cpuRes = CpuNetwork::create(cfg);
    if (!cpuRes.ok()) return;

    constexpr uint32_t kMaxTrain = 32768u;
    auto inBuf = makeDeviceBufferFilled(h, static_cast<size_t>(kMaxTrain) * 7u, 0.05f, 0.95f, 303);
    auto tgtBuf = makeDeviceBufferFilled(h, static_cast<size_t>(kMaxTrain) * 3u, 0.1f, 10.0f, 404);

    const uint32_t sampleCounts[] = {16384u, 32768u};
    std::vector<ExecutionBackend> trainBackends = {ExecutionBackend::GpuFp16};
    if (h.ctx().capabilities().canUseCoopMat16x16x16 && h.ctx().capabilities().coopMatSupportsFp32Accum) {
        trainBackends.push_back(ExecutionBackend::GpuCoopMat);
    }

    std::printf("%-11s | %8s | %12s | %13s | %10s\n",
                "Backend", "Samples", "1 step (ms)", "4 steps (ms)", "Speedup");
    std::printf("------------+----------+--------------+---------------+-----------\n");

    double fp16FourStep16k = 0.0;
    double fp16FourStep32k = 0.0;

    for (ExecutionBackend tb : trainBackends) {
        // Use matching infer backend (CoopMat for CoopMat train, FP16 for FP16 train)
        VkNetworkCreateInfo vci{cfg, kMaxTrain, tb, tb, true};
        auto vkRes = VkNetwork::create(h.ctx(), vci);
        if (!vkRes.ok()) continue;
        auto& vkNet = vkRes.value();
        (void)vkNet.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value());

        for (uint32_t sc : sampleCounts) {
            const VkDeviceSize inBytes = static_cast<VkDeviceSize>(sc) * 7u * sizeof(float);
            const VkDeviceSize tgtBytes = static_cast<VkDeviceSize>(sc) * 3u * sizeof(float);

            const double ms1 = measureGpuMs(h, prof, 5, 15, [&](VkCommandBuffer cmd) {
                vkNet.recordTrainStep(cmd, inBuf.slice(0, inBytes), tgtBuf.slice(0, tgtBytes), sc, 0);
            });
            const double ms4 = measureGpuMs(h, prof, 5, 15, [&](VkCommandBuffer cmd) {
                for (int s = 0; s < 4; ++s) {
                    vkNet.recordTrainStep(cmd, inBuf.slice(0, inBytes), tgtBuf.slice(0, tgtBytes), sc, 0);
                }
            });

            if (tb == ExecutionBackend::GpuFp16) {
                if (sc == 16384u) fp16FourStep16k = ms4;
                else fp16FourStep32k = ms4;
                std::printf("%-11s | %8u | %12.3f | %13.3f | %9s\n",
                            backendName(vkNet.activeTrainBackend()), sc, ms1, ms4, "1.00x");
            } else {
                const double ref = (sc == 16384u) ? fp16FourStep16k : fp16FourStep32k;
                const double spd = (ms4 > 0.0) ? (ref / ms4) : 0.0;
                std::printf("%-11s | %8u | %12.3f | %13.3f | %8.2fx\n",
                            backendName(vkNet.activeTrainBackend()), sc, ms1, ms4, spd);
            }
        }
    }

    // Also measure pure 4x64 MLP Online Training (TriangleWave NRC fallback, zero HashGrid memory!)
    if (h.ctx().capabilities().canUseCoopMat16x16x16 && h.ctx().capabilities().coopMatSupportsFp32Accum) {
        NetworkConfig twCfg = cfg;
        twCfg.encoding = EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeTriangleWave(3, 6, true)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, 8)}
        }, true);
        auto twCpu = CpuNetwork::create(twCfg);
        VkNetworkCreateInfo vci{twCfg, kMaxTrain, ExecutionBackend::GpuCoopMat, ExecutionBackend::GpuCoopMat, true};
        auto twVk = VkNetwork::create(h.ctx(), vci);
        if (twCpu.ok() && twVk.ok()) {
            auto& vkNet = twVk.value();
            (void)vkNet.uploadFromCpu(h.queue(), h.commandPool(), twCpu.value());
            std::printf("------------+----------+--------------+---------------+-----------\n");
            for (uint32_t sc : sampleCounts) {
                const VkDeviceSize inBytes = static_cast<VkDeviceSize>(sc) * 7u * sizeof(float);
                const VkDeviceSize tgtBytes = static_cast<VkDeviceSize>(sc) * 3u * sizeof(float);
                const double ms1 = measureGpuMs(h, prof, 5, 15, [&](VkCommandBuffer cmd) {
                    vkNet.recordTrainStep(cmd, inBuf.slice(0, inBytes), tgtBuf.slice(0, tgtBytes), sc, 0);
                });
                const double ms4 = measureGpuMs(h, prof, 5, 15, [&](VkCommandBuffer cmd) {
                    for (int s = 0; s < 4; ++s) {
                        vkNet.recordTrainStep(cmd, inBuf.slice(0, inBytes), tgtBuf.slice(0, tgtBytes), sc, 0);
                    }
                });
                std::printf("%-11s | %8u | %12.3f | %13.3f | %9s\n",
                            "CoopMat(TW)", sc, ms1, ms4, "NRC-Lite");
            }
        }
    }
}

void runFusedVsUnfusedBench(const VkTestHarness& h, const VkTimestampProfiler& prof, const BenchOptions& opt) {
    std::cout << "\n=========================================================================================================\n";
    std::cout << "4. CYNNL v0.2 END-TO-END INFERENCE: UNFUSED (2-pass FP32) vs FUSED (1-pass FP16 HashGrid/Grid2D + MLP)\n";
    std::cout << "=========================================================================================================\n";

    struct FusedCase {
        const char* name;
        NetworkConfig cfg;
        std::vector<std::pair<const char*, uint32_t>> batches;
    };

    auto makeNrcUltra = []() {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeHashGrid3D(12, 2, 16, 1.4f, 14)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, 8)}
        }, true);
        cfg.mlp.hiddenWidth = 64;
        cfg.mlp.hiddenLayers = 4;
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = Activation::ReLU;
        cfg.mlp.outputActivation = Activation::SafeExp;
        cfg.mlp.safeExpMaxLog = 8.0f;
        cfg.seed = 20261;
        return cfg;
    };

    auto makeNrcBalanced = []() {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeComposite(7, {
            {0, EncodingConfig::makeHashGrid3D(10, 2, 16, 1.4f, 14)},
            {3, EncodingConfig::makeSphericalHarmonics(3, true)},
            {6, EncodingConfig::makeOneBlob(1, 8)}
        }, true);
        cfg.mlp.hiddenWidth = 64;
        cfg.mlp.hiddenLayers = 3;
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = Activation::ReLU;
        cfg.mlp.outputActivation = Activation::SafeExp;
        cfg.mlp.safeExpMaxLog = 8.0f;
        cfg.seed = 20262;
        return cfg;
    };

    auto makeNrcLite = []() {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeComposite(6, {
            {0, EncodingConfig::makeTriangleWave(3, 6, true)},
            {3, EncodingConfig::makeSphericalHarmonics(2, true)}
        }, true);
        cfg.mlp.hiddenWidth = 32;
        cfg.mlp.hiddenLayers = 2;
        cfg.mlp.outputDim = 3;
        cfg.mlp.hiddenActivation = Activation::ReLU;
        cfg.mlp.outputActivation = Activation::SafeExp;
        cfg.mlp.safeExpMaxLog = 8.0f;
        cfg.seed = 20263;
        return cfg;
    };

    auto makeNtc2D = [](uint32_t layers, uint32_t width) {
        NetworkConfig cfg;
        cfg.encoding = EncodingConfig::makeGrid2D(8, 2, 16, 1.5f);
        cfg.mlp.hiddenWidth = width;
        cfg.mlp.hiddenLayers = layers;
        cfg.mlp.outputDim = 4;
        cfg.mlp.hiddenActivation = Activation::ReLU;
        cfg.mlp.outputActivation = Activation::Sigmoid;
        cfg.seed = 20264 + layers;
        return cfg;
    };

    constexpr uint32_t k1M = 1000000u;
    constexpr uint32_t k1440p = 3686400u;

    std::vector<FusedCase> cases;
    cases.push_back({"NRC Ultra (HG12+SH3+OB8 -> 4x64)", makeNrcUltra(),
                     {{"1.00M", k1M}, {"3.68M (1440p)", k1440p}}});
    cases.push_back({"NRC Balanced (HG10+SH3+OB8 -> 3x64)", makeNrcBalanced(),
                     {{"1.00M", k1M}, {"3.68M (1440p)", k1440p}}});
    cases.push_back({"NRC Lite (TW6+SH2 -> 2x32)", makeNrcLite(),
                     {{"1.00M", k1M}, {"3.68M (1440p)", k1440p}}});
    cases.push_back({"NTC 2D (Grid2D 8L -> 2x32)", makeNtc2D(2, 32),
                     {{"3.68M (1440p)", k1440p}}});
    cases.push_back({"NTC 2D (Grid2D 8L -> 3x64)", makeNtc2D(3, 64),
                     {{"3.68M (1440p)", k1440p}}});

    const auto& caps = h.ctx().capabilities();
    std::vector<ExecutionBackend> backends;
    if (caps.canUseCoopMat16x16x16) backends.push_back(ExecutionBackend::GpuCoopMat);
    if (caps.supportsCoopVec) backends.push_back(ExecutionBackend::GpuCoopVec);
    if (backends.empty()) backends.push_back(ExecutionBackend::GpuFp16);
    backends = selectBackends(opt, caps, backends);

    auto inBuf = makeDeviceBufferFilled(h, static_cast<size_t>(k1440p) * 7u, 0.05f, 0.95f, 505);
    auto outBuf = makeDeviceBufferEmpty(h, static_cast<VkDeviceSize>(k1440p) * 4u * sizeof(float));

    std::printf("%-36s | %-13s | %-10s | %10s | %10s | %8s | %13s\n",
                "Workload", "Samples", "Backend", "Unfused ms", "Fused ms", "Speedup", "VRAM (U -> F)");
    std::printf("-------------------------------------+---------------+------------+------------+------------+----------+--------------\n");

    for (const auto& fc : cases) {
        auto cpuRes = CpuNetwork::create(fc.cfg);
        if (!cpuRes.ok()) continue;

        for (ExecutionBackend b : backends) {
            // Create Fused network once for max batch (zero encodedScratchBuf!)
            VkNetworkCreateInfo vciFused;
            vciFused.config = fc.cfg;
            vciFused.maxInferBatchSize = k1440p;
            vciFused.maxTrainBatchSize = 0;
            vciFused.inferBackend = b;
            vciFused.trainBackend = ExecutionBackend::GpuFp16;
            vciFused.enableTraining = false;
            vciFused.enableFusedInference = true;
            auto fusRes = VkNetwork::create(h.ctx(), vciFused);
            if (!fusRes.ok()) continue;
            auto& netFus = fusRes.value();
            (void)netFus.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value());

            for (const auto& [bLabel, bCount] : fc.batches) {
                const VkDeviceSize inBytes = static_cast<VkDeviceSize>(bCount) * netFus.inputDim() * sizeof(float);
                const VkDeviceSize outBytes = static_cast<VkDeviceSize>(bCount) * netFus.outputDim() * sizeof(float);

                const double msFused = measureGpuMs(h, prof, 3, 7, [&](VkCommandBuffer cmd) {
                    netFus.recordInfer(cmd, inBuf.slice(0, inBytes), outBuf.slice(0, outBytes), bCount, true, 0);
                });

                // Unfused network sized for this batch (allocates encodedScratchBuf)
                VkNetworkCreateInfo vciUnf = vciFused;
                vciUnf.maxInferBatchSize = bCount;
                vciUnf.enableFusedInference = false;
                auto unfRes = VkNetwork::create(h.ctx(), vciUnf);

                double msUnf = 0.0;
                double unfMb = 0.0;
                const double fusMb = static_cast<double>(netFus.allocatedDeviceMemoryBytes()) / (1024.0 * 1024.0);
                if (unfRes.ok()) {
                    auto& netUnf = unfRes.value();
                    (void)netUnf.uploadFromCpu(h.queue(), h.commandPool(), cpuRes.value());
                    unfMb = static_cast<double>(netUnf.allocatedDeviceMemoryBytes()) / (1024.0 * 1024.0);
                    msUnf = measureGpuMs(h, prof, 3, 7, [&](VkCommandBuffer cmd) {
                        netUnf.recordInfer(cmd, inBuf.slice(0, inBytes), outBuf.slice(0, outBytes), bCount, true, 0);
                    });
                }

                char vramStr[32];
                if (msUnf > 0.0) {
                    std::snprintf(vramStr, sizeof(vramStr), "%.0f -> %.1f MB", unfMb, fusMb);
                    const double spd = (msFused > 0.0) ? (msUnf / msFused) : 0.0;
                    std::printf("%-36s | %-13s | %-10s | %10.3f | %10.3f | %7.2fx | %13s\n",
                                fc.name, bLabel, backendName(netFus.activeInferBackend()),
                                msUnf, msFused, spd, vramStr);
                } else {
                    std::snprintf(vramStr, sizeof(vramStr), "OOM -> %.1f MB", fusMb);
                    std::printf("%-36s | %-13s | %-10s | %10s | %10.3f | %8s | %13s\n",
                                fc.name, bLabel, backendName(netFus.activeInferBackend()),
                                "OOM", msFused, "N/A", vramStr);
                }
            }
        }
        std::printf("-------------------------------------+---------------+------------+------------+------------+----------+--------------\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    const BenchOptions opt = parseBenchOptions(argc, argv);
    if (!opt.error.empty()) {
        std::cerr << "cynnl-bench: " << opt.error << "\n"
                  << "usage: cynnl-bench [--fused-only] [--backends=fp16,dp4a,coopmat,coopvec]\n"
                  << "                   [--sections=infer,encoding,training,fused]\n";
        return 2;
    }

    auto& h = VkTestHarness::shared();
    if (!h.ok()) {
        std::cerr << "Failed to initialize Vulkan harness: " << h.initError() << "\n";
        return 1;
    }

    auto profRes = VkTimestampProfiler::create(h.ctx(), 16);
    if (!profRes.ok()) {
        std::cerr << "Failed to create VkTimestampProfiler: " << profRes.status().message << "\n";
        return 1;
    }
    const auto& prof = profRes.value();

    if (opt.infer) runPureInferenceBench(h, prof, opt);
    if (opt.encoding) runEncodingBench(h, prof);
    if (opt.training) runNrcOnlineTrainingBench(h, prof);
    if (opt.fused) runFusedVsUnfusedBench(h, prof, opt);
    return 0;
}
