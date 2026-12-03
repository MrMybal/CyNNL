// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/encoding.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace cynnl {

std::unique_ptr<IEncoding> createAnalyticEncoding(const EncodingConfig& cfg);

namespace {

inline void atomicAddFloat(float& target, float delta) noexcept {
    if (delta != 0.0f) {
        std::atomic_ref<float>(target).fetch_add(delta, std::memory_order_relaxed);
    }
}

// Per-worker gradient buffers used by the multithreaded grid backward passes.
constexpr uint64_t kGridGradBufferBudgetBytes = 32ull << 20;
constexpr uint64_t kNoGradBuffer = ~0ull;

// How the parameter gradients of a grid backward pass are accumulated:
//  * 1 worker: directly into dParams (deterministic).
//  * several workers: levels are taken in order (coarse first) while
//    sum(levelParams) * workers * 4 bytes <= 32 MiB; those levels accumulate into private
//    per-worker buffers, then dParams[i] += buf[0][i] + buf[1][i] + ... in worker order
//    (deterministic). The remaining (large) levels use atomic float adds, whose summation
//    order is not deterministic.
class GridGradAccumulator {
public:
    GridGradAccumulator(std::span<const GridLevelInfo> levels, uint32_t F, uint32_t workers,
                        std::span<float> dParams)
        : levels_(levels), F_(F), workers_(workers), dParams_(dParams) {
        if (workers_ <= 1u || dParams_.empty()) {
            return;
        }
        bufOffset_.assign(levels_.size(), kNoGradBuffer);
        uint64_t total = 0;
        for (size_t l = 0; l < levels_.size(); ++l) {
            const uint64_t count = static_cast<uint64_t>(levels_[l].entryCount) * F_;
            if ((total + count) * workers_ * sizeof(float) <= kGridGradBufferBudgetBytes) {
                bufOffset_[l] = total;
                total += count;
            }
        }
        perWorker_ = total;
        if (perWorker_ > 0u) {
            buffers_.assign(static_cast<size_t>(perWorker_ * workers_), 0.0f);
        }
    }

    // Destination of level l's gradients for a worker; atomic(l) tells how to add into it.
    [[nodiscard]] float* levelTarget(size_t l, uint32_t worker) noexcept {
        if (workers_ > 1u && bufOffset_[l] != kNoGradBuffer) {
            return buffers_.data() + static_cast<size_t>(worker * perWorker_ + bufOffset_[l]);
        }
        return dParams_.data() + levels_[l].paramOffset;
    }
    [[nodiscard]] bool atomic(size_t l) const noexcept {
        return workers_ > 1u && bufOffset_[l] == kNoGradBuffer;
    }

    // Ordered reduction of the buffers of the chunks that ran (parallel over parameters).
    void reduce(uint32_t usedWorkers) {
        if (perWorker_ == 0u) {
            return;
        }
        for (size_t l = 0; l < levels_.size(); ++l) {
            if (bufOffset_[l] == kNoGradBuffer) {
                continue;
            }
            const uint32_t count = levels_[l].entryCount * F_;
            float* dst = dParams_.data() + levels_[l].paramOffset;
            const float* src = buffers_.data() + bufOffset_[l];
            parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t i = begin; i < end; ++i) {
                    float acc = dst[i];
                    for (uint32_t w = 0; w < usedWorkers; ++w) {
                        acc += src[static_cast<size_t>(w) * perWorker_ + i];
                    }
                    dst[i] = acc;
                }
            }, 4096u);
        }
    }

private:
    std::span<const GridLevelInfo> levels_;
    uint32_t F_ = 0;
    uint32_t workers_ = 1;
    std::span<float> dParams_;
    std::vector<uint64_t> bufOffset_;
    uint64_t perWorker_ = 0;
    std::vector<float> buffers_;
};

// ===========================================================================
// 6. MultiResGrid2DEncoding (trainable 2D multi-res bilinear grids)
// ===========================================================================
class MultiResGrid2DEncoding final : public IEncoding {
public:
    explicit MultiResGrid2DEncoding(EncodingConfig cfg)
        : cfg_(std::move(cfg)), outDim_(cfg_.numLevels * cfg_.featuresPerLevel) {
        levels_.resize(cfg_.numLevels);
        uint64_t offset = 0;
        for (uint32_t l = 0; l < cfg_.numLevels; ++l) {
            const double resD = static_cast<double>(cfg_.baseResolution) *
                                std::pow(static_cast<double>(cfg_.perLevelScale), static_cast<double>(l));
            const uint32_t res = std::max(2u, static_cast<uint32_t>(std::floor(resD)));
            const uint32_t verts = (res + 1u) * (res + 1u);
            levels_[l] = GridLevelInfo{
                .resolution = res,
                .entryCount = verts,
                .paramOffset = static_cast<uint32_t>(offset),
                .isDense = true
            };
            offset += static_cast<uint64_t>(verts) * cfg_.featuresPerLevel;
        }
        paramCount_ = offset;
    }

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return 2; }
    uint32_t rawOutputDim() const noexcept override { return outDim_; }
    uint32_t outputDim() const noexcept override { return outDim_; }
    uint64_t paramCount() const noexcept override { return paramCount_; }
    std::span<const GridLevelInfo> gridLevels() const noexcept override { return levels_; }

    void initParams(std::span<float> params, uint64_t seed) const override {
        Rng rng(seed);
        const size_t n = std::min<size_t>(params.size(), static_cast<size_t>(paramCount_));
        for (size_t i = 0; i < n; ++i) {
            params[i] = rng.nextUniform(-1e-4f, 1e-4f);
        }
    }

    void forward(std::span<const float> inputs, std::span<const float> params,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        const uint32_t L = cfg_.numLevels;
        const uint32_t F = cfg_.featuresPerLevel;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 2u;
                float* out = outputs.data() + static_cast<size_t>(s) * outDim_;

                const float u = std::clamp(sanitizeInput(in[0]), 0.0f, 1.0f);
                const float v = std::clamp(sanitizeInput(in[1]), 0.0f, 1.0f);

                for (uint32_t l = 0; l < L; ++l) {
                    const auto& lvl = levels_[l];
                    const uint32_t N = lvl.resolution;
                    const uint32_t stride = N + 1u;

                    const float px = u * static_cast<float>(N);
                    const float py = v * static_cast<float>(N);
                    const uint32_t ix = std::min(static_cast<uint32_t>(std::floor(px)), N - 1u);
                    const uint32_t iy = std::min(static_cast<uint32_t>(std::floor(py)), N - 1u);
                    const float fx = px - static_cast<float>(ix);
                    const float fy = py - static_cast<float>(iy);

                    const float w00 = (1.0f - fx) * (1.0f - fy);
                    const float w10 = fx * (1.0f - fy);
                    const float w01 = (1.0f - fx) * fy;
                    const float w11 = fx * fy;

                    const float* base = params.data() + lvl.paramOffset;
                    const float* p00 = base + (iy * stride + ix) * F;
                    const float* p10 = base + (iy * stride + (ix + 1u)) * F;
                    const float* p01 = base + ((iy + 1u) * stride + ix) * F;
                    const float* p11 = base + ((iy + 1u) * stride + (ix + 1u)) * F;

                    float* dst = out + l * F;
                    for (uint32_t f = 0; f < F; ++f) {
                        dst[f] = w00 * p00[f] + w10 * p10[f] + w01 * p01[f] + w11 * p11[f];
                    }
                }
            }
        });
    }

    void backward(std::span<const float> inputs, std::span<const float> params,
                  std::span<const float> dOutputs, std::span<float> dParams,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        const uint32_t L = cfg_.numLevels;
        const uint32_t F = cfg_.featuresPerLevel;
        const bool needParams = !dParams.empty();
        const bool needInputs = !dInputs.empty();
        if (!needParams && !needInputs) {
            return;
        }

        const uint32_t workers = parallelWorkerCount(sampleCount);
        GridGradAccumulator acc(levels_, F, workers, dParams);

        const uint32_t used = parallelForWorkers(sampleCount, workers, [&](uint32_t begin, uint32_t end, uint32_t worker) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 2u;
                const float* dOut = dOutputs.data() + static_cast<size_t>(s) * outDim_;

                const bool uInBounds = (in[0] >= 0.0f && in[0] <= 1.0f);
                const bool vInBounds = (in[1] >= 0.0f && in[1] <= 1.0f);
                const float u = std::clamp(sanitizeInput(in[0]), 0.0f, 1.0f);
                const float v = std::clamp(sanitizeInput(in[1]), 0.0f, 1.0f);

                float du = 0.0f;
                float dv = 0.0f;

                for (uint32_t l = 0; l < L; ++l) {
                    const auto& lvl = levels_[l];
                    const uint32_t N = lvl.resolution;
                    const uint32_t stride = N + 1u;

                    const float px = u * static_cast<float>(N);
                    const float py = v * static_cast<float>(N);
                    const uint32_t ix = std::min(static_cast<uint32_t>(std::floor(px)), N - 1u);
                    const uint32_t iy = std::min(static_cast<uint32_t>(std::floor(py)), N - 1u);
                    const float fx = px - static_cast<float>(ix);
                    const float fy = py - static_cast<float>(iy);

                    const float w00 = (1.0f - fx) * (1.0f - fy);
                    const float w10 = fx * (1.0f - fy);
                    const float w01 = (1.0f - fx) * fy;
                    const float w11 = fx * fy;

                    const uint32_t i00 = (iy * stride + ix) * F;
                    const uint32_t i10 = (iy * stride + (ix + 1u)) * F;
                    const uint32_t i01 = ((iy + 1u) * stride + ix) * F;
                    const uint32_t i11 = ((iy + 1u) * stride + (ix + 1u)) * F;

                    const float* g = dOut + l * F;

                    if (needParams) {
                        float* dpBase = acc.levelTarget(l, worker);
                        if (acc.atomic(l)) {
                            for (uint32_t f = 0; f < F; ++f) {
                                const float gf = g[f];
                                atomicAddFloat(dpBase[i00 + f], w00 * gf);
                                atomicAddFloat(dpBase[i10 + f], w10 * gf);
                                atomicAddFloat(dpBase[i01 + f], w01 * gf);
                                atomicAddFloat(dpBase[i11 + f], w11 * gf);
                            }
                        } else {
                            for (uint32_t f = 0; f < F; ++f) {
                                const float gf = g[f];
                                dpBase[i00 + f] += w00 * gf;
                                dpBase[i10 + f] += w10 * gf;
                                dpBase[i01 + f] += w01 * gf;
                                dpBase[i11 + f] += w11 * gf;
                            }
                        }
                    }

                    if (needInputs) {
                        const float* pBase = params.data() + lvl.paramOffset;
                        const float scaleN = static_cast<float>(N);
                        for (uint32_t f = 0; f < F; ++f) {
                            const float gf = g[f];
                            const float v00 = pBase[i00 + f];
                            const float v10 = pBase[i10 + f];
                            const float v01 = pBase[i01 + f];
                            const float v11 = pBase[i11 + f];

                            if (uInBounds) {
                                const float df_du = (1.0f - fy) * (v10 - v00) + fy * (v11 - v01);
                                du += gf * df_du * scaleN;
                            }
                            if (vInBounds) {
                                const float df_dv = (1.0f - fx) * (v01 - v00) + fx * (v11 - v10);
                                dv += gf * df_dv * scaleN;
                            }
                        }
                    }
                }

                if (needInputs) {
                    float* dIn = dInputs.data() + static_cast<size_t>(s) * 2u;
                    dIn[0] = du;
                    dIn[1] = dv;
                }
            }
        });
        acc.reduce(used);
    }

private:
    EncodingConfig cfg_;
    uint32_t outDim_ = 0;
    uint64_t paramCount_ = 0;
    std::vector<GridLevelInfo> levels_;
};

// ===========================================================================
// 7. MultiResHashGrid3DEncoding (Instant-NGP style 3D spatial hash table)
// ===========================================================================
class MultiResHashGrid3DEncoding final : public IEncoding {
public:
    explicit MultiResHashGrid3DEncoding(EncodingConfig cfg)
        : cfg_(std::move(cfg)), outDim_(cfg_.numLevels * cfg_.featuresPerLevel) {
        levels_.resize(cfg_.numLevels);
        const uint64_t maxEntries = 1ull << cfg_.log2HashmapSize;
        uint64_t offset = 0;

        for (uint32_t l = 0; l < cfg_.numLevels; ++l) {
            const double resD = static_cast<double>(cfg_.baseResolution) *
                                std::pow(static_cast<double>(cfg_.perLevelScale), static_cast<double>(l));
            const uint32_t res = std::max(2u, static_cast<uint32_t>(std::floor(resD)));
            const uint64_t gridSide = static_cast<uint64_t>(res) + 1ull;
            const uint64_t denseVerts = gridSide * gridSide * gridSide;
            const bool isDense = (denseVerts <= maxEntries);
            const uint32_t entries = static_cast<uint32_t>(isDense ? denseVerts : maxEntries);

            levels_[l] = GridLevelInfo{
                .resolution = res,
                .entryCount = entries,
                .paramOffset = static_cast<uint32_t>(offset),
                .isDense = isDense
            };
            offset += static_cast<uint64_t>(entries) * cfg_.featuresPerLevel;
        }
        paramCount_ = offset;
    }

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return 3; }
    uint32_t rawOutputDim() const noexcept override { return outDim_; }
    uint32_t outputDim() const noexcept override { return outDim_; }
    uint64_t paramCount() const noexcept override { return paramCount_; }
    std::span<const GridLevelInfo> gridLevels() const noexcept override { return levels_; }

    void initParams(std::span<float> params, uint64_t seed) const override {
        Rng rng(seed);
        const size_t n = std::min<size_t>(params.size(), static_cast<size_t>(paramCount_));
        for (size_t i = 0; i < n; ++i) {
            params[i] = rng.nextUniform(-1e-4f, 1e-4f);
        }
    }

    static inline uint32_t gridIndex3D(const GridLevelInfo& lvl,
                                       uint32_t x, uint32_t y, uint32_t z) noexcept {
        if (lvl.isDense) {
            const uint32_t stride = lvl.resolution + 1u;
            return x + stride * (y + stride * z);
        }
        return hashGrid3DCoords(x, y, z, lvl.entryCount - 1u);
    }

    void forward(std::span<const float> inputs, std::span<const float> params,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        const uint32_t L = cfg_.numLevels;
        const uint32_t F = cfg_.featuresPerLevel;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 3u;
                float* out = outputs.data() + static_cast<size_t>(s) * outDim_;

                const float x = std::clamp(sanitizeInput(in[0]), 0.0f, 1.0f);
                const float y = std::clamp(sanitizeInput(in[1]), 0.0f, 1.0f);
                const float z = std::clamp(sanitizeInput(in[2]), 0.0f, 1.0f);

                for (uint32_t l = 0; l < L; ++l) {
                    const auto& lvl = levels_[l];
                    const uint32_t N = lvl.resolution;

                    const float px = x * static_cast<float>(N);
                    const float py = y * static_cast<float>(N);
                    const float pz = z * static_cast<float>(N);
                    const uint32_t ix = std::min(static_cast<uint32_t>(std::floor(px)), N - 1u);
                    const uint32_t iy = std::min(static_cast<uint32_t>(std::floor(py)), N - 1u);
                    const uint32_t iz = std::min(static_cast<uint32_t>(std::floor(pz)), N - 1u);
                    const float fx = px - static_cast<float>(ix);
                    const float fy = py - static_cast<float>(iy);
                    const float fz = pz - static_cast<float>(iz);

                    const float wx[2] = {1.0f - fx, fx};
                    const float wy[2] = {1.0f - fy, fy};
                    const float wz[2] = {1.0f - fz, fz};

                    const float* base = params.data() + lvl.paramOffset;
                    float* dst = out + l * F;
                    for (uint32_t f = 0; f < F; ++f) {
                        dst[f] = 0.0f;
                    }

                    for (uint32_t dz = 0; dz < 2u; ++dz) {
                        for (uint32_t dy = 0; dy < 2u; ++dy) {
                            const float wyz = wy[dy] * wz[dz];
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                const float w = wx[dx] * wyz;
                                const uint32_t idx = gridIndex3D(lvl, ix + dx, iy + dy, iz + dz) * F;
                                const float* p = base + idx;
                                for (uint32_t f = 0; f < F; ++f) {
                                    dst[f] += w * p[f];
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    void backward(std::span<const float> inputs, std::span<const float> params,
                  std::span<const float> dOutputs, std::span<float> dParams,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        const uint32_t L = cfg_.numLevels;
        const uint32_t F = cfg_.featuresPerLevel;
        const bool needParams = !dParams.empty();
        const bool needInputs = !dInputs.empty();
        if (!needParams && !needInputs) {
            return;
        }

        const uint32_t workers = parallelWorkerCount(sampleCount);
        GridGradAccumulator acc(levels_, F, workers, dParams);

        const uint32_t used = parallelForWorkers(sampleCount, workers, [&](uint32_t begin, uint32_t end, uint32_t worker) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 3u;
                const float* dOut = dOutputs.data() + static_cast<size_t>(s) * outDim_;

                const bool xIn = (in[0] >= 0.0f && in[0] <= 1.0f);
                const bool yIn = (in[1] >= 0.0f && in[1] <= 1.0f);
                const bool zIn = (in[2] >= 0.0f && in[2] <= 1.0f);

                const float x = std::clamp(sanitizeInput(in[0]), 0.0f, 1.0f);
                const float y = std::clamp(sanitizeInput(in[1]), 0.0f, 1.0f);
                const float z = std::clamp(sanitizeInput(in[2]), 0.0f, 1.0f);

                float gradX = 0.0f;
                float gradY = 0.0f;
                float gradZ = 0.0f;

                for (uint32_t l = 0; l < L; ++l) {
                    const auto& lvl = levels_[l];
                    const uint32_t N = lvl.resolution;

                    const float px = x * static_cast<float>(N);
                    const float py = y * static_cast<float>(N);
                    const float pz = z * static_cast<float>(N);
                    const uint32_t ix = std::min(static_cast<uint32_t>(std::floor(px)), N - 1u);
                    const uint32_t iy = std::min(static_cast<uint32_t>(std::floor(py)), N - 1u);
                    const uint32_t iz = std::min(static_cast<uint32_t>(std::floor(pz)), N - 1u);
                    const float fx = px - static_cast<float>(ix);
                    const float fy = py - static_cast<float>(iy);
                    const float fz = pz - static_cast<float>(iz);

                    const float wx[2] = {1.0f - fx, fx};
                    const float wy[2] = {1.0f - fy, fy};
                    const float wz[2] = {1.0f - fz, fz};
                    const float dwx[2] = {-1.0f, 1.0f};
                    const float dwy[2] = {-1.0f, 1.0f};
                    const float dwz[2] = {-1.0f, 1.0f};

                    const float* g = dOut + l * F;
                    const float scaleN = static_cast<float>(N);

                    float* dpBase = needParams ? acc.levelTarget(l, worker) : nullptr;
                    const bool useAtomics = needParams && acc.atomic(l);
                    const float* pBase = needInputs ? (params.data() + lvl.paramOffset) : nullptr;

                    for (uint32_t dz = 0; dz < 2u; ++dz) {
                        for (uint32_t dy = 0; dy < 2u; ++dy) {
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                const uint32_t idx = gridIndex3D(lvl, ix + dx, iy + dy, iz + dz) * F;

                                if (needParams) {
                                    const float w = wx[dx] * wy[dy] * wz[dz];
                                    if (useAtomics) {
                                        for (uint32_t f = 0; f < F; ++f) {
                                            atomicAddFloat(dpBase[idx + f], w * g[f]);
                                        }
                                    } else {
                                        for (uint32_t f = 0; f < F; ++f) {
                                            dpBase[idx + f] += w * g[f];
                                        }
                                    }
                                }

                                if (needInputs) {
                                    const float cX = dwx[dx] * wy[dy] * wz[dz] * scaleN;
                                    const float cY = wx[dx] * dwy[dy] * wz[dz] * scaleN;
                                    const float cZ = wx[dx] * wy[dy] * dwz[dz] * scaleN;
                                    const float* p = pBase + idx;
                                    float dotGP = 0.0f;
                                    for (uint32_t f = 0; f < F; ++f) {
                                        dotGP += g[f] * p[f];
                                    }
                                    if (xIn) gradX += dotGP * cX;
                                    if (yIn) gradY += dotGP * cY;
                                    if (zIn) gradZ += dotGP * cZ;
                                }
                            }
                        }
                    }
                }

                if (needInputs) {
                    float* dIn = dInputs.data() + static_cast<size_t>(s) * 3u;
                    dIn[0] = gradX;
                    dIn[1] = gradY;
                    dIn[2] = gradZ;
                }
            }
        });
        acc.reduce(used);
    }

private:
    EncodingConfig cfg_;
    uint32_t outDim_ = 0;
    uint64_t paramCount_ = 0;
    std::vector<GridLevelInfo> levels_;
};

// ===========================================================================
// 8. CompositeEncoding (concatenates sub-encodings + optional 16-alignment)
// ===========================================================================
class CompositeEncoding final : public IEncoding {
public:
    struct Entry {
        uint32_t inputOffset = 0;
        uint32_t inputDim = 0;
        uint32_t outOffset = 0;
        uint32_t outDim = 0;
        uint64_t paramOffset = 0;
        uint64_t paramCount = 0;
        std::unique_ptr<IEncoding> encoding;
    };

    CompositeEncoding(EncodingConfig cfg, std::vector<Entry> entries,
                      uint32_t rawOut, uint32_t alignedOut, uint64_t totalParams)
        : cfg_(std::move(cfg)),
          entries_(std::move(entries)),
          rawOutDim_(rawOut),
          outDim_(alignedOut),
          paramCount_(totalParams) {
        for (const auto& e : entries_) {
            maxSliceIn_ = std::max<uint64_t>(maxSliceIn_, e.inputDim);
            maxSliceOut_ = std::max<uint64_t>(maxSliceOut_, e.outDim);
        }
    }

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return cfg_.inputDim; }
    uint32_t rawOutputDim() const noexcept override { return rawOutDim_; }
    uint32_t outputDim() const noexcept override { return outDim_; }
    uint64_t paramCount() const noexcept override { return paramCount_; }

    void initParams(std::span<float> params, uint64_t seed) const override {
        uint64_t subSeed = seed;
        for (const auto& e : entries_) {
            if (e.paramCount > 0) {
                e.encoding->initParams(params.subspan(e.paramOffset, e.paramCount), subSeed);
                subSeed = subSeed * 6364136223846793005ull + 1442695040888963407ull;
            }
        }
    }

    uint64_t scratchFloatCount(uint32_t sampleCount) const noexcept override {
        return static_cast<uint64_t>(sampleCount) * (2ull * maxSliceIn_ + maxSliceOut_) +
               maxSubScratch(sampleCount);
    }

    void forward(std::span<const float> inputs, std::span<const float> params,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        std::vector<float> scratch(static_cast<size_t>(scratchFloatCount(sampleCount)));
        forwardWithScratch(inputs, params, outputs, sampleCount, scratch);
    }

    void backward(std::span<const float> inputs, std::span<const float> params,
                  std::span<const float> dOutputs, std::span<float> dParams,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        std::vector<float> scratch(static_cast<size_t>(scratchFloatCount(sampleCount)));
        backwardWithScratch(inputs, params, dOutputs, dParams, dInputs, sampleCount, scratch);
    }

    void forwardWithScratch(std::span<const float> inputs, std::span<const float> params,
                            std::span<float> outputs, uint32_t sampleCount,
                            std::span<float> scratch) const override {
        const uint32_t totalInD = cfg_.inputDim;
        const uint32_t totalOutD = outDim_;
        const size_t n = sampleCount;

        // Zero padding tail if aligned output > raw output
        if (outDim_ > rawOutDim_) {
            for (uint32_t s = 0; s < sampleCount; ++s) {
                float* pad = outputs.data() + static_cast<size_t>(s) * totalOutD + rawOutDim_;
                std::memset(pad, 0, (outDim_ - rawOutDim_) * sizeof(float));
            }
        }

        // Scratch layout: [sliceIn n*maxIn][sliceOut n*maxOut][unused n*maxIn][sub-encoding scratch]
        auto sliceInAll = scratch.subspan(0, n * maxSliceIn_);
        auto sliceOutAll = scratch.subspan(n * maxSliceIn_, n * maxSliceOut_);
        auto subScratch = scratch.subspan(n * (2u * maxSliceIn_ + maxSliceOut_));

        // Pack each slice's inputs -> call sub-encoding -> scatter to composite output
        for (const auto& e : entries_) {
            auto sliceIn = sliceInAll.subspan(0, n * e.inputDim);
            auto sliceOut = sliceOutAll.subspan(0, n * e.outDim);

            for (uint32_t s = 0; s < sampleCount; ++s) {
                std::memcpy(sliceIn.data() + static_cast<size_t>(s) * e.inputDim,
                            inputs.data() + static_cast<size_t>(s) * totalInD + e.inputOffset,
                            e.inputDim * sizeof(float));
            }

            std::span<const float> subParams =
                (e.paramCount > 0) ? params.subspan(e.paramOffset, e.paramCount)
                                   : std::span<const float>{};

            e.encoding->forwardWithScratch(sliceIn, subParams, sliceOut, sampleCount, subScratch);

            for (uint32_t s = 0; s < sampleCount; ++s) {
                std::memcpy(outputs.data() + static_cast<size_t>(s) * totalOutD + e.outOffset,
                            sliceOut.data() + static_cast<size_t>(s) * e.outDim,
                            e.outDim * sizeof(float));
            }
        }
    }

    void backwardWithScratch(std::span<const float> inputs, std::span<const float> params,
                             std::span<const float> dOutputs, std::span<float> dParams,
                             std::span<float> dInputs, uint32_t sampleCount,
                             std::span<float> scratch) const override {
        const uint32_t totalInD = cfg_.inputDim;
        const uint32_t totalOutD = outDim_;
        const bool needInputs = !dInputs.empty();
        const bool needParams = !dParams.empty();
        const size_t n = sampleCount;

        if (needInputs) {
            std::memset(dInputs.data(), 0,
                        static_cast<size_t>(sampleCount) * totalInD * sizeof(float));
        }

        // Scratch layout: [sliceIn n*maxIn][sliceDOut n*maxOut][sliceDIn n*maxIn][sub-encoding scratch]
        auto sliceInAll = scratch.subspan(0, n * maxSliceIn_);
        auto sliceDOutAll = scratch.subspan(n * maxSliceIn_, n * maxSliceOut_);
        auto sliceDInAll = scratch.subspan(n * (maxSliceIn_ + maxSliceOut_), n * maxSliceIn_);
        auto subScratch = scratch.subspan(n * (2u * maxSliceIn_ + maxSliceOut_));

        for (const auto& e : entries_) {
            const bool subNeedParams = needParams && (e.paramCount > 0);
            if (!subNeedParams && !needInputs) {
                continue;
            }

            auto sliceIn = sliceInAll.subspan(0, n * e.inputDim);
            auto sliceDOut = sliceDOutAll.subspan(0, n * e.outDim);

            for (uint32_t s = 0; s < sampleCount; ++s) {
                std::memcpy(sliceIn.data() + static_cast<size_t>(s) * e.inputDim,
                            inputs.data() + static_cast<size_t>(s) * totalInD + e.inputOffset,
                            e.inputDim * sizeof(float));
                std::memcpy(sliceDOut.data() + static_cast<size_t>(s) * e.outDim,
                            dOutputs.data() + static_cast<size_t>(s) * totalOutD + e.outOffset,
                            e.outDim * sizeof(float));
            }

            std::span<const float> subParams =
                (e.paramCount > 0) ? params.subspan(e.paramOffset, e.paramCount)
                                   : std::span<const float>{};
            std::span<float> subDParams =
                subNeedParams ? dParams.subspan(e.paramOffset, e.paramCount)
                              : std::span<float>{};
            std::span<float> subDIn = needInputs ? sliceDInAll.subspan(0, n * e.inputDim) : std::span<float>{};

            e.encoding->backwardWithScratch(sliceIn, subParams, sliceDOut, subDParams, subDIn,
                                            sampleCount, subScratch);

            if (needInputs) {
                for (uint32_t s = 0; s < sampleCount; ++s) {
                    const float* src = subDIn.data() + static_cast<size_t>(s) * e.inputDim;
                    float* dst = dInputs.data() + static_cast<size_t>(s) * totalInD + e.inputOffset;
                    for (uint32_t d = 0; d < e.inputDim; ++d) {
                        dst[d] += src[d]; // Accumulate in case slices overlap
                    }
                }
            }
        }
    }

private:
    uint64_t maxSubScratch(uint32_t sampleCount) const noexcept {
        uint64_t m = 0;
        for (const auto& e : entries_) {
            m = std::max(m, e.encoding->scratchFloatCount(sampleCount));
        }
        return m;
    }

    EncodingConfig cfg_;
    std::vector<Entry> entries_;
    uint32_t rawOutDim_ = 0;
    uint32_t outDim_ = 0;
    uint64_t paramCount_ = 0;
    uint64_t maxSliceIn_ = 0;
    uint64_t maxSliceOut_ = 0;
};

} // namespace

Result<std::unique_ptr<IEncoding>> createEncoding(const EncodingConfig& cfg) {
    if (auto st = validateEncodingConfig(cfg); !st.ok()) {
        return st;
    }

    if (auto enc = createAnalyticEncoding(cfg)) {
        return enc;
    }

    switch (cfg.type) {
    case EncodingType::MultiResGrid2D:
        return std::unique_ptr<IEncoding>(std::make_unique<MultiResGrid2DEncoding>(cfg));

    case EncodingType::MultiResHashGrid3D:
        return std::unique_ptr<IEncoding>(std::make_unique<MultiResHashGrid3DEncoding>(cfg));

    case EncodingType::Composite: {
        std::vector<CompositeEncoding::Entry> entries;
        entries.reserve(cfg.slices.size());
        uint32_t outOffset = 0;
        uint64_t paramOffset = 0;
        for (const auto& s : cfg.slices) {
            auto subRes = createEncoding(s.config);
            if (!subRes.ok()) {
                return subRes.status();
            }
            auto sub = std::move(subRes.value());
            CompositeEncoding::Entry e;
            e.inputOffset = s.inputOffset;
            e.inputDim = sub->inputDim();
            e.outOffset = outOffset;
            e.outDim = sub->outputDim();
            e.paramOffset = paramOffset;
            e.paramCount = sub->paramCount();
            outOffset += e.outDim;
            paramOffset += e.paramCount;
            e.encoding = std::move(sub);
            entries.push_back(std::move(e));
        }
        const uint32_t alignedOut = cfg.alignOutputTo16 ? alignUp16(outOffset) : outOffset;
        return std::unique_ptr<IEncoding>(
            std::make_unique<CompositeEncoding>(cfg, std::move(entries), outOffset, alignedOut, paramOffset));
    }

    default:
        return Status::error(StatusCode::InvalidArgument, "Unsupported EncodingType");
    }
}

} // namespace cynnl
