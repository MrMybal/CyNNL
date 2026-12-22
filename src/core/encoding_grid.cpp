// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/encoding.hpp"

#include "portable_math.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace cynnl {

std::unique_ptr<IEncoding> createAnalyticEncoding(const EncodingConfig& cfg);

namespace {

// Per-worker gradient buffers used by the multithreaded grid backward passes.
constexpr uint64_t kGridGradBufferBudgetBytes = 32ull << 20;
constexpr uint64_t kNoGradBuffer = ~0ull;
// Contribution lists of the levels without such buffers (addLargeLevels). Allocated by every call:
// larger lists cost more in page faults than they save in dispatches.
constexpr uint64_t kGridContributionBudgetBytes = 4ull << 20;

// How the parameter gradients of a grid backward pass are accumulated. Every path adds in a fixed
// order: a given worker count gives the same bits in every run.
//  * 1 worker: directly into dParams, in sample order.
//  * several workers: levels are taken in order (coarse first) while
//    sum(levelParams) * workers * 4 bytes <= 32 MiB; those levels accumulate into private
//    per-worker buffers, then dParams[i] += buf[0][i] + buf[1][i] + ... in worker order.
//  * several workers, remaining (large) levels: addLargeLevels() adds straight into dParams in
//    sample order, each parameter range by one worker (the bits of the 1 worker path).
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
            } else {
                largeLevels_.push_back(static_cast<uint32_t>(l));
            }
        }
        perWorker_ = total;
        if (perWorker_ > 0u) {
            buffers_.reset(new float[static_cast<size_t>(perWorker_ * workers_)]);
        }
    }

    // Called by each chunk before it adds anything: clears its private buffer.
    void beginWorker(uint32_t worker) noexcept {
        std::fill_n(buffers_.get() + static_cast<size_t>(worker * perWorker_), static_cast<size_t>(perWorker_), 0.0f);
    }

    // Destination of level l's gradients for a worker; nullptr: left to addLargeLevels().
    [[nodiscard]] float* levelTarget(size_t l, uint32_t worker) noexcept {
        if (dParams_.empty()) {
            return nullptr;
        }
        if (workers_ > 1u) {
            return bufOffset_[l] == kNoGradBuffer
                ? nullptr
                : buffers_.get() + static_cast<size_t>(worker * perWorker_ + bufOffset_[l]);
        }
        return dParams_.data() + levels_[l].paramOffset;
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
            const float* src = buffers_.get() + bufOffset_[l];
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

    // Gradients of the levels levelTarget() refuses. corners(sample, level, entries, weights) gives
    // the kCorners grid entries around a sample and their weights, in the order the 1 worker path
    // adds them. The workers list the contributions of their samples sorted by parameter range
    // (bin); each bin is then added by one worker, in sample order. The result depends neither on
    // the worker count nor on the block and bin sizes.
    template <uint32_t kCorners, typename CornersFn>
    void addLargeLevels(std::span<const float> dOutputs, uint32_t outDim, uint32_t sampleCount,
                        const CornersFn& corners) {
        if (largeLevels_.empty()) {
            return;
        }
        struct Contribution {
            uint32_t entry;
            uint32_t sample;
            float weight;
        };
        const uint32_t levelCount = static_cast<uint32_t>(largeLevels_.size());
        const uint32_t binBits = static_cast<uint32_t>(std::bit_width(4u * workers_ / levelCount));
        const uint32_t binCount = levelCount << binBits;
        std::vector<uint32_t> binShift(levelCount);
        for (uint32_t k = 0; k < levelCount; ++k) {
            const uint32_t entryBits =
                static_cast<uint32_t>(std::bit_width(levels_[largeLevels_[k]].entryCount - 1u));
            binShift[k] = entryBits > binBits ? entryBits - binBits : 0u;
        }

        // The batch is taken in blocks of samples: the lists stay within their budget.
        const size_t perSample = static_cast<size_t>(levelCount) * kCorners;
        const uint32_t block = static_cast<uint32_t>(std::clamp<uint64_t>(
            kGridContributionBudgetBytes / (2u * sizeof(Contribution) * perSample), 1u, sampleCount));
        const std::unique_ptr<Contribution[]> listed(new Contribution[block * perSample]);
        const std::unique_ptr<Contribution[]> sorted(new Contribution[block * perSample]);
        const size_t binStride = static_cast<size_t>(binCount) + 1u;
        std::vector<uint32_t> binEnds(binStride * workers_); // per chunk: [0, end of bin 0, end of bin 1, ...]
        std::vector<size_t> chunkStart(workers_);            // per chunk: its first contribution

        for (uint32_t first = 0; first < sampleCount;) {
            const uint32_t n = std::min(block, sampleCount - first);

            const uint32_t chunks = parallelForWorkers(n, workers_, [&](uint32_t begin, uint32_t end, uint32_t w) {
                const size_t start = begin * perSample;
                chunkStart[w] = start;
                uint32_t* next = binEnds.data() + w * binStride + 1u;
                std::fill_n(next - 1, binStride, 0u);

                Contribution* out = listed.get() + start;
                uint32_t entries[kCorners];
                float weights[kCorners];
                for (uint32_t s = first + begin; s < first + end; ++s) {
                    for (uint32_t k = 0; k < levelCount; ++k) {
                        corners(s, levels_[largeLevels_[k]], entries, weights);
                        for (uint32_t c = 0; c < kCorners; ++c) {
                            *out++ = Contribution{entries[c], s, weights[c]};
                            ++next[(k << binBits) + (entries[c] >> binShift[k])];
                        }
                    }
                }

                // Stable sort by bin: next[b] goes from the start of bin b to its end.
                uint32_t offset = 0;
                for (uint32_t b = 0; b < binCount; ++b) {
                    const uint32_t count = next[b];
                    next[b] = offset;
                    offset += count;
                }
                const Contribution* in = listed.get() + start;
                Contribution* dst = sorted.get() + start;
                for (uint32_t s = begin; s < end; ++s) {
                    for (uint32_t k = 0; k < levelCount; ++k) {
                        for (uint32_t c = 0; c < kCorners; ++c, ++in) {
                            dst[next[(k << binBits) + (in->entry >> binShift[k])]++] = *in;
                        }
                    }
                }
            });

            // One task per bin: the pool deals them out in turn, which evens out crowded ranges.
            parallelForWorkers(binCount, binCount, [&](uint32_t binBegin, uint32_t binEnd, uint32_t) {
                for (uint32_t b = binBegin; b < binEnd; ++b) {
                    const uint32_t l = largeLevels_[b >> binBits];
                    float* dst = dParams_.data() + levels_[l].paramOffset;
                    const float* dOut = dOutputs.data() + static_cast<size_t>(l) * F_;
                    for (uint32_t w = 0; w < chunks; ++w) {
                        const Contribution* list = sorted.get() + chunkStart[w];
                        const uint32_t* ends = binEnds.data() + w * binStride;
                        for (uint32_t i = ends[b]; i < ends[b + 1u]; ++i) {
                            const Contribution& c = list[i];
                            const float* g = dOut + static_cast<size_t>(c.sample) * outDim;
                            float* p = dst + static_cast<size_t>(c.entry) * F_;
                            for (uint32_t f = 0; f < F_; ++f) {
                                p[f] += c.weight * g[f];
                            }
                        }
                    }
                }
            });
            first += n;
        }
    }

private:
    std::span<const GridLevelInfo> levels_;
    uint32_t F_ = 0;
    uint32_t workers_ = 1;
    std::span<float> dParams_;
    std::vector<uint64_t> bufOffset_;
    std::vector<uint32_t> largeLevels_;
    uint64_t perWorker_ = 0;
    std::unique_ptr<float[]> buffers_; // perWorker_ floats per worker, cleared by beginWorker()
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
                                detail::portablePow(static_cast<double>(cfg_.perLevelScale), l);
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
        if (cfg_.periodic) {
            forwardAs<true>(inputs, params, outputs, sampleCount);
        } else {
            forwardAs<false>(inputs, params, outputs, sampleCount);
        }
    }

    void backward(std::span<const float> inputs, std::span<const float> params,
                  std::span<const float> dOutputs, std::span<float> dParams,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        if (cfg_.periodic) {
            backwardAs<true>(inputs, params, dOutputs, dParams, dInputs, sampleCount);
        } else {
            backwardAs<false>(inputs, params, dOutputs, dParams, dInputs, sampleCount);
        }
    }

private:
    // Compiled once per case: a plain grid does not pay for the wrap (10 % of the encoding).
    template <bool periodic>
    void forwardAs(std::span<const float> inputs, std::span<const float> params,
                   std::span<float> outputs, uint32_t sampleCount) const {
        const uint32_t L = cfg_.numLevels;
        const uint32_t F = cfg_.featuresPerLevel;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 2u;
                float* out = outputs.data() + static_cast<size_t>(s) * outDim_;

                const float u = gridCoordinate(in[0], periodic);
                const float v = gridCoordinate(in[1], periodic);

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
                    const uint32_t ix1 = gridNextVertex(ix, N, periodic);
                    const uint32_t iy1 = gridNextVertex(iy, N, periodic);

                    const float w00 = (1.0f - fx) * (1.0f - fy);
                    const float w10 = fx * (1.0f - fy);
                    const float w01 = (1.0f - fx) * fy;
                    const float w11 = fx * fy;

                    const float* base = params.data() + lvl.paramOffset;
                    const float* p00 = base + (iy * stride + ix) * F;
                    const float* p10 = base + (iy * stride + ix1) * F;
                    const float* p01 = base + (iy1 * stride + ix) * F;
                    const float* p11 = base + (iy1 * stride + ix1) * F;

                    float* dst = out + l * F;
                    for (uint32_t f = 0; f < F; ++f) {
                        dst[f] = w00 * p00[f] + w10 * p10[f] + w01 * p01[f] + w11 * p11[f];
                    }
                }
            }
        });
    }

    template <bool periodic>
    void backwardAs(std::span<const float> inputs, std::span<const float> params,
                    std::span<const float> dOutputs, std::span<float> dParams,
                    std::span<float> dInputs, uint32_t sampleCount) const {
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
            acc.beginWorker(worker);
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 2u;
                const float* dOut = dOutputs.data() + static_cast<size_t>(s) * outDim_;

                const bool uInBounds = periodic ? std::isfinite(in[0]) : (in[0] >= 0.0f && in[0] <= 1.0f);
                const bool vInBounds = periodic ? std::isfinite(in[1]) : (in[1] >= 0.0f && in[1] <= 1.0f);
                const float u = gridCoordinate(in[0], periodic);
                const float v = gridCoordinate(in[1], periodic);

                float du = 0.0f;
                float dv = 0.0f;

                for (uint32_t l = 0; l < L; ++l) {
                    float* dpBase = acc.levelTarget(l, worker);
                    if (dpBase == nullptr && !needInputs) {
                        continue; // large level: addLargeLevels() below
                    }
                    const auto& lvl = levels_[l];
                    const uint32_t N = lvl.resolution;
                    const uint32_t stride = N + 1u;

                    const float px = u * static_cast<float>(N);
                    const float py = v * static_cast<float>(N);
                    const uint32_t ix = std::min(static_cast<uint32_t>(std::floor(px)), N - 1u);
                    const uint32_t iy = std::min(static_cast<uint32_t>(std::floor(py)), N - 1u);
                    const float fx = px - static_cast<float>(ix);
                    const float fy = py - static_cast<float>(iy);
                    const uint32_t ix1 = gridNextVertex(ix, N, periodic);
                    const uint32_t iy1 = gridNextVertex(iy, N, periodic);

                    const float w00 = (1.0f - fx) * (1.0f - fy);
                    const float w10 = fx * (1.0f - fy);
                    const float w01 = (1.0f - fx) * fy;
                    const float w11 = fx * fy;

                    const uint32_t i00 = (iy * stride + ix) * F;
                    const uint32_t i10 = (iy * stride + ix1) * F;
                    const uint32_t i01 = (iy1 * stride + ix) * F;
                    const uint32_t i11 = (iy1 * stride + ix1) * F;

                    const float* g = dOut + l * F;

                    if (dpBase != nullptr) {
                        for (uint32_t f = 0; f < F; ++f) {
                            const float gf = g[f];
                            dpBase[i00 + f] += w00 * gf;
                            dpBase[i10 + f] += w10 * gf;
                            dpBase[i01 + f] += w01 * gf;
                            dpBase[i11 + f] += w11 * gf;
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
        acc.addLargeLevels<4>(dOutputs, outDim_, sampleCount, [&](uint32_t s, const GridLevelInfo& lvl,
                                                                  uint32_t* entries, float* weights) {
            const float* in = inputs.data() + static_cast<size_t>(s) * 2u;
            const uint32_t N = lvl.resolution;
            const float px = gridCoordinate(in[0], periodic) * static_cast<float>(N);
            const float py = gridCoordinate(in[1], periodic) * static_cast<float>(N);
            const uint32_t ix = std::min(static_cast<uint32_t>(std::floor(px)), N - 1u);
            const uint32_t iy = std::min(static_cast<uint32_t>(std::floor(py)), N - 1u);
            const float fx = px - static_cast<float>(ix);
            const float fy = py - static_cast<float>(iy);
            const uint32_t row0 = iy * (N + 1u);
            const uint32_t row1 = gridNextVertex(iy, N, periodic) * (N + 1u);
            const uint32_t ix1 = gridNextVertex(ix, N, periodic);
            entries[0] = row0 + ix;
            entries[1] = row0 + ix1;
            entries[2] = row1 + ix;
            entries[3] = row1 + ix1;
            weights[0] = (1.0f - fx) * (1.0f - fy);
            weights[1] = fx * (1.0f - fy);
            weights[2] = (1.0f - fx) * fy;
            weights[3] = fx * fy;
        });
    }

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
                                detail::portablePow(static_cast<double>(cfg_.perLevelScale), l);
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
            acc.beginWorker(worker);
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
                    float* dpBase = acc.levelTarget(l, worker);
                    if (dpBase == nullptr && !needInputs) {
                        continue; // large level: addLargeLevels() below
                    }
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

                    const float* pBase = needInputs ? (params.data() + lvl.paramOffset) : nullptr;

                    for (uint32_t dz = 0; dz < 2u; ++dz) {
                        for (uint32_t dy = 0; dy < 2u; ++dy) {
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                const uint32_t idx = gridIndex3D(lvl, ix + dx, iy + dy, iz + dz) * F;

                                if (dpBase != nullptr) {
                                    const float w = wx[dx] * wy[dy] * wz[dz];
                                    for (uint32_t f = 0; f < F; ++f) {
                                        dpBase[idx + f] += w * g[f];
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
        acc.addLargeLevels<8>(dOutputs, outDim_, sampleCount, [&](uint32_t s, const GridLevelInfo& lvl,
                                                                  uint32_t* entries, float* weights) {
            const float* in = inputs.data() + static_cast<size_t>(s) * 3u;
            const uint32_t N = lvl.resolution;
            uint32_t cell[3];
            float w[3][2];
            for (uint32_t a = 0; a < 3u; ++a) {
                const float p = std::clamp(sanitizeInput(in[a]), 0.0f, 1.0f) * static_cast<float>(N);
                cell[a] = std::min(static_cast<uint32_t>(std::floor(p)), N - 1u);
                w[a][1] = p - static_cast<float>(cell[a]);
                w[a][0] = 1.0f - w[a][1];
            }
            for (uint32_t c = 0; c < 8u; ++c) {
                const uint32_t dx = c & 1u, dy = (c >> 1u) & 1u, dz = c >> 2u;
                entries[c] = gridIndex3D(lvl, cell[0] + dx, cell[1] + dy, cell[2] + dz);
                weights[c] = w[0][dx] * w[1][dy] * w[2][dz];
            }
        });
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
