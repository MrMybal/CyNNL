// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/encoding.hpp"

#include "portable_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cynnl {

namespace {

constexpr float kPi = kFrequencyPi;

// Quartic kernel PDF and exact CDF on [-1, 1] for C2-smooth OneBlob
inline float quarticPdf(float u) noexcept {
    if (u <= -1.0f || u >= 1.0f) {
        return 0.0f;
    }
    const float t = 1.0f - u * u;
    return 0.9375f * t * t; // 15/16 * (1 - u^2)^2
}

inline float quarticCdf(float u) noexcept {
    if (u <= -1.0f) {
        return 0.0f;
    }
    if (u >= 1.0f) {
        return 1.0f;
    }
    const float u2 = u * u;
    const float u3 = u2 * u;
    const float u5 = u3 * u2;
    return 0.5f + 0.9375f * (u - (2.0f / 3.0f) * u3 + 0.2f * u5);
}

// ===========================================================================
// 1. IdentityEncoding
// ===========================================================================
class IdentityEncoding final : public IEncoding {
public:
    explicit IdentityEncoding(EncodingConfig cfg) : cfg_(std::move(cfg)) {}

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return cfg_.inputDim; }
    uint32_t rawOutputDim() const noexcept override { return cfg_.inputDim; }
    uint32_t outputDim() const noexcept override { return cfg_.inputDim; }
    uint64_t paramCount() const noexcept override { return 0; }
    void initParams(std::span<float>, uint64_t) const override {}

    void forward(std::span<const float> inputs, std::span<const float>,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        const size_t total = static_cast<size_t>(sampleCount) * cfg_.inputDim;
        for (size_t i = 0; i < total; ++i) {
            outputs[i] = sanitizeInput(inputs[i]);
        }
    }

    void backward(std::span<const float> inputs, std::span<const float>,
                  std::span<const float> dOutputs, std::span<float>,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        if (!dInputs.empty()) {
            const size_t total = static_cast<size_t>(sampleCount) * cfg_.inputDim;
            for (size_t i = 0; i < total; ++i) {
                dInputs[i] = std::isfinite(inputs[i]) ? dOutputs[i] : 0.0f;
            }
        }
    }

private:
    EncodingConfig cfg_;
};

// ===========================================================================
// 2. FrequencyEncoding (sin/cos multi-frequencies)
// ===========================================================================
class FrequencyEncoding final : public IEncoding {
public:
    explicit FrequencyEncoding(EncodingConfig cfg)
        : cfg_(std::move(cfg)), outDim_(computeEncodingOutputDim(cfg_)) {}

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return cfg_.inputDim; }
    uint32_t rawOutputDim() const noexcept override { return outDim_; }
    uint32_t outputDim() const noexcept override { return outDim_; }
    uint64_t paramCount() const noexcept override { return 0; }
    void initParams(std::span<float>, uint64_t) const override {}

    void forward(std::span<const float> inputs, std::span<const float>,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        const uint32_t inD = cfg_.inputDim;
        const uint32_t L = cfg_.numFrequencies;
        const bool incId = cfg_.includeIdentity;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * inD;
                float* out = outputs.data() + static_cast<size_t>(s) * outDim_;
                uint32_t o = 0;
                if (incId) {
                    for (uint32_t d = 0; d < inD; ++d) {
                        out[o++] = sanitizeInput(in[d]);
                    }
                }
                for (uint32_t d = 0; d < inD; ++d) {
                    const float x = sanitizeInput(in[d]);
                    float halfScale = 0.5f; // 2^(k-1), exact
                    for (uint32_t k = 0; k < L; ++k) {
                        const float phase = kFrequencyTwoPi * frequencyReduceTurns(x * halfScale);
                        detail::portableSinCos(phase, out[o], out[o + 1u]);
                        o += 2u;
                        halfScale *= 2.0f;
                    }
                }
            }
        });
    }

    void backward(std::span<const float> inputs, std::span<const float>,
                  std::span<const float> dOutputs, std::span<float>,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        if (dInputs.empty()) {
            return;
        }
        const uint32_t inD = cfg_.inputDim;
        const uint32_t L = cfg_.numFrequencies;
        const bool incId = cfg_.includeIdentity;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * inD;
                const float* dOut = dOutputs.data() + static_cast<size_t>(s) * outDim_;
                float* dIn = dInputs.data() + static_cast<size_t>(s) * inD;
                uint32_t o = 0;
                if (incId) {
                    for (uint32_t d = 0; d < inD; ++d) {
                        dIn[d] = dOut[o++];
                    }
                } else {
                    for (uint32_t d = 0; d < inD; ++d) {
                        dIn[d] = 0.0f;
                    }
                }
                for (uint32_t d = 0; d < inD; ++d) {
                    const float x = sanitizeInput(in[d]);
                    float freq = kPi;       // pi * 2^k
                    float halfScale = 0.5f; // 2^(k-1)
                    float acc = dIn[d];
                    for (uint32_t k = 0; k < L; ++k) {
                        const float phase = kFrequencyTwoPi * frequencyReduceTurns(x * halfScale);
                        const float dSin = dOut[o++];
                        const float dCos = dOut[o++];
                        float sinP = 0.0f, cosP = 0.0f;
                        detail::portableSinCos(phase, sinP, cosP);
                        acc += freq * (dSin * cosP - dCos * sinP);
                        freq *= 2.0f;
                        halfScale *= 2.0f;
                    }
                    dIn[d] = std::isfinite(in[d]) ? acc : 0.0f;
                }
            }
        });
    }

private:
    EncodingConfig cfg_;
    uint32_t outDim_;
};

// ===========================================================================
// 3. TriangleWaveEncoding (lightweight, zero-memory NRC fallback)
// ===========================================================================
class TriangleWaveEncoding final : public IEncoding {
public:
    explicit TriangleWaveEncoding(EncodingConfig cfg)
        : cfg_(std::move(cfg)), outDim_(computeEncodingOutputDim(cfg_)) {}

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return cfg_.inputDim; }
    uint32_t rawOutputDim() const noexcept override { return outDim_; }
    uint32_t outputDim() const noexcept override { return outDim_; }
    uint64_t paramCount() const noexcept override { return 0; }
    void initParams(std::span<float>, uint64_t) const override {}

    void forward(std::span<const float> inputs, std::span<const float>,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        const uint32_t inD = cfg_.inputDim;
        const uint32_t L = cfg_.numFrequencies;
        const bool incId = cfg_.includeIdentity;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * inD;
                float* out = outputs.data() + static_cast<size_t>(s) * outDim_;
                uint32_t o = 0;
                if (incId) {
                    for (uint32_t d = 0; d < inD; ++d) {
                        out[o++] = sanitizeInput(in[d]);
                    }
                }
                for (uint32_t d = 0; d < inD; ++d) {
                    const float x = triangleWaveInput(in[d]);
                    float scale = 1.0f;
                    for (uint32_t k = 0; k < L; ++k) {
                        const float p = x * scale;
                        const float u = p - std::floor(p); // [0, 1)
                        out[o++] = (u < 0.5f) ? (4.0f * u - 1.0f) : (3.0f - 4.0f * u);
                        scale *= 2.0f;
                    }
                }
            }
        });
    }

    void backward(std::span<const float> inputs, std::span<const float>,
                  std::span<const float> dOutputs, std::span<float>,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        if (dInputs.empty()) {
            return;
        }
        const uint32_t inD = cfg_.inputDim;
        const uint32_t L = cfg_.numFrequencies;
        const bool incId = cfg_.includeIdentity;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * inD;
                const float* dOut = dOutputs.data() + static_cast<size_t>(s) * outDim_;
                float* dIn = dInputs.data() + static_cast<size_t>(s) * inD;
                uint32_t o = 0;
                if (incId) {
                    for (uint32_t d = 0; d < inD; ++d) {
                        dIn[d] = dOut[o++];
                    }
                } else {
                    for (uint32_t d = 0; d < inD; ++d) {
                        dIn[d] = 0.0f;
                    }
                }
                for (uint32_t d = 0; d < inD; ++d) {
                    const float x = triangleWaveInput(in[d]);
                    float scale = 1.0f;
                    float acc = dIn[d];
                    for (uint32_t k = 0; k < L; ++k) {
                        const float p = x * scale;
                        const float u = p - std::floor(p);
                        const float slope = (u < 0.5f) ? (4.0f * scale) : (-4.0f * scale);
                        acc += dOut[o++] * slope;
                        scale *= 2.0f;
                    }
                    dIn[d] = std::isfinite(in[d]) ? acc : 0.0f;
                }
            }
        });
    }

private:
    EncodingConfig cfg_;
    uint32_t outDim_;
};

// ===========================================================================
// 4. OneBlobEncoding (C2 quartic kernel integrated over [b/B, (b+1)/B])
// ===========================================================================
class OneBlobEncoding final : public IEncoding {
public:
    explicit OneBlobEncoding(EncodingConfig cfg)
        : cfg_(std::move(cfg)), outDim_(computeEncodingOutputDim(cfg_)) {}

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return cfg_.inputDim; }
    uint32_t rawOutputDim() const noexcept override { return outDim_; }
    uint32_t outputDim() const noexcept override { return outDim_; }
    uint64_t paramCount() const noexcept override { return 0; }
    void initParams(std::span<float>, uint64_t) const override {}

    void forward(std::span<const float> inputs, std::span<const float>,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        const uint32_t inD = cfg_.inputDim;
        const uint32_t B = cfg_.numBins;
        const float invB = 1.0f / static_cast<float>(B);
        const float radius = 2.0f * invB; // smooth overlap across ~4 bins (matches sigma ~= 1/B)
        const float invRadius = 1.0f / radius;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * inD;
                float* out = outputs.data() + static_cast<size_t>(s) * outDim_;
                for (uint32_t d = 0; d < inD; ++d) {
                    const float x = sanitizeInput(in[d]);
                    float prevCdf = quarticCdf((0.0f - x) * invRadius);
                    for (uint32_t b = 0; b < B; ++b) {
                        const float edgeRight = static_cast<float>(b + 1u) * invB;
                        const float curCdf = quarticCdf((edgeRight - x) * invRadius);
                        out[d * B + b] = curCdf - prevCdf;
                        prevCdf = curCdf;
                    }
                }
            }
        });
    }

    void backward(std::span<const float> inputs, std::span<const float>,
                  std::span<const float> dOutputs, std::span<float>,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        if (dInputs.empty()) {
            return;
        }
        const uint32_t inD = cfg_.inputDim;
        const uint32_t B = cfg_.numBins;
        const float invB = 1.0f / static_cast<float>(B);
        const float radius = 2.0f * invB;
        const float invRadius = 1.0f / radius;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * inD;
                const float* dOut = dOutputs.data() + static_cast<size_t>(s) * outDim_;
                float* dIn = dInputs.data() + static_cast<size_t>(s) * inD;
                for (uint32_t d = 0; d < inD; ++d) {
                    const float x = sanitizeInput(in[d]);
                    float prevPdf = quarticPdf((0.0f - x) * invRadius);
                    float acc = 0.0f;
                    for (uint32_t b = 0; b < B; ++b) {
                        const float edgeRight = static_cast<float>(b + 1u) * invB;
                        const float curPdf = quarticPdf((edgeRight - x) * invRadius);
                        // d/dx [ F((e1-x)/r) - F((e0-x)/r) ] = -(K(u1) - K(u0)) / r
                        const float dy_dx = -(curPdf - prevPdf) * invRadius;
                        acc += dOut[d * B + b] * dy_dx;
                        prevPdf = curPdf;
                    }
                    dIn[d] = std::isfinite(in[d]) ? acc : 0.0f;
                }
            }
        });
    }

private:
    EncodingConfig cfg_;
    uint32_t outDim_;
};

// ===========================================================================
// 5. SphericalHarmonicsEncoding (real SH, L in {2, 3, 4} -> 4, 9, 16 coeffs)
// ===========================================================================
class SphericalHarmonicsEncoding final : public IEncoding {
public:
    explicit SphericalHarmonicsEncoding(EncodingConfig cfg)
        : cfg_(std::move(cfg)), outDim_(cfg_.shDegree * cfg_.shDegree) {}

    const EncodingConfig& config() const noexcept override { return cfg_; }
    uint32_t inputDim() const noexcept override { return 3; }
    uint32_t rawOutputDim() const noexcept override { return outDim_; }
    uint32_t outputDim() const noexcept override { return outDim_; }
    uint64_t paramCount() const noexcept override { return 0; }
    void initParams(std::span<float>, uint64_t) const override {}

    void forward(std::span<const float> inputs, std::span<const float>,
                 std::span<float> outputs, uint32_t sampleCount) const override {
        const uint32_t L = cfg_.shDegree;
        const bool norm = cfg_.normalizeInput;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 3u;
                float* out = outputs.data() + static_cast<size_t>(s) * outDim_;

                float x = sanitizeInput(in[0]);
                float y = sanitizeInput(in[1]);
                float z = sanitizeInput(in[2]);
                if (norm) {
                    const float len = std::sqrt(x * x + y * y + z * z);
                    const float invLen = (len > 1e-8f) ? (1.0f / len) : 0.0f;
                    x *= invLen;
                    y *= invLen;
                    z *= invLen;
                } else {
                    x = sphericalHarmonicsInput(x);
                    y = sphericalHarmonicsInput(y);
                    z = sphericalHarmonicsInput(z);
                }

                // L >= 1 (band 0)
                out[0] = 0.28209479177387814f;

                // L >= 2 (band 1)
                out[1] = -0.4886025119029199f * y;
                out[2] =  0.4886025119029199f * z;
                out[3] = -0.4886025119029199f * x;

                if (L >= 3u) {
                    const float xx = x * x;
                    const float yy = y * y;
                    const float zz = z * z;
                    const float xy = x * y;
                    const float yz = y * z;
                    const float xz = x * z;

                    out[4] =  1.0925484305920792f * xy;
                    out[5] = -1.0925484305920792f * yz;
                    out[6] =  0.31539156525252005f * (3.0f * zz - 1.0f);
                    out[7] = -1.0925484305920792f * xz;
                    out[8] =  0.5462742152960396f * (xx - yy);

                    if (L >= 4u) {
                        out[9]  = -0.5900435899266435f * y * (3.0f * xx - yy);
                        out[10] =  2.890611442640554f  * xy * z;
                        out[11] = -0.4570457994644658f * y * (5.0f * zz - 1.0f);
                        out[12] =  0.3731763325901154f * z * (5.0f * zz - 3.0f);
                        out[13] = -0.4570457994644658f * x * (5.0f * zz - 1.0f);
                        out[14] =  1.445305721320277f  * z * (xx - yy);
                        out[15] = -0.5900435899266435f * x * (xx - 3.0f * yy);
                    }
                }
            }
        });
    }

    void backward(std::span<const float> inputs, std::span<const float>,
                  std::span<const float> dOutputs, std::span<float>,
                  std::span<float> dInputs, uint32_t sampleCount) const override {
        if (dInputs.empty()) {
            return;
        }
        const uint32_t L = cfg_.shDegree;
        const bool norm = cfg_.normalizeInput;

        parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t s = begin; s < end; ++s) {
                const float* in = inputs.data() + static_cast<size_t>(s) * 3u;
                const float* g = dOutputs.data() + static_cast<size_t>(s) * outDim_;
                float* dIn = dInputs.data() + static_cast<size_t>(s) * 3u;

                float x = sanitizeInput(in[0]);
                float y = sanitizeInput(in[1]);
                float z = sanitizeInput(in[2]);
                float invLen = 1.0f;
                if (norm) {
                    const float len = std::sqrt(x * x + y * y + z * z);
                    invLen = (len > 1e-8f) ? (1.0f / len) : 0.0f;
                    x *= invLen;
                    y *= invLen;
                    z *= invLen;
                } else {
                    x = sphericalHarmonicsInput(x);
                    y = sphericalHarmonicsInput(y);
                    z = sphericalHarmonicsInput(z);
                }

                // Band 1 derivatives
                float gx = -0.4886025119029199f * g[3];
                float gy = -0.4886025119029199f * g[1];
                float gz =  0.4886025119029199f * g[2];

                if (L >= 3u) {
                    const float xx = x * x;
                    const float yy = y * y;
                    const float zz = z * z;
                    const float xy = x * y;

                    gx +=  1.0925484305920792f * y * g[4]
                         - 1.0925484305920792f * z * g[7]
                         + 1.0925484305920792f * x * g[8];

                    gy +=  1.0925484305920792f * x * g[4]
                         - 1.0925484305920792f * z * g[5]
                         - 1.0925484305920792f * y * g[8];

                    gz += -1.0925484305920792f * y * g[5]
                         + 1.8923493915151203f * z * g[6] // 0.31539156525252005 * 6
                         - 1.0925484305920792f * x * g[7];

                    if (L >= 4u) {
                        gx += -0.5900435899266435f * (6.0f * xy) * g[9]
                             +  2.890611442640554f  * (y * z) * g[10]
                             -  0.4570457994644658f * (5.0f * zz - 1.0f) * g[13]
                             +  1.445305721320277f  * (2.0f * x * z) * g[14]
                             -  0.5900435899266435f * (3.0f * xx - 3.0f * yy) * g[15];

                        gy += -0.5900435899266435f * (3.0f * xx - 3.0f * yy) * g[9]
                             +  2.890611442640554f  * (x * z) * g[10]
                             -  0.4570457994644658f * (5.0f * zz - 1.0f) * g[11]
                             -  1.445305721320277f  * (2.0f * y * z) * g[14]
                             +  0.5900435899266435f * (6.0f * xy) * g[15];

                        gz +=  2.890611442640554f  * xy * g[10]
                             -  0.4570457994644658f * (10.0f * y * z) * g[11]
                             +  0.3731763325901154f * (15.0f * zz - 3.0f) * g[12]
                             -  0.4570457994644658f * (10.0f * x * z) * g[13]
                             +  1.445305721320277f  * (xx - yy) * g[14];
                    }
                }

                if (norm) {
                    const float dot = gx * x + gy * y + gz * z;
                    dIn[0] = (gx - dot * x) * invLen;
                    dIn[1] = (gy - dot * y) * invLen;
                    dIn[2] = (gz - dot * z) * invLen;
                } else {
                    dIn[0] = gx;
                    dIn[1] = gy;
                    dIn[2] = gz;
                }
                for (uint32_t c = 0; c < 3u; ++c) {
                    if (!std::isfinite(in[c])) {
                        dIn[c] = 0.0f;
                    }
                }
            }
        });
    }

private:
    EncodingConfig cfg_;
    uint32_t outDim_;
};

} // namespace

// Internal factory hook called by createEncoding in encoding_grid.cpp
std::unique_ptr<IEncoding> createAnalyticEncoding(const EncodingConfig& cfg) {
    switch (cfg.type) {
    case EncodingType::Identity:
        return std::make_unique<IdentityEncoding>(cfg);
    case EncodingType::Frequency:
        return std::make_unique<FrequencyEncoding>(cfg);
    case EncodingType::TriangleWave:
        return std::make_unique<TriangleWaveEncoding>(cfg);
    case EncodingType::OneBlob:
        return std::make_unique<OneBlobEncoding>(cfg);
    case EncodingType::SphericalHarmonics:
        return std::make_unique<SphericalHarmonicsEncoding>(cfg);
    default:
        return nullptr;
    }
}

} // namespace cynnl
