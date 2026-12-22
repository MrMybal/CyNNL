// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <new>
#include <random>
#include <string>
#include <system_error>
#include <thread>

namespace cynnl {

// The .cynnl format stores every integer and float in little-endian byte order and this
// implementation reads/writes them with memcpy. A big-endian port needs explicit byte swaps.
static_assert(std::endian::native == std::endian::little,
              "CyNNL .cynnl (de)serialization requires a little-endian host");

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'N', 'L', '\0', '\r', '\n'};

class ByteWriter {
public:
    template <typename T>
    void writePod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t off = buf_.size();
        buf_.resize(off + sizeof(T));
        std::memcpy(buf_.data() + off, &v, sizeof(T));
    }

    void writeBytes(const void* ptr, size_t n) {
        if (n == 0u) return;
        const size_t off = buf_.size();
        buf_.resize(off + n);
        std::memcpy(buf_.data() + off, ptr, n);
    }

    template <typename T>
    void writeSpan(std::span<const T> s) {
        static_assert(std::is_trivially_copyable_v<T>);
        writeBytes(s.data(), s.size() * sizeof(T));
    }

    [[nodiscard]] const std::vector<uint8_t>& data() const noexcept { return buf_; }
    [[nodiscard]] std::vector<uint8_t> take() noexcept { return std::move(buf_); }

private:
    std::vector<uint8_t> buf_;
};

class ByteReader {
public:
    explicit ByteReader(std::span<const uint8_t> data) : data_(data) {}

    template <typename T>
    bool readPod(T& out) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (pos_ + sizeof(T) > data_.size()) {
            return false;
        }
        std::memcpy(&out, data_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    template <typename T, typename A>
    bool readVec(std::vector<T, A>& out, uint64_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        // Bound check before any allocation (count may come from an untrusted file)
        if (count > remaining() / sizeof(T)) {
            return false;
        }
        const size_t byteCount = static_cast<size_t>(count) * sizeof(T);
        out.resize(static_cast<size_t>(count));
        if (byteCount > 0u) {
            std::memcpy(out.data(), data_.data() + pos_, byteCount);
            pos_ += byteCount;
        }
        return true;
    }

    [[nodiscard]] size_t remaining() const noexcept { return data_.size() - pos_; }
    [[nodiscard]] bool atEnd() const noexcept { return pos_ == data_.size(); }

private:
    std::span<const uint8_t> data_;
    size_t pos_ = 0;
};

void writeEncodingConfig(ByteWriter& w, const EncodingConfig& cfg) {
    w.writePod(static_cast<uint8_t>(cfg.type));
    w.writePod(static_cast<uint8_t>(cfg.includeIdentity ? 1 : 0));
    w.writePod(static_cast<uint8_t>(cfg.normalizeInput ? 1 : 0));
    w.writePod(static_cast<uint8_t>(cfg.alignOutputTo16 ? 1 : 0));
    w.writePod(cfg.inputDim);
    w.writePod(cfg.numFrequencies);
    w.writePod(cfg.numBins);
    w.writePod(cfg.shDegree);
    w.writePod(cfg.numLevels);
    w.writePod(cfg.featuresPerLevel);
    w.writePod(cfg.baseResolution);
    w.writePod(cfg.perLevelScale);
    w.writePod(cfg.log2HashmapSize);

    const uint32_t sliceCount = static_cast<uint32_t>(cfg.slices.size());
    w.writePod(sliceCount);
    for (const auto& s : cfg.slices) {
        w.writePod(s.inputOffset);
        writeEncodingConfig(w, s.config);
    }
}

bool readEncodingConfig(ByteReader& r, EncodingConfig& cfg, uint32_t depth = 0) {
    if (depth > 8u) {
        return false;
    }
    uint8_t typeU8 = 0, incId = 0, normIn = 0, align16 = 0;
    if (!r.readPod(typeU8) || !r.readPod(incId) || !r.readPod(normIn) || !r.readPod(align16)) {
        return false;
    }
    if (typeU8 > static_cast<uint8_t>(EncodingType::Composite) || incId > 1u || normIn > 1u || align16 > 1u) {
        return false;
    }
    cfg.type = static_cast<EncodingType>(typeU8);
    cfg.includeIdentity = (incId != 0u);
    cfg.normalizeInput = (normIn != 0u);
    cfg.alignOutputTo16 = (align16 != 0u);

    if (!r.readPod(cfg.inputDim) || !r.readPod(cfg.numFrequencies) || !r.readPod(cfg.numBins) ||
        !r.readPod(cfg.shDegree) || !r.readPod(cfg.numLevels) || !r.readPod(cfg.featuresPerLevel) ||
        !r.readPod(cfg.baseResolution) || !r.readPod(cfg.perLevelScale) ||
        !r.readPod(cfg.log2HashmapSize)) {
        return false;
    }

    uint32_t sliceCount = 0;
    if (!r.readPod(sliceCount) || sliceCount > kMaxCompositeSlices) {
        return false;
    }
    cfg.slices.resize(sliceCount);
    for (uint32_t i = 0; i < sliceCount; ++i) {
        if (!r.readPod(cfg.slices[i].inputOffset) ||
            !readEncodingConfig(r, cfg.slices[i].config, depth + 1u)) {
            return false;
        }
    }
    return true;
}

struct PendingSection {
    char tag[4];
    uint32_t flags = 0;
    std::vector<uint8_t> payload;
};

void addSection(std::vector<PendingSection>& list, const char tag[4], std::vector<uint8_t> payload,
                uint32_t flags = 0) {
    PendingSection s;
    std::memcpy(s.tag, tag, 4);
    s.flags = flags;
    s.payload = std::move(payload);
    list.push_back(std::move(s));
}

bool tagEquals(const char a[4], const char b[4]) noexcept {
    return std::memcmp(a, b, 4) == 0;
}

constexpr uint32_t kKnownSaveFlags = static_cast<uint32_t>(SaveFlags::FullWithOptim);

// Every section tag a version-1 writer can emit, in writer order.
constexpr char kKnownTags[][4] = {
    {'M', 'E', 'T', 'A'}, {'E', 'N', 'C', 'D'}, {'M', 'L', 'P', 'C'}, {'W', '3', '2', 'M'},
    {'W', '1', '6', 'I'}, {'W', '8', 'Q', 'T'}, {'W', 'E', 'M', 'A'}, {'E', 'P', 'R', 'M'},
    {'E', 'E', 'M', 'A'}, {'O', 'P', 'T', 'M'}};
constexpr size_t kKnownTagCount = sizeof(kKnownTags) / sizeof(kKnownTags[0]);

int knownTagIndex(const char tag[4]) noexcept {
    for (size_t i = 0; i < kKnownTagCount; ++i) {
        if (tagEquals(tag, kKnownTags[i])) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::string pathText(const std::filesystem::path& p) {
    try {
        return p.string();
    } catch (...) {
        return "<unprintable path>";
    }
}

Status checkSaveFlags(const CpuNetwork& network, SaveFlags flags) {
    const uint32_t bits = static_cast<uint32_t>(flags);
    if ((bits & ~kKnownSaveFlags) != 0u) {
        return Status::error(StatusCode::InvalidArgument, "SaveFlags contains unknown bits");
    }
    if (!hasFlag(flags, SaveFlags::Fp32Weights) && !hasFlag(flags, SaveFlags::Fp16Weights)) {
        return Status::error(StatusCode::InvalidArgument,
                             "SaveFlags must include Fp32Weights or Fp16Weights (file could not be reloaded)");
    }
    if (network.encParamsPerNetwork() > 0 && !hasFlag(flags, SaveFlags::EncodingParams)) {
        return Status::error(StatusCode::InvalidArgument,
                             "SaveFlags must include EncodingParams for an encoding with trainable parameters");
    }
    return Status::success();
}

// A half whose exponent bits are all set is an infinity or a NaN.
bool allFiniteHalves(std::span<const uint16_t> halves) noexcept {
    return std::none_of(halves.begin(), halves.end(), [](uint16_t h) { return (h & 0x7C00u) == 0x7C00u; });
}

std::string nonFiniteMessage(const char* tag) {
    return "Non-finite value (NaN or infinity) in section " + std::string(tag, 4);
}

bool allFinite(const Vector<OptimizerState>& states) noexcept {
    return std::all_of(states.begin(), states.end(), [](const OptimizerState& st) {
        return cynnl::allFinite(st.m) && cynnl::allFinite(st.v);
    });
}

// What deserializeNetwork() would refuse must not be saved: it could replace the last good file.
// Same rule on both sides: the FP16 weights only count when there are no FP32 ones.
Status checkFiniteWeights(const CpuNetwork& network, SaveFlags flags) {
    const bool ema = hasFlag(flags, SaveFlags::EmaWeights) && network.config().ema.enabled;
    const bool encoding = hasFlag(flags, SaveFlags::EncodingParams);
    const bool fp32 = hasFlag(flags, SaveFlags::Fp32Weights);
    const char* tag = nullptr;
    if (fp32 && !cynnl::allFinite(network.mlpMasterParams())) {
        tag = "W32M";
    } else if (!fp32 && !allFiniteHalves(network.mlpFp16Params())) {
        tag = "W16I";
    } else if (ema && !cynnl::allFinite(network.mlpEmaParams())) {
        tag = "WEMA";
    } else if (encoding && !cynnl::allFinite(network.encMasterParams())) {
        tag = "EPRM";
    } else if (encoding && ema && !cynnl::allFinite(network.encEmaParams())) {
        tag = "EEMA";
    } else if (hasFlag(flags, SaveFlags::OptimizerState) &&
               !(allFinite(network.mlpOptimStates()) && allFinite(network.encOptimStates()))) {
        tag = "OPTM";
    }
    return tag == nullptr ? Status::success()
                          : Status::error(StatusCode::InvalidArgument, nonFiniteMessage(tag) + ": not saved");
}

Result<std::vector<uint8_t>> serializeNetworkImpl(const CpuNetwork& network, SaveFlags flags) {
    if (auto st = checkSaveFlags(network, flags); !st.ok()) {
        return st;
    }
    if (auto st = checkFiniteWeights(network, flags); !st.ok()) {
        return st;
    }
    const auto& cfg = network.config();
    std::vector<PendingSection> sections;

    // 1. META section
    {
        ByteWriter w;
        w.writePod(cfg.networkCount);
        w.writePod(network.inputDim());
        w.writePod(network.encodedDim());
        w.writePod(network.outputDim());
        w.writePod(cfg.seed);
        w.writePod(static_cast<uint8_t>(cfg.loss));
        w.writePod(static_cast<uint8_t>(cfg.ema.enabled ? 1 : 0));
        w.writePod(static_cast<uint8_t>(cfg.ema.biasCorrectedWarmup ? 1 : 0));
        w.writePod(static_cast<uint8_t>(cfg.optimizer.type));
        w.writePod(cfg.lossEpsilon);
        w.writePod(cfg.huberDelta);
        w.writePod(cfg.ema.decay);
        w.writePod(cfg.optimizer.learningRate);
        w.writePod(cfg.optimizer.encodingLearningRate);
        w.writePod(cfg.optimizer.beta1);
        w.writePod(cfg.optimizer.beta2);
        w.writePod(cfg.optimizer.epsilon);
        w.writePod(cfg.optimizer.momentum);
        w.writePod(cfg.optimizer.weightDecay);
        w.writePod(cfg.optimizer.lossScale);
        w.writePod(static_cast<uint8_t>(cfg.optimizer.dynamicLossScale ? 1 : 0));
        w.writePod(static_cast<uint8_t>(0));
        w.writePod(static_cast<uint16_t>(0));
        addSection(sections, "META", w.take());
    }

    // 2. ENCD section
    {
        ByteWriter w;
        writeEncodingConfig(w, cfg.encoding);
        addSection(sections, "ENCD", w.take());
    }

    // 3. MLPC section
    {
        ByteWriter w;
        w.writePod(cfg.mlp.hiddenWidth);
        w.writePod(cfg.mlp.hiddenLayers);
        w.writePod(cfg.mlp.outputDim);
        w.writePod(static_cast<uint8_t>(cfg.mlp.hiddenActivation));
        w.writePod(static_cast<uint8_t>(cfg.mlp.outputActivation));
        w.writePod(static_cast<uint8_t>(cfg.mlp.useBias ? 1 : 0));
        w.writePod(static_cast<uint8_t>(cfg.qat.enabled ? 1 : 0));
        w.writePod(static_cast<uint8_t>(cfg.qat.quantizeHiddenActivations ? 1 : 0));
        w.writePod(static_cast<uint8_t>(0));
        w.writePod(static_cast<uint16_t>(0));
        w.writePod(cfg.mlp.leakyReluAlpha);
        w.writePod(cfg.mlp.softplusBeta);
        w.writePod(cfg.mlp.safeExpMaxLog);
        addSection(sections, "MLPC", w.take());
    }

    // 4. W32M (FP32 master MLP weights)
    if (hasFlag(flags, SaveFlags::Fp32Weights)) {
        ByteWriter w;
        w.writeSpan(std::span<const float>(network.mlpMasterParams()));
        addSection(sections, "W32M", w.take());
    }

    // 5. W16I (FP16 inference MLP weights)
    if (hasFlag(flags, SaveFlags::Fp16Weights)) {
        ByteWriter w;
        w.writeSpan(std::span<const uint16_t>(network.mlpFp16Params()));
        addSection(sections, "W16I", w.take());
    }

    // 6. W8QT (INT8 quantized weights + scales + biases)
    if (hasFlag(flags, SaveFlags::Int8Weights)) {
        const auto& q = network.mlpQuantized();
        ByteWriter w;
        w.writePod(q.weightsPerNetwork);
        w.writePod(q.scalesPerNetwork);
        w.writePod(q.biasesPerNetwork);
        w.writePod(static_cast<uint32_t>(0));
        w.writeSpan(std::span<const int8_t>(q.weights));
        w.writeSpan(std::span<const float>(q.scales));
        w.writeSpan(std::span<const float>(q.biases));
        addSection(sections, "W8QT", w.take());
    }

    // 7. WEMA (EMA MLP weights FP32)
    if (hasFlag(flags, SaveFlags::EmaWeights) && cfg.ema.enabled) {
        ByteWriter w;
        w.writeSpan(std::span<const float>(network.mlpEmaParams()));
        addSection(sections, "WEMA", w.take());
    }

    // 8. EPRM / EEMA (Trainable encoding parameters)
    if (hasFlag(flags, SaveFlags::EncodingParams) && network.encParamsPerNetwork() > 0) {
        {
            ByteWriter w;
            w.writeSpan(std::span<const float>(network.encMasterParams()));
            addSection(sections, "EPRM", w.take());
        }
        if (hasFlag(flags, SaveFlags::EmaWeights) && cfg.ema.enabled) {
            ByteWriter w;
            w.writeSpan(std::span<const float>(network.encEmaParams()));
            addSection(sections, "EEMA", w.take());
        }
    }

    // 9. OPTM (Optional optimizer moments & step counters)
    if (hasFlag(flags, SaveFlags::OptimizerState)) {
        ByteWriter w;
        auto writeOptimVec = [&](const Vector<OptimizerState>& vec) {
            w.writePod(static_cast<uint32_t>(vec.size()));
            for (const auto& st : vec) {
                w.writePod(st.step);
                w.writePod(st.currentLossScale);
                w.writePod(st.goodStepsSinceOverflow);
                w.writePod(static_cast<uint64_t>(st.m.size()));
                w.writePod(static_cast<uint64_t>(st.v.size()));
                w.writeSpan(std::span<const float>(st.m));
                w.writeSpan(std::span<const float>(st.v));
            }
        };
        writeOptimVec(network.mlpOptimStates());
        writeOptimVec(network.encOptimStates());
        addSection(sections, "OPTM", w.take());
    }

    // Layout calculation (64-byte aligned section payloads)
    const uint32_t sectionCount = static_cast<uint32_t>(sections.size());
    const uint64_t tableOffset = sizeof(CynnlFileHeader);
    const uint64_t tableBytes = static_cast<uint64_t>(sectionCount) * sizeof(CynnlSectionEntry);
    uint64_t cursor = alignUp64(tableOffset + tableBytes, kCynnlSectionAlignment);

    std::vector<CynnlSectionEntry> entries(sectionCount);
    for (uint32_t i = 0; i < sectionCount; ++i) {
        std::memcpy(entries[i].tag, sections[i].tag, 4);
        entries[i].flags = sections[i].flags;
        entries[i].offset = cursor;
        entries[i].byteSize = sections[i].payload.size();
        entries[i].crc32 = crc32(sections[i].payload);
        entries[i].reserved = 0u;
        cursor = alignUp64(cursor + entries[i].byteSize, kCynnlSectionAlignment);
    }

    const uint64_t totalFileSize = cursor;
    std::vector<uint8_t> out(static_cast<size_t>(totalFileSize), 0u);

    // Copy section table & payloads
    std::memcpy(out.data() + tableOffset, entries.data(), static_cast<size_t>(tableBytes));
    for (uint32_t i = 0; i < sectionCount; ++i) {
        if (!sections[i].payload.empty()) {
            std::memcpy(out.data() + entries[i].offset,
                        sections[i].payload.data(),
                        sections[i].payload.size());
        }
    }

    // Build header & checksums
    CynnlFileHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.formatVersion = kCynnlFormatVersion;
    hdr.flags = static_cast<uint32_t>(flags);
    hdr.sectionCount = sectionCount;
    hdr.headerSize = sizeof(CynnlFileHeader);
    hdr.totalFileSize = totalFileSize;
    hdr.payloadCrc32 = crc32(std::span<const uint8_t>(out).subspan(sizeof(CynnlFileHeader)));
    hdr.headerCrc32 = crc32(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(&hdr), offsetof(CynnlFileHeader, headerCrc32)));

    std::memcpy(out.data(), &hdr, sizeof(CynnlFileHeader));
    return out;
}


Status formatError(std::string msg) {
    return Status::error(StatusCode::InvalidFormat, std::move(msg));
}

bool allZero(const uint8_t* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0u) {
            return false;
        }
    }
    return true;
}

struct OptimExpectation {
    uint64_t mSize = 0;
    uint64_t vSize = 0;
};

Result<CpuNetwork> deserializeNetworkImpl(std::span<const uint8_t> bytes) {
    // ---------------------------------------------------------------------
    // 1. Header
    // ---------------------------------------------------------------------
    if (bytes.size() < sizeof(CynnlFileHeader)) {
        return formatError("File smaller than .cynnl header");
    }

    CynnlFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CynnlFileHeader));

    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
        return formatError("Invalid .cynnl magic bytes");
    }
    // The format carries a single version number (no major/minor split): any layout change
    // bumps it, so readers require strict equality.
    if (hdr.formatVersion != kCynnlFormatVersion) {
        return Status::error(StatusCode::Unsupported, "Unsupported .cynnl format version");
    }
    if (hdr.headerSize != sizeof(CynnlFileHeader)) {
        return formatError("Unexpected .cynnl headerSize");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return formatError("File size mismatch in .cynnl header");
    }

    const uint32_t expectedHdrCrc = crc32(bytes.subspan(0, offsetof(CynnlFileHeader, headerCrc32)));
    if (expectedHdrCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "Header CRC32 mismatch");
    }
    // Every writer zero-fills the reserved bytes (they are not covered by the header CRC).
    if (!allZero(hdr.reserved, sizeof(hdr.reserved))) {
        return formatError("Non-zero reserved bytes in .cynnl header");
    }
    if ((hdr.flags & ~kKnownSaveFlags) != 0u) {
        return formatError("Unknown flag bits in .cynnl header");
    }

    const uint32_t expectedPayloadCrc = crc32(bytes.subspan(sizeof(CynnlFileHeader)));
    if (expectedPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "Payload CRC32 mismatch");
    }

    // ---------------------------------------------------------------------
    // 2. Section table: bounds, alignment, duplicates, overlap, CRC
    // ---------------------------------------------------------------------
    if (hdr.sectionCount > kKnownTagCount) {
        return formatError("Too many sections in .cynnl file");
    }
    const uint64_t tableEnd = sizeof(CynnlFileHeader) +
                              static_cast<uint64_t>(hdr.sectionCount) * sizeof(CynnlSectionEntry);
    if (tableEnd > bytes.size()) {
        return formatError("Truncated section table");
    }

    CynnlSectionEntry entries[kKnownTagCount]{};
    if (hdr.sectionCount > 0u) {
        std::memcpy(entries, bytes.data() + sizeof(CynnlFileHeader),
                    static_cast<size_t>(hdr.sectionCount) * sizeof(CynnlSectionEntry));
    }

    const uint64_t fileSize = bytes.size();
    std::span<const uint8_t> sectionData[kKnownTagCount]{};
    bool present[kKnownTagCount]{};
    for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
        const auto& e = entries[i];
        const std::string tagName(e.tag, 4);
        const int idx = knownTagIndex(e.tag);
        if (idx < 0) {
            return formatError("Unknown section tag");
        }
        if (present[idx]) {
            return formatError("Duplicate section: " + tagName);
        }
        if (e.flags != 0u || e.reserved != 0u) {
            return formatError("Non-zero reserved fields in section entry: " + tagName);
        }
        if (e.offset > fileSize || e.byteSize > fileSize - e.offset) {
            return formatError("Section out of bounds: " + tagName);
        }
        if (e.offset < tableEnd) {
            return formatError("Section overlaps the header or section table: " + tagName);
        }
        if ((e.offset % kCynnlSectionAlignment) != 0u) {
            return formatError("Misaligned section offset: " + tagName);
        }
        auto slice = bytes.subspan(static_cast<size_t>(e.offset), static_cast<size_t>(e.byteSize));
        if (crc32(slice) != e.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, "Section CRC32 mismatch: " + tagName);
        }
        present[idx] = true;
        sectionData[idx] = slice;
    }

    // Sections must not overlap each other (sort by offset, compare neighbours).
    {
        uint32_t order[kKnownTagCount]{};
        for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
            order[i] = i;
        }
        std::sort(order, order + hdr.sectionCount,
                  [&](uint32_t a, uint32_t b) { return entries[a].offset < entries[b].offset; });
        for (uint32_t k = 1; k < hdr.sectionCount; ++k) {
            const auto& prev = entries[order[k - 1u]];
            const auto& cur = entries[order[k]];
            if (prev.offset + prev.byteSize > cur.offset) { // both terms <= fileSize: no overflow
                return formatError("Overlapping sections in .cynnl file");
            }
        }
    }

    enum Tag : size_t { META = 0, ENCD, MLPC, W32M, W16I, W8QT, WEMA, EPRM, EEMA, OPTM };
    for (size_t required : {META, ENCD, MLPC}) {
        if (!present[required]) {
            return formatError("Missing section: " + std::string(kKnownTags[required], 4));
        }
    }

    // ---------------------------------------------------------------------
    // 3. Configuration sections (META, ENCD, MLPC)
    // ---------------------------------------------------------------------
    NetworkConfig cfg;
    uint32_t fileInDim = 0, fileEncDim = 0, fileOutDim = 0;
    {
        ByteReader r(sectionData[META]);
        uint8_t lossU8 = 0, emaEn = 0, emaWarmup = 0, optU8 = 0, dynLs = 0, pad8 = 0;
        uint16_t pad16 = 0;
        if (!r.readPod(cfg.networkCount) || !r.readPod(fileInDim) || !r.readPod(fileEncDim) ||
            !r.readPod(fileOutDim) || !r.readPod(cfg.seed) ||
            !r.readPod(lossU8) || !r.readPod(emaEn) || !r.readPod(emaWarmup) || !r.readPod(optU8) ||
            !r.readPod(cfg.lossEpsilon) || !r.readPod(cfg.huberDelta) || !r.readPod(cfg.ema.decay) ||
            !r.readPod(cfg.optimizer.learningRate) || !r.readPod(cfg.optimizer.encodingLearningRate) ||
            !r.readPod(cfg.optimizer.beta1) || !r.readPod(cfg.optimizer.beta2) ||
            !r.readPod(cfg.optimizer.epsilon) || !r.readPod(cfg.optimizer.momentum) ||
            !r.readPod(cfg.optimizer.weightDecay) || !r.readPod(cfg.optimizer.lossScale) ||
            !r.readPod(dynLs) || !r.readPod(pad8) || !r.readPod(pad16) || !r.atEnd()) {
            return formatError("Malformed META section");
        }
        if (emaEn > 1u || emaWarmup > 1u || dynLs > 1u || pad8 != 0u || pad16 != 0u) {
            return formatError("Malformed META section");
        }
        if (lossU8 > static_cast<uint8_t>(LossType::External) ||
            optU8 > static_cast<uint8_t>(OptimizerType::Adam)) {
            return formatError("Invalid enum value in META section");
        }
        cfg.loss = static_cast<LossType>(lossU8);
        cfg.ema.enabled = (emaEn != 0u);
        cfg.ema.biasCorrectedWarmup = (emaWarmup != 0u);
        cfg.optimizer.type = static_cast<OptimizerType>(optU8);
        cfg.optimizer.dynamicLossScale = (dynLs != 0u);
    }
    {
        ByteReader r(sectionData[ENCD]);
        if (!readEncodingConfig(r, cfg.encoding) || !r.atEnd()) {
            return formatError("Malformed ENCD section");
        }
    }
    {
        ByteReader r(sectionData[MLPC]);
        uint8_t hAct = 0, oAct = 0, useBias = 0, qatEn = 0, qatAct = 0, pad8 = 0;
        uint16_t pad16 = 0;
        if (!r.readPod(cfg.mlp.hiddenWidth) || !r.readPod(cfg.mlp.hiddenLayers) ||
            !r.readPod(cfg.mlp.outputDim) || !r.readPod(hAct) || !r.readPod(oAct) ||
            !r.readPod(useBias) || !r.readPod(qatEn) || !r.readPod(qatAct) ||
            !r.readPod(pad8) || !r.readPod(pad16) ||
            !r.readPod(cfg.mlp.leakyReluAlpha) || !r.readPod(cfg.mlp.softplusBeta) ||
            !r.readPod(cfg.mlp.safeExpMaxLog) || !r.atEnd()) {
            return formatError("Malformed MLPC section");
        }
        if (useBias > 1u || qatEn > 1u || qatAct > 1u || pad8 != 0u || pad16 != 0u) {
            return formatError("Malformed MLPC section");
        }
        if (hAct > static_cast<uint8_t>(Activation::SafeExp) || oAct > static_cast<uint8_t>(Activation::SafeExp)) {
            return formatError("Invalid activation in MLPC section");
        }
        cfg.mlp.hiddenActivation = static_cast<Activation>(hAct);
        cfg.mlp.outputActivation = static_cast<Activation>(oAct);
        cfg.mlp.useBias = (useBias != 0u);
        cfg.qat.enabled = (qatEn != 0u);
        cfg.qat.quantizeHiddenActivations = (qatAct != 0u);
    }

    if (auto st = validateNetworkConfig(cfg); !st.ok()) {
        return Status::error(st.code, "Invalid network configuration in .cynnl file: " + st.message);
    }

    // ---------------------------------------------------------------------
    // 4. Expected sizes, computed without allocating any parameter storage
    // ---------------------------------------------------------------------
    auto encRes = createEncoding(cfg.encoding);
    if (!encRes.ok()) {
        return encRes.status();
    }
    const auto& enc = *encRes.value();
    auto mlpRes = CpuMlp::create(enc.outputDim(), cfg.mlp, cfg.networkCount);
    if (!mlpRes.ok()) {
        return mlpRes.status();
    }
    const auto& mlp = mlpRes.value();

    if (enc.inputDim() != fileInDim || enc.outputDim() != fileEncDim || mlp.outputDim() != fileOutDim) {
        return formatError("Dimensions in META do not match topology");
    }

    const uint64_t nets = cfg.networkCount;
    const uint64_t mlpPerNet = mlp.paramsPerNetwork();
    const uint64_t encPerNet = enc.paramCount();
    const uint64_t mlpCount = mlpPerNet * nets;
    const uint64_t encCount = encPerNet * nets;

    // Header flags must describe exactly the sections that are present.
    const SaveFlags flags = static_cast<SaveFlags>(hdr.flags);
    const bool emaOn = cfg.ema.enabled;
    const bool hasEnc = encPerNet > 0u;
    struct Expect { size_t tag; bool expected; };
    const Expect expectations[] = {
        {W32M, hasFlag(flags, SaveFlags::Fp32Weights)},
        {W16I, hasFlag(flags, SaveFlags::Fp16Weights)},
        {W8QT, hasFlag(flags, SaveFlags::Int8Weights)},
        {WEMA, hasFlag(flags, SaveFlags::EmaWeights) && emaOn},
        {EPRM, hasFlag(flags, SaveFlags::EncodingParams) && hasEnc},
        {EEMA, hasFlag(flags, SaveFlags::EncodingParams) && hasFlag(flags, SaveFlags::EmaWeights) && emaOn && hasEnc},
        {OPTM, hasFlag(flags, SaveFlags::OptimizerState)},
    };
    for (const auto& ex : expectations) {
        if (present[ex.tag] != ex.expected) {
            return formatError(std::string(ex.expected ? "Missing section: " : "Unexpected section: ") +
                               std::string(kKnownTags[ex.tag], 4) + " (header flags mismatch)");
        }
    }
    if (!present[W32M] && !present[W16I]) {
        return formatError("Missing section: W32M or W16I (no MLP weights)");
    }
    if (hasEnc && !present[EPRM]) {
        return formatError("Missing section: EPRM (encoding has trainable parameters)");
    }

    auto checkSize = [&](size_t tag, uint64_t count, uint64_t elemSize) -> Status {
        if (present[tag] && sectionData[tag].size() != count * elemSize) { // count <= 2^32: no overflow
            return formatError(std::string(kKnownTags[tag], 4) + " byte size mismatch");
        }
        return Status::success();
    };
    for (auto st : {checkSize(W32M, mlpCount, 4), checkSize(W16I, mlpCount, 2), checkSize(WEMA, mlpCount, 4),
                    checkSize(EPRM, encCount, 4), checkSize(EEMA, encCount, 4)}) {
        if (!st.ok()) {
            return st;
        }
    }

    if (present[W8QT]) {
        uint64_t wPerNet = 0, sPerNet = 0, bPerNet = 0;
        for (const auto& lay : mlp.layers()) {
            wPerNet += static_cast<uint64_t>(lay.outDim) * lay.inDim;
            sPerNet += lay.outDim;
            bPerNet += cfg.mlp.useBias ? lay.outDim : 0u;
        }
        ByteReader r(sectionData[W8QT]);
        uint32_t fw = 0, fs = 0, fb = 0, pad = 0;
        if (!r.readPod(fw) || !r.readPod(fs) || !r.readPod(fb) || !r.readPod(pad) ||
            fw != wPerNet || fs != sPerNet || fb != bPerNet || pad != 0u ||
            r.remaining() != nets * (wPerNet + 4u * sPerNet + 4u * bPerNet)) {
            return formatError("W8QT layout does not match topology");
        }
    }

    // OPTM: parse into temporaries with exact size expectations (validated before allocation).
    Vector<OptimizerState> mlpOptim;
    Vector<OptimizerState> encOptim;
    if (present[OPTM]) {
        const bool adam = cfg.optimizer.type == OptimizerType::Adam;
        ByteReader r(sectionData[OPTM]);
        auto readOptimVec = [&](Vector<OptimizerState>& vec, OptimExpectation ex) -> bool {
            uint32_t count = 0;
            if (!r.readPod(count) || count != nets) {
                return false;
            }
            vec.resize(count);
            for (auto& st : vec) {
                uint64_t mSize = 0, vSize = 0;
                if (!r.readPod(st.step) || !r.readPod(st.currentLossScale) ||
                    !r.readPod(st.goodStepsSinceOverflow) || !r.readPod(mSize) || !r.readPod(vSize)) {
                    return false;
                }
                if (mSize != ex.mSize || vSize != ex.vSize ||
                    !std::isfinite(st.currentLossScale) || !(st.currentLossScale > 0.0f)) {
                    return false;
                }
                if (!r.readVec(st.m, mSize) || !r.readVec(st.v, vSize)) {
                    return false;
                }
            }
            return true;
        };
        if (!readOptimVec(mlpOptim, {mlpPerNet, adam ? mlpPerNet : 0u}) ||
            !readOptimVec(encOptim, {encPerNet, (adam && hasEnc) ? encPerNet : 0u}) || !r.atEnd()) {
            return formatError("Malformed OPTM section");
        }
        if (!allFinite(mlpOptim) || !allFinite(encOptim)) {
            return formatError(nonFiniteMessage("OPTM"));
        }
    }

    // ---------------------------------------------------------------------
    // 5. Build the network and restore parameters
    // ---------------------------------------------------------------------
    auto netRes = CpuNetwork::create(cfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    CpuNetwork net = std::move(netRes.value());

    auto& master = net.mlpMasterParams();
    if (present[W32M]) {
        std::memcpy(master.data(), sectionData[W32M].data(), sectionData[W32M].size());
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(mlpCount));
        std::memcpy(tmp.data(), sectionData[W16I].data(), sectionData[W16I].size());
        if (!allFiniteHalves(tmp)) {
            return formatError(nonFiniteMessage("W16I"));
        }
        halfToFloatBuffer(tmp, master);
    }
    net.mlpEmaParams() = master;
    if (present[WEMA]) {
        std::memcpy(net.mlpEmaParams().data(), sectionData[WEMA].data(), sectionData[WEMA].size());
    }

    if (hasEnc) {
        std::memcpy(net.encMasterParams().data(), sectionData[EPRM].data(), sectionData[EPRM].size());
        net.encEmaParams() = net.encMasterParams();
        if (present[EEMA]) {
            std::memcpy(net.encEmaParams().data(), sectionData[EEMA].data(), sectionData[EEMA].size());
        }
    }

    // A NaN would load and run without an error: ReLU even hides it behind a zero.
    const struct { size_t tag; const Vector<float>& values; } restored[] = {
        {W32M, net.mlpMasterParams()}, {WEMA, net.mlpEmaParams()},
        {EPRM, net.encMasterParams()}, {EEMA, net.encEmaParams()},
    };
    for (const auto& r : restored) {
        if (present[r.tag] && !cynnl::allFinite(r.values)) {
            return formatError(nonFiniteMessage(kKnownTags[r.tag]));
        }
    }

    if (present[OPTM]) {
        net.mlpOptimStates() = std::move(mlpOptim);
        net.encOptimStates() = std::move(encOptim);
    }

    net.syncDerivedWeights();
    return net;
}

} // namespace

Result<std::vector<uint8_t>> serializeNetwork(const CpuNetwork& network, SaveFlags flags) {
    try {
        return serializeNetworkImpl(network, flags);
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfRange, "Out of memory while serializing network");
    }
}

Result<CpuNetwork> deserializeNetwork(std::span<const uint8_t> bytes) {
    try {
        return deserializeNetworkImpl(bytes);
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfRange, "Out of memory while deserializing .cynnl data");
    } catch (const std::exception& e) {
        return Status::error(StatusCode::InvalidFormat, std::string("Failed to deserialize .cynnl data: ") + e.what());
    }
}

namespace {

// Temporary file of a save: removed unless the save completed (path cleared).
struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

// "<target>.<random>-<n>.tmp", beside the target so that the final rename stays on one volume. The
// random part separates processes, the counter separates the saves of this process.
std::filesystem::path uniqueTempPath(const std::filesystem::path& target) {
    static std::atomic<uint32_t> counter{0u};
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), ".%08x-%x.tmp", static_cast<unsigned>(std::random_device{}()),
                  static_cast<unsigned>(counter.fetch_add(1u, std::memory_order_relaxed)));
    std::filesystem::path tmp = target;
    tmp += suffix;
    return tmp;
}

// Moves `from` over `to` in one step: rename() on POSIX, MoveFileExW(MOVEFILE_REPLACE_EXISTING) on
// Windows. `to` holds the old or the new content at any time; it is never deleted.
std::error_code replaceFile(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::error_code ec;
    std::filesystem::rename(from, to, ec);
#ifdef _WIN32
    // An antivirus, an indexer, a reader or another save may hold one of the two files for a
    // moment, which Windows refuses to rename: try again for about half a second.
    for (uint32_t delayMs = 1u; ec && delayMs <= 256u; delayMs *= 2u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delayMs));
        std::filesystem::rename(from, to, ec);
    }
#endif
    return ec;
}

} // namespace

Status saveNetworkToFile(const CpuNetwork& network,
                         const std::filesystem::path& path,
                         SaveFlags flags) {
    auto bytesRes = serializeNetwork(network, flags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    const auto& buf = bytesRes.value();

    try {
        // Atomic replace: write a temporary file, close and verify it, then rename it over the target.
        TempFile tmp;
        {
            const std::filesystem::path tmpPath = uniqueTempPath(path);
            std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                return Status::error(StatusCode::IoError, "Failed to open file for writing: " + pathText(tmpPath));
            }
            tmp.path = tmpPath;
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            ofs.flush();
            ofs.close();
            if (ofs.fail()) {
                return Status::error(StatusCode::IoError, "Failed to write .cynnl payload: " + pathText(tmpPath));
            }
        }

        if (const std::error_code ec = replaceFile(tmp.path, path); ec) {
            return Status::error(StatusCode::IoError,
                                 "Failed to move .cynnl file into place: " + pathText(path) + " (" + ec.message() + ")");
        }
        tmp.path.clear();
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfRange, "Out of memory while saving .cynnl file");
    } catch (const std::exception& e) {
        return Status::error(StatusCode::IoError, std::string("Failed to save .cynnl file: ") + e.what());
    }
    return Status::success();
}

Result<CpuNetwork> loadNetworkFromFile(const std::filesystem::path& path) {
    std::vector<uint8_t> bytes;
    try {
        std::error_code ec;
        const uintmax_t size = std::filesystem::file_size(path, ec);
        if (ec) {
            return Status::error(StatusCode::IoError, "Failed to open .cynnl file: " + pathText(path));
        }
        if (size > kCynnlMaxFileSize) {
            return Status::error(StatusCode::OutOfRange, ".cynnl file exceeds the 4 GiB size limit: " + pathText(path));
        }
        if (size < sizeof(CynnlFileHeader)) {
            return Status::error(StatusCode::InvalidFormat, "File smaller than .cynnl header: " + pathText(path));
        }

        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            return Status::error(StatusCode::IoError, "Failed to open .cynnl file: " + pathText(path));
        }
        bytes.resize(static_cast<size_t>(size));
        if (!ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)) ||
            ifs.gcount() != static_cast<std::streamsize>(size)) {
            return Status::error(StatusCode::IoError, "Failed to read .cynnl file: " + pathText(path));
        }
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfRange, "Out of memory while reading .cynnl file");
    } catch (const std::exception& e) {
        return Status::error(StatusCode::IoError, std::string("Failed to read .cynnl file: ") + e.what());
    }
    return deserializeNetwork(std::span<const uint8_t>(bytes));
}

} // namespace cynnl
