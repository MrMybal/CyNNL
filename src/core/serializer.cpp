// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/serializer.hpp"

#include <cstring>
#include <fstream>
#include <string>

namespace cynnl {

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

    template <typename T>
    bool readVec(std::vector<T>& out, size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t byteCount = count * sizeof(T);
        if (pos_ + byteCount > data_.size()) {
            return false;
        }
        out.resize(count);
        if (byteCount > 0u) {
            std::memcpy(out.data(), data_.data() + pos_, byteCount);
            pos_ += byteCount;
        }
        return true;
    }

    [[nodiscard]] size_t remaining() const noexcept { return data_.size() - pos_; }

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
    if (!r.readPod(sliceCount) || sliceCount > 64u) {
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

} // namespace

Result<std::vector<uint8_t>> serializeNetwork(const CpuNetwork& network, SaveFlags flags) {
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
        auto writeOptimVec = [&](const std::vector<OptimizerState>& vec) {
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

Result<CpuNetwork> deserializeNetwork(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynnlFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "File smaller than .cynnl header");
    }

    CynnlFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CynnlFileHeader));

    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
        return Status::error(StatusCode::InvalidFormat, "Invalid .cynnl magic bytes");
    }
    if (hdr.formatVersion != kCynnlFormatVersion) {
        return Status::error(StatusCode::Unsupported, "Unsupported .cynnl format version");
    }
    if (hdr.headerSize != sizeof(CynnlFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "Unexpected .cynnl headerSize");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "File size mismatch in .cynnl header");
    }

    const uint32_t expectedHdrCrc = crc32(bytes.subspan(0, offsetof(CynnlFileHeader, headerCrc32)));
    if (expectedHdrCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "Header CRC32 mismatch");
    }

    const uint32_t expectedPayloadCrc = crc32(bytes.subspan(sizeof(CynnlFileHeader)));
    if (expectedPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "Payload CRC32 mismatch");
    }

    const uint64_t tableEnd = sizeof(CynnlFileHeader) +
                              static_cast<uint64_t>(hdr.sectionCount) * sizeof(CynnlSectionEntry);
    if (tableEnd > bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "Truncated section table");
    }

    std::vector<CynnlSectionEntry> entries(hdr.sectionCount);
    if (hdr.sectionCount > 0u) {
        std::memcpy(entries.data(), bytes.data() + sizeof(CynnlFileHeader),
                    static_cast<size_t>(hdr.sectionCount) * sizeof(CynnlSectionEntry));
    }

    auto findSection = [&](const char tag[4]) -> Result<std::span<const uint8_t>> {
        for (const auto& e : entries) {
            if (tagEquals(e.tag, tag)) {
                if (e.offset + e.byteSize > bytes.size()) {
                    return Status::error(StatusCode::InvalidFormat, "Section out of bounds");
                }
                auto slice = bytes.subspan(static_cast<size_t>(e.offset), static_cast<size_t>(e.byteSize));
                if (crc32(slice) != e.crc32) {
                    return Status::error(StatusCode::ChecksumMismatch,
                                         std::string("Section CRC32 mismatch: ") + std::string(tag, 4));
                }
                return slice;
            }
        }
        return Status::error(StatusCode::InvalidFormat,
                             std::string("Missing section: ") + std::string(tag, 4));
    };

    NetworkConfig cfg;

    // 1. META
    uint32_t fileInDim = 0, fileEncDim = 0, fileOutDim = 0;
    {
        auto sec = findSection("META");
        if (!sec.ok()) return sec.status();
        ByteReader r(sec.value());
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
            !r.readPod(dynLs) || !r.readPod(pad8) || !r.readPod(pad16)) {
            return Status::error(StatusCode::InvalidFormat, "Malformed META section");
        }
        cfg.loss = static_cast<LossType>(lossU8);
        cfg.ema.enabled = (emaEn != 0u);
        cfg.ema.biasCorrectedWarmup = (emaWarmup != 0u);
        cfg.optimizer.type = static_cast<OptimizerType>(optU8);
        cfg.optimizer.dynamicLossScale = (dynLs != 0u);
    }

    // 2. ENCD
    {
        auto sec = findSection("ENCD");
        if (!sec.ok()) return sec.status();
        ByteReader r(sec.value());
        if (!readEncodingConfig(r, cfg.encoding)) {
            return Status::error(StatusCode::InvalidFormat, "Malformed ENCD section");
        }
    }

    // 3. MLPC
    {
        auto sec = findSection("MLPC");
        if (!sec.ok()) return sec.status();
        ByteReader r(sec.value());
        uint8_t hAct = 0, oAct = 0, useBias = 0, qatEn = 0, qatAct = 0, pad8 = 0;
        uint16_t pad16 = 0;
        if (!r.readPod(cfg.mlp.hiddenWidth) || !r.readPod(cfg.mlp.hiddenLayers) ||
            !r.readPod(cfg.mlp.outputDim) || !r.readPod(hAct) || !r.readPod(oAct) ||
            !r.readPod(useBias) || !r.readPod(qatEn) || !r.readPod(qatAct) ||
            !r.readPod(pad8) || !r.readPod(pad16) ||
            !r.readPod(cfg.mlp.leakyReluAlpha) || !r.readPod(cfg.mlp.softplusBeta) ||
            !r.readPod(cfg.mlp.safeExpMaxLog)) {
            return Status::error(StatusCode::InvalidFormat, "Malformed MLPC section");
        }
        cfg.mlp.hiddenActivation = static_cast<Activation>(hAct);
        cfg.mlp.outputActivation = static_cast<Activation>(oAct);
        cfg.mlp.useBias = (useBias != 0u);
        cfg.qat.enabled = (qatEn != 0u);
        cfg.qat.quantizeHiddenActivations = (qatAct != 0u);
    }

    auto netRes = CpuNetwork::create(cfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    CpuNetwork net = std::move(netRes.value());

    if (net.inputDim() != fileInDim || net.encodedDim() != fileEncDim || net.outputDim() != fileOutDim) {
        return Status::error(StatusCode::InvalidFormat, "Dimensions in META do not match topology");
    }

    // 4. Restore MLP weights (prefer W32M, fallback to W16I)
    const size_t expectedMlpCount = net.mlpMasterParams().size();
    auto w32 = findSection("W32M");
    if (w32.ok()) {
        if (w32.value().size() != expectedMlpCount * sizeof(float)) {
            return Status::error(StatusCode::InvalidFormat, "W32M byte size mismatch");
        }
        std::memcpy(net.mlpMasterParams().data(), w32.value().data(), w32.value().size());
        net.mlpEmaParams() = net.mlpMasterParams();
    } else if (w32.status().code == StatusCode::ChecksumMismatch) {
        return w32.status();
    } else {
        auto w16 = findSection("W16I");
        if (!w16.ok()) {
            return w16.status();
        }
        if (w16.value().size() != expectedMlpCount * sizeof(uint16_t)) {
            return Status::error(StatusCode::InvalidFormat, "W16I byte size mismatch");
        }
        std::vector<uint16_t> tmp(expectedMlpCount);
        std::memcpy(tmp.data(), w16.value().data(), w16.value().size());
        halfToFloatBuffer(tmp, net.mlpMasterParams());
        net.mlpEmaParams() = net.mlpMasterParams();
    }

    // Verify optional W16I / W8QT CRC even if W32M was loaded
    if (auto w16 = findSection("W16I"); !w16.ok() && w16.status().code == StatusCode::ChecksumMismatch) {
        return w16.status();
    }
    if (auto w8 = findSection("W8QT"); !w8.ok() && w8.status().code == StatusCode::ChecksumMismatch) {
        return w8.status();
    }

    // 5. WEMA
    if (auto wema = findSection("WEMA"); wema.ok()) {
        if (wema.value().size() != expectedMlpCount * sizeof(float)) {
            return Status::error(StatusCode::InvalidFormat, "WEMA byte size mismatch");
        }
        std::memcpy(net.mlpEmaParams().data(), wema.value().data(), wema.value().size());
    } else if (wema.status().code == StatusCode::ChecksumMismatch) {
        return wema.status();
    }

    // 6. EPRM / EEMA
    if (net.encParamsPerNetwork() > 0) {
        const size_t expectedEncCount = net.encMasterParams().size();
        if (auto eprm = findSection("EPRM"); eprm.ok()) {
            if (eprm.value().size() != expectedEncCount * sizeof(float)) {
                return Status::error(StatusCode::InvalidFormat, "EPRM byte size mismatch");
            }
            std::memcpy(net.encMasterParams().data(), eprm.value().data(), eprm.value().size());
            net.encEmaParams() = net.encMasterParams();
        } else if (eprm.status().code == StatusCode::ChecksumMismatch) {
            return eprm.status();
        }

        if (auto eema = findSection("EEMA"); eema.ok()) {
            if (eema.value().size() != expectedEncCount * sizeof(float)) {
                return Status::error(StatusCode::InvalidFormat, "EEMA byte size mismatch");
            }
            std::memcpy(net.encEmaParams().data(), eema.value().data(), eema.value().size());
        } else if (eema.status().code == StatusCode::ChecksumMismatch) {
            return eema.status();
        }
    }

    // 7. OPTM
    if (auto optm = findSection("OPTM"); optm.ok()) {
        ByteReader r(optm.value());
        auto readOptimVec = [&](std::vector<OptimizerState>& vec) -> bool {
            uint32_t count = 0;
            if (!r.readPod(count) || count != vec.size()) {
                return false;
            }
            for (uint32_t i = 0; i < count; ++i) {
                uint64_t mSize = 0, vSize = 0;
                if (!r.readPod(vec[i].step) || !r.readPod(vec[i].currentLossScale) ||
                    !r.readPod(vec[i].goodStepsSinceOverflow) ||
                    !r.readPod(mSize) || !r.readPod(vSize) ||
                    !r.readVec(vec[i].m, static_cast<size_t>(mSize)) ||
                    !r.readVec(vec[i].v, static_cast<size_t>(vSize))) {
                    return false;
                }
            }
            return true;
        };
        if (!readOptimVec(net.mlpOptimStates()) || !readOptimVec(net.encOptimStates())) {
            return Status::error(StatusCode::InvalidFormat, "Malformed OPTM section");
        }
    } else if (optm.status().code == StatusCode::ChecksumMismatch) {
        return optm.status();
    }

    net.syncDerivedWeights();
    return net;
}

Status saveNetworkToFile(const CpuNetwork& network,
                         const std::filesystem::path& path,
                         SaveFlags flags) {
    auto bytesRes = serializeNetwork(network, flags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Failed to open file for writing: " + path.string());
    }
    const auto& buf = bytesRes.value();
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Failed to write .cynnl payload: " + path.string());
    }
    return Status::success();
}

Result<CpuNetwork> loadNetworkFromFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Failed to open .cynnl file: " + path.string());
    }
    const std::streamsize size = ifs.tellg();
    if (size < 0) {
        return Status::error(StatusCode::IoError, "Failed to determine file size: " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    ifs.seekg(0, std::ios::beg);
    if (size > 0 && !ifs.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return Status::error(StatusCode::IoError, "Failed to read .cynnl file: " + path.string());
    }
    return deserializeNetwork(bytes);
}

} // namespace cynnl
