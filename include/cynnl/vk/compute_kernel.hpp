// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Public compute utilities (v0.3), used by VkNetwork itself and available to host code:
//   - ComputeKernel: SPIR-V -> "N storage buffers + S bytes of push constants" pipeline, bound with
//     VK_KHR_push_descriptor when enabled, otherwise through a static-set cache (bindings that never
//     change) or a DescriptorArena (per-frame transient sets).
//   - DescriptorArena: per-frame-slot descriptor pools, reset by beginFrame(slot).
//   - foldGroupCount()/dispatchLinear(): dispatch more than maxComputeWorkGroupCount[0] groups by
//     folding into (x, y); shaders recover the index with cynnlLinearGroupIndex().

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace cynnl::vk {

struct DescriptorArenaDesc {
    uint32_t frameSlots = 3;           // frames in flight the host cycles through with beginFrame()
    uint32_t setsPerPool = 256;        // pool growth granularity
    uint32_t maxBuffersPerSet = 16;    // storage buffers per set (pool sizing)
    uint32_t maxImagesPerSet = 8;      // v0.4: sampled + storage images per set (pool sizing)
    // Without explicit beginFrame() calls (0.2-style usage) the arena rotates to the next slot after
    // this many sets and recycles it: safe only if fewer sets than frameSlots * this are in flight.
    uint32_t implicitRotateSets = 4096;
};

class DescriptorArena {
public:
    DescriptorArena() = default;
    ~DescriptorArena();
    DescriptorArena(const DescriptorArena&) = delete;
    DescriptorArena& operator=(const DescriptorArena&) = delete;
    DescriptorArena(DescriptorArena&& other) noexcept;
    DescriptorArena& operator=(DescriptorArena&& other) noexcept;

    static Result<DescriptorArena> create(const VkContext& ctx, const DescriptorArenaDesc& desc = {});

    // The host guarantees that every command buffer recorded while `slot` was current has completed.
    // Resets that slot's pools and makes it current.
    void beginFrame(uint32_t slot) noexcept;
    [[nodiscard]] uint32_t currentSlot() const noexcept { return current_; }
    [[nodiscard]] uint32_t frameSlotCount() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    [[nodiscard]] bool usesExplicitFrames() const noexcept { return explicitFrames_; }
    [[nodiscard]] bool valid() const noexcept { return ctx_.valid(); }

    Result<VkDescriptorSet> allocate(VkDescriptorSetLayout layout);
    void destroy() noexcept;

private:
    struct Slot {
        std::vector<VkDescriptorPool> pools;
        uint32_t activePool = 0;
        uint32_t setsAllocated = 0;
    };
    Result<VkDescriptorPool> newPool();
    void resetSlot(Slot& slot) noexcept;

    VkContext ctx_{};
    DescriptorArenaDesc desc_{};
    std::vector<Slot> slots_;
    uint32_t current_ = 0;
    bool explicitFrames_ = false;
};

struct ComputeKernelDesc {
    std::span<const uint32_t> spirv;
    const char* entryPoint = "main";
    uint32_t storageBufferCount = 0;    // bindings 0..N-1 of set 0, all VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    // v0.4: images after the buffers: bindings N..N+S-1 are VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE (read
    // with Load / texelFetch, no sampler), N+S..N+S+T-1 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE.
    uint32_t sampledImageCount = 0;
    uint32_t storageImageCount = 0;
    uint32_t pushConstantBytes = 0;
    uint32_t requiredSubgroupSize = 0;  // 0 = driver choice; honoured only with subgroupSizeControl
    bool requireFullSubgroups = false;  // honoured only with computeFullSubgroups
    bool allowPushDescriptors = true;
    // 32-bit specialization constants: element i sets the constant declared with constant_id i
    // ([vk::constant_id(i)] in Slang). Empty = no specialization.
    std::span<const uint32_t> specializationConstants{};
    VkPipelineCache pipelineCache = VK_NULL_HANDLE; // VK_NULL_HANDLE = ExternalVkContext::pipelineCache
};

// v0.4: one image binding of ComputeKernel::bind (sampled images first, then storage images).
struct ImageBinding {
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL; // layout the image is in when the dispatch runs
};

enum class BindingHint : uint32_t {
    Transient = 0, // buffers may change every call: push descriptors or DescriptorArena
    Static = 1     // same buffers every call (internal weights/metadata): cached set, never rewritten
};

class ComputeKernel {
public:
    ComputeKernel() = default;
    ~ComputeKernel();
    ComputeKernel(const ComputeKernel&) = delete;
    ComputeKernel& operator=(const ComputeKernel&) = delete;
    ComputeKernel(ComputeKernel&& other) noexcept;
    ComputeKernel& operator=(ComputeKernel&& other) noexcept;

    static Result<ComputeKernel> create(const VkContext& ctx, const ComputeKernelDesc& desc);

    [[nodiscard]] bool valid() const noexcept { return pipeline_ != VK_NULL_HANDLE; }
    [[nodiscard]] VkPipeline pipeline() const noexcept { return pipeline_; }
    [[nodiscard]] VkPipelineLayout pipelineLayout() const noexcept { return layout_; }
    [[nodiscard]] VkDescriptorSetLayout setLayout() const noexcept { return setLayout_; }
    [[nodiscard]] bool usesPushDescriptors() const noexcept { return pushDescriptors_; }
    [[nodiscard]] uint32_t storageBufferCount() const noexcept { return bufferCount_; }

    // Binds pipeline, the storage buffers (exactly storageBufferCount slices) and push constants.
    // `arena` is required only when push descriptors are unavailable and hint == Transient.
    Status bind(VkCommandBuffer cmd, std::span<const BufferSlice> buffers,
                const void* pushConstants, uint32_t pushConstantBytes,
                DescriptorArena* arena, BindingHint hint = BindingHint::Transient);

    // v0.4: same, with the images of the kernel (exactly sampledImageCount + storageImageCount,
    // sampled images first).
    Status bind(VkCommandBuffer cmd, std::span<const BufferSlice> buffers, std::span<const ImageBinding> images,
                const void* pushConstants, uint32_t pushConstantBytes,
                DescriptorArena* arena, BindingHint hint = BindingHint::Transient);

    void dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y = 1, uint32_t z = 1) const noexcept;
    // `groups` 1D workgroups folded into (x, y) (+ z as-is); see cynnlLinearGroupIndex().
    void dispatchLinear(VkCommandBuffer cmd, uint64_t groups, uint32_t z = 1) const noexcept;

    void destroy() noexcept;

private:
    VkContext ctx_{};
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    uint32_t bufferCount_ = 0;
    uint32_t sampledCount_ = 0;
    uint32_t storageImageCount_ = 0;
    uint32_t pcBytes_ = 0;
    bool pushDescriptors_ = false;

    // Static-binding cache (sets are written once and never updated again).
    std::vector<VkDescriptorPool> staticPools_;
    uint32_t staticPoolUsed_ = 0;
    std::map<std::vector<uint64_t>, VkDescriptorSet> staticSets_;
};

// Folds a 1D workgroup count into (x, y, z) within the device limits. Returns {0,1,1} for 0.
[[nodiscard]] std::array<uint32_t, 3> foldGroupCount(const DeviceLimits& limits, uint64_t groups, uint32_t z = 1);
void dispatchLinear(const VkContext& ctx, VkCommandBuffer cmd, uint64_t groups, uint32_t z = 1);

// Test hook: when non-zero, overrides maxComputeWorkGroupCount[0] for foldGroupCount() and the
// indirect builder so folding can be exercised on GPUs with a 2^31-1 limit. Not thread-safe.
void setMaxGroupCountXOverrideForTesting(uint32_t maxGroupsX) noexcept;
[[nodiscard]] uint32_t effectiveMaxGroupCountX(const DeviceLimits& limits) noexcept;

} // namespace cynnl::vk
