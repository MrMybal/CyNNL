// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/compute_kernel.hpp"

#include <algorithm>
#include <string>
#include <vector>
#include <utility>

namespace cynnl::vk {

namespace {

constexpr uint32_t kMaxKernelDescriptors = 32u;

// Binding i of a kernel: storage buffers, then sampled images, then storage images.
VkDescriptorType descriptorTypeAt(uint32_t i, uint32_t bufferCount, uint32_t sampledCount) noexcept {
    if (i < bufferCount) return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (i < bufferCount + sampledCount) return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
}

} // namespace

namespace {

uint32_t gMaxGroupsXOverride = 0u;

std::string vkErr(const char* what, VkResult r) {
    return std::string(what) + " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")";
}

} // namespace

void setMaxGroupCountXOverrideForTesting(uint32_t maxGroupsX) noexcept {
    gMaxGroupsXOverride = maxGroupsX;
}

uint32_t effectiveMaxGroupCountX(const DeviceLimits& limits) noexcept {
    const uint32_t dev = std::max(1u, limits.maxComputeWorkGroupCount[0]);
    return (gMaxGroupsXOverride != 0u) ? std::min(gMaxGroupsXOverride, dev) : dev;
}

std::array<uint32_t, 3> foldGroupCount(const DeviceLimits& limits, uint64_t groups, uint32_t z) {
    if (groups == 0u) {
        return {0u, 1u, std::max(z, 1u)};
    }
    const uint64_t maxX = effectiveMaxGroupCountX(limits);
    const uint64_t x = std::min<uint64_t>(groups, maxX);
    const uint64_t y = (groups + x - 1u) / x;
    // y beyond maxComputeWorkGroupCount[1] would need > 2^47 threads: clamp defensively.
    const uint64_t maxY = std::max(1u, limits.maxComputeWorkGroupCount[1]);
    return {static_cast<uint32_t>(x), static_cast<uint32_t>(std::min(y, maxY)), std::max(z, 1u)};
}

void dispatchLinear(const VkContext& ctx, VkCommandBuffer cmd, uint64_t groups, uint32_t z) {
    const auto g = foldGroupCount(ctx.limits(), groups, z);
    if (g[0] == 0u) return;
    ctx.table().vkCmdDispatch(cmd, g[0], g[1], g[2]);
}

// =============================================================================================
// DescriptorArena
// =============================================================================================
DescriptorArena::~DescriptorArena() {
    destroy();
}

DescriptorArena::DescriptorArena(DescriptorArena&& other) noexcept
    : ctx_(std::move(other.ctx_)), desc_(other.desc_), slots_(std::move(other.slots_)),
      current_(other.current_), explicitFrames_(other.explicitFrames_) {
    other.ctx_ = VkContext{};
    other.slots_.clear();
}

DescriptorArena& DescriptorArena::operator=(DescriptorArena&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = std::move(other.ctx_);
        desc_ = other.desc_;
        slots_ = std::move(other.slots_);
        current_ = other.current_;
        explicitFrames_ = other.explicitFrames_;
        other.ctx_ = VkContext{};
        other.slots_.clear();
    }
    return *this;
}

void DescriptorArena::destroy() noexcept {
    if (ctx_.valid()) {
        for (auto& s : slots_) {
            for (VkDescriptorPool p : s.pools) {
                ctx_.table().vkDestroyDescriptorPool(ctx_.device(), p, ctx_.allocationCallbacks());
            }
        }
    }
    slots_.clear();
    ctx_ = VkContext{};
}

Result<DescriptorArena> DescriptorArena::create(const VkContext& ctx, const DescriptorArenaDesc& desc) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "DescriptorArena: invalid VkContext");
    }
    DescriptorArena a;
    a.ctx_ = ctx;
    a.desc_ = desc;
    a.desc_.frameSlots = std::max(1u, desc.frameSlots);
    a.desc_.setsPerPool = std::max(1u, desc.setsPerPool);
    a.desc_.maxBuffersPerSet = std::max(1u, desc.maxBuffersPerSet);
    a.desc_.implicitRotateSets = std::max(a.desc_.setsPerPool, desc.implicitRotateSets);
    a.slots_.resize(a.desc_.frameSlots);
    return a;
}

Result<VkDescriptorPool> DescriptorArena::newPool() {
    std::array<VkDescriptorPoolSize, 3> ps{};
    uint32_t sizeCount = 0;
    ps[sizeCount++] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, desc_.setsPerPool * std::max(1u, desc_.maxBuffersPerSet)};
    if (desc_.maxImagesPerSet > 0u) {
        ps[sizeCount++] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, desc_.setsPerPool * desc_.maxImagesPerSet};
        ps[sizeCount++] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, desc_.setsPerPool * desc_.maxImagesPerSet};
    }
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = desc_.setsPerPool;
    ci.poolSizeCount = sizeCount;
    ci.pPoolSizes = ps.data();
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (const VkResult r = ctx_.table().vkCreateDescriptorPool(ctx_.device(), &ci, ctx_.allocationCallbacks(), &pool); r != VK_SUCCESS) {
        return Status::deviceError(r, vkErr("vkCreateDescriptorPool", r));
    }
    return pool;
}

void DescriptorArena::resetSlot(Slot& slot) noexcept {
    for (VkDescriptorPool p : slot.pools) {
        ctx_.table().vkResetDescriptorPool(ctx_.device(), p, 0);
    }
    slot.activePool = 0;
    slot.setsAllocated = 0;
}

void DescriptorArena::beginFrame(uint32_t slot) noexcept {
    if (!ctx_.valid() || slots_.empty()) return;
    explicitFrames_ = true;
    current_ = slot % static_cast<uint32_t>(slots_.size());
    resetSlot(slots_[current_]);
}

Result<VkDescriptorSet> DescriptorArena::allocate(VkDescriptorSetLayout layout) {
    if (!ctx_.valid()) {
        return Status::error(StatusCode::InvalidArgument, "DescriptorArena not initialized");
    }
    if (!explicitFrames_ && slots_[current_].setsAllocated >= desc_.implicitRotateSets) {
        current_ = (current_ + 1u) % static_cast<uint32_t>(slots_.size());
        resetSlot(slots_[current_]);
    }
    Slot& s = slots_[current_];
    for (;;) {
        if (s.activePool >= s.pools.size()) {
            auto p = newPool();
            if (!p.ok()) return p.status();
            s.pools.push_back(p.value());
        }
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = s.pools[s.activePool];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        const VkResult r = ctx_.table().vkAllocateDescriptorSets(ctx_.device(), &ai, &set);
        if (r == VK_SUCCESS) {
            ++s.setsAllocated;
            return set;
        }
        if (r == VK_ERROR_OUT_OF_POOL_MEMORY || r == VK_ERROR_FRAGMENTED_POOL) {
            ++s.activePool;
            continue;
        }
        return Status::deviceError(r, vkErr("vkAllocateDescriptorSets", r));
    }
}

// =============================================================================================
// ComputeKernel
// =============================================================================================
ComputeKernel::~ComputeKernel() {
    destroy();
}

ComputeKernel::ComputeKernel(ComputeKernel&& other) noexcept {
    *this = std::move(other);
}

ComputeKernel& ComputeKernel::operator=(ComputeKernel&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_ = std::move(other.ctx_);
        pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
        layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
        setLayout_ = std::exchange(other.setLayout_, VK_NULL_HANDLE);
        bufferCount_ = other.bufferCount_;
        sampledCount_ = other.sampledCount_;
        storageImageCount_ = other.storageImageCount_;
        pcBytes_ = other.pcBytes_;
        pushDescriptors_ = other.pushDescriptors_;
        staticPools_ = std::move(other.staticPools_);
        staticPoolUsed_ = other.staticPoolUsed_;
        staticSets_ = std::move(other.staticSets_);
        other.ctx_ = VkContext{};
        other.staticPools_.clear();
        other.staticSets_.clear();
    }
    return *this;
}

void ComputeKernel::destroy() noexcept {
    if (ctx_.valid()) {
        const auto& tbl = ctx_.table();
        const VkDevice dev = ctx_.device();
        for (VkDescriptorPool p : staticPools_) tbl.vkDestroyDescriptorPool(dev, p, ctx_.allocationCallbacks());
        if (pipeline_ != VK_NULL_HANDLE) tbl.vkDestroyPipeline(dev, pipeline_, ctx_.allocationCallbacks());
        if (layout_ != VK_NULL_HANDLE) tbl.vkDestroyPipelineLayout(dev, layout_, ctx_.allocationCallbacks());
        if (setLayout_ != VK_NULL_HANDLE) tbl.vkDestroyDescriptorSetLayout(dev, setLayout_, ctx_.allocationCallbacks());
    }
    staticPools_.clear();
    staticSets_.clear();
    staticPoolUsed_ = 0;
    pipeline_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    setLayout_ = VK_NULL_HANDLE;
    ctx_ = VkContext{};
}

Result<ComputeKernel> ComputeKernel::create(const VkContext& ctx, const ComputeKernelDesc& desc) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "ComputeKernel: invalid VkContext");
    }
    if (desc.spirv.empty()) {
        return Status::error(StatusCode::InvalidArgument, "ComputeKernel: empty SPIR-V");
    }
    const auto& caps = ctx.capabilities();
    if (desc.pushConstantBytes > caps.limits.maxPushConstantsSize) {
        return Status::error(StatusCode::Unsupported, "ComputeKernel: push constants exceed maxPushConstantsSize");
    }
    if (desc.storageBufferCount > caps.limits.maxPerStageDescriptorStorageBuffers) {
        return Status::error(StatusCode::Unsupported,
                             "ComputeKernel: storage buffer count exceeds maxPerStageDescriptorStorageBuffers");
    }
    const uint32_t descriptorCount = desc.storageBufferCount + desc.sampledImageCount + desc.storageImageCount;
    if (descriptorCount > kMaxKernelDescriptors) {
        return Status::error(StatusCode::Unsupported, "ComputeKernel: more than 32 buffers and images");
    }

    const auto& tbl = ctx.table();
    ComputeKernel k;
    k.ctx_ = ctx;
    k.bufferCount_ = desc.storageBufferCount;
    k.sampledCount_ = desc.sampledImageCount;
    k.storageImageCount_ = desc.storageImageCount;
    k.pcBytes_ = desc.pushConstantBytes;
    k.pushDescriptors_ = desc.allowPushDescriptors && caps.supportsPushDescriptor &&
                         descriptorCount <= caps.limits.maxPushDescriptors;

    std::vector<VkDescriptorSetLayoutBinding> bindings(descriptorCount);
    for (uint32_t i = 0; i < descriptorCount; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = descriptorTypeAt(i, desc.storageBufferCount, desc.sampledImageCount);
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = k.pushDescriptors_
        ? static_cast<VkDescriptorSetLayoutCreateFlags>(VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR)
        : VkDescriptorSetLayoutCreateFlags{0};
    dslci.bindingCount = descriptorCount;
    dslci.pBindings = bindings.empty() ? nullptr : bindings.data();
    if (const VkResult r = tbl.vkCreateDescriptorSetLayout(ctx.device(), &dslci, ctx.allocationCallbacks(), &k.setLayout_); r != VK_SUCCESS) {
        return Status::deviceError(r, vkErr("vkCreateDescriptorSetLayout", r));
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, desc.pushConstantBytes};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &k.setLayout_;
    plci.pushConstantRangeCount = (desc.pushConstantBytes > 0u) ? 1u : 0u;
    plci.pPushConstantRanges = (desc.pushConstantBytes > 0u) ? &pcr : nullptr;
    if (const VkResult r = tbl.vkCreatePipelineLayout(ctx.device(), &plci, ctx.allocationCallbacks(), &k.layout_); r != VK_SUCCESS) {
        return Status::deviceError(r, vkErr("vkCreatePipelineLayout", r));
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = desc.spirv.size() * sizeof(uint32_t);
    smci.pCode = desc.spirv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (const VkResult r = tbl.vkCreateShaderModule(ctx.device(), &smci, ctx.allocationCallbacks(), &mod); r != VK_SUCCESS) {
        return Status::deviceError(r, vkErr("vkCreateShaderModule", r));
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgReq{};
    sgReq.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sgReq.requiredSubgroupSize = desc.requiredSubgroupSize;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = desc.entryPoint;
    if (desc.requiredSubgroupSize > 0u && caps.supportsSubgroupSizeControl &&
        desc.requiredSubgroupSize >= caps.minSubgroupSize && desc.requiredSubgroupSize <= caps.maxSubgroupSize) {
        stage.pNext = &sgReq;
    }
    if (desc.requireFullSubgroups && caps.supportsComputeFullSubgroups) {
        stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    std::vector<VkSpecializationMapEntry> specEntries(desc.specializationConstants.size());
    for (uint32_t i = 0; i < specEntries.size(); ++i) {
        specEntries[i] = VkSpecializationMapEntry{i, i * static_cast<uint32_t>(sizeof(uint32_t)), sizeof(uint32_t)};
    }
    VkSpecializationInfo specInfo{};
    if (!specEntries.empty()) {
        specInfo.mapEntryCount = static_cast<uint32_t>(specEntries.size());
        specInfo.pMapEntries = specEntries.data();
        specInfo.dataSize = desc.specializationConstants.size_bytes();
        specInfo.pData = desc.specializationConstants.data();
        stage.pSpecializationInfo = &specInfo;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = stage;
    cpci.layout = k.layout_;
    const VkPipelineCache cache = (desc.pipelineCache != VK_NULL_HANDLE) ? desc.pipelineCache : ctx.pipelineCache();
    const VkResult pr = tbl.vkCreateComputePipelines(ctx.device(), cache, 1, &cpci, ctx.allocationCallbacks(), &k.pipeline_);
    tbl.vkDestroyShaderModule(ctx.device(), mod, ctx.allocationCallbacks());
    if (pr != VK_SUCCESS) {
        k.pipeline_ = VK_NULL_HANDLE;
        return Status::deviceError(pr,
                             vkErr((std::string("vkCreateComputePipelines(") + desc.entryPoint + ")").c_str(), pr));
    }
    return k;
}

Status ComputeKernel::bind(VkCommandBuffer cmd, std::span<const BufferSlice> buffers,
                           const void* pushConstants, uint32_t pushConstantBytes,
                           DescriptorArena* arena, BindingHint hint) {
    return bind(cmd, buffers, std::span<const ImageBinding>{}, pushConstants, pushConstantBytes, arena, hint);
}

Status ComputeKernel::bind(VkCommandBuffer cmd, std::span<const BufferSlice> buffers,
                           std::span<const ImageBinding> images,
                           const void* pushConstants, uint32_t pushConstantBytes,
                           DescriptorArena* arena, BindingHint hint) {
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "ComputeKernel::bind on an invalid kernel");
    }
    if (buffers.size() != bufferCount_) {
        return Status::error(StatusCode::InvalidArgument, "ComputeKernel::bind: wrong number of buffers");
    }
    const uint32_t imageCount = sampledCount_ + storageImageCount_;
    if (images.size() != imageCount) {
        return Status::error(StatusCode::InvalidArgument, "ComputeKernel::bind: wrong number of images");
    }
    if (pushConstantBytes > pcBytes_) {
        return Status::error(StatusCode::InvalidArgument, "ComputeKernel::bind: push constants too large");
    }
    const auto& tbl = ctx_.table();
    const uint32_t count = bufferCount_ + imageCount;

    std::array<VkDescriptorBufferInfo, kMaxKernelDescriptors> infos{};
    std::array<VkDescriptorImageInfo, kMaxKernelDescriptors> imageInfos{};
    std::array<VkWriteDescriptorSet, kMaxKernelDescriptors> writes{};
    for (uint32_t i = 0; i < count; ++i) {
        writes[i] = VkWriteDescriptorSet{};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = descriptorTypeAt(i, bufferCount_, sampledCount_);
        if (i < bufferCount_) {
            if (!buffers[i].valid()) {
                return Status::error(StatusCode::InvalidArgument,
                                     "ComputeKernel::bind: null/empty buffer at binding " + std::to_string(i));
            }
            infos[i] = {buffers[i].buffer, buffers[i].offset, buffers[i].size};
            writes[i].pBufferInfo = &infos[i];
        } else {
            const ImageBinding& img = images[i - bufferCount_];
            if (img.view == VK_NULL_HANDLE) {
                return Status::error(StatusCode::InvalidArgument,
                                     "ComputeKernel::bind: null image view at binding " + std::to_string(i));
            }
            imageInfos[i] = {VK_NULL_HANDLE, img.view, img.layout};
            writes[i].pImageInfo = &imageInfos[i];
        }
    }

    tbl.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);

    if (pushDescriptors_) {
        if (count > 0u) {
            tbl.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, count, writes.data());
        }
    } else if (count > 0u) {
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (hint == BindingHint::Static) {
            std::vector<uint64_t> key;
            key.reserve(count * 3u);
            for (uint32_t i = 0; i < bufferCount_; ++i) {
                key.push_back(reinterpret_cast<uint64_t>(buffers[i].buffer));
                key.push_back(buffers[i].offset);
                key.push_back(buffers[i].size);
            }
            for (const ImageBinding& img : images) {
                key.push_back(reinterpret_cast<uint64_t>(img.view));
                key.push_back(static_cast<uint64_t>(img.layout));
                key.push_back(0u);
            }
            if (auto it = staticSets_.find(key); it != staticSets_.end()) {
                set = it->second;
            } else {
                constexpr uint32_t kStaticSetsPerPool = 32u;
                for (;;) {
                    if (staticPools_.empty() || staticPoolUsed_ >= kStaticSetsPerPool) {
                        std::array<VkDescriptorPoolSize, 3> ps{};
                        uint32_t sizeCount = 0;
                        if (bufferCount_ > 0u) ps[sizeCount++] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kStaticSetsPerPool * bufferCount_};
                        if (sampledCount_ > 0u) ps[sizeCount++] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kStaticSetsPerPool * sampledCount_};
                        if (storageImageCount_ > 0u) ps[sizeCount++] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kStaticSetsPerPool * storageImageCount_};
                        VkDescriptorPoolCreateInfo ci{};
                        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                        ci.maxSets = kStaticSetsPerPool;
                        ci.poolSizeCount = sizeCount;
                        ci.pPoolSizes = ps.data();
                        VkDescriptorPool pool = VK_NULL_HANDLE;
                        if (const VkResult r = tbl.vkCreateDescriptorPool(ctx_.device(), &ci, ctx_.allocationCallbacks(), &pool); r != VK_SUCCESS) {
                            return Status::deviceError(r, vkErr("vkCreateDescriptorPool", r));
                        }
                        staticPools_.push_back(pool);
                        staticPoolUsed_ = 0;
                    }
                    VkDescriptorSetAllocateInfo ai{};
                    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                    ai.descriptorPool = staticPools_.back();
                    ai.descriptorSetCount = 1;
                    ai.pSetLayouts = &setLayout_;
                    const VkResult r = tbl.vkAllocateDescriptorSets(ctx_.device(), &ai, &set);
                    if (r == VK_SUCCESS) {
                        ++staticPoolUsed_;
                        break;
                    }
                    if (r == VK_ERROR_OUT_OF_POOL_MEMORY || r == VK_ERROR_FRAGMENTED_POOL) {
                        staticPoolUsed_ = kStaticSetsPerPool;
                        continue;
                    }
                    return Status::deviceError(r, vkErr("vkAllocateDescriptorSets", r));
                }
                for (uint32_t i = 0; i < count; ++i) writes[i].dstSet = set;
                tbl.vkUpdateDescriptorSets(ctx_.device(), count, writes.data(), 0, nullptr);
                staticSets_.emplace(std::move(key), set);
            }
        } else {
            if (arena == nullptr) {
                return Status::error(StatusCode::InvalidArgument,
                                     "ComputeKernel::bind: a DescriptorArena is required without push descriptors");
            }
            auto setRes = arena->allocate(setLayout_);
            if (!setRes.ok()) return setRes.status();
            set = setRes.value();
            for (uint32_t i = 0; i < count; ++i) writes[i].dstSet = set;
            tbl.vkUpdateDescriptorSets(ctx_.device(), count, writes.data(), 0, nullptr);
        }
        tbl.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    }

    if (pushConstantBytes > 0u && pushConstants != nullptr) {
        tbl.vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstantBytes, pushConstants);
    }
    return Status::success();
}

void ComputeKernel::dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) const noexcept {
    if (x == 0u || y == 0u || z == 0u) return;
    ctx_.table().vkCmdDispatch(cmd, x, y, z);
}

void ComputeKernel::dispatchLinear(VkCommandBuffer cmd, uint64_t groups, uint32_t z) const noexcept {
    cynnl::vk::dispatchLinear(ctx_, cmd, groups, z);
}

} // namespace cynnl::vk
