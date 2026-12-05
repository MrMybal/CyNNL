// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Image inputs and outputs of VkNetwork::recordInferImages (v0.4, handoff request 10).
//
//   mainImagesToBuffer (image_to_buffer.slang): up to 4 sampled images (any float-readable format: RGBA16F, RG16F, R32F,
//                        RGBA8 UNORM...) -> the FP32 sample-major input buffer of a network.
//                        Pixel (x, y) of the region is sample y * extent.x + x; channel c of image i
//                        goes to input dimension maps[i].firstDim + c, as texel[c] * scale[c] + offset[c].
//   mainBufferToImage (buffer_to_image.slang): FP32 sample-major outputs -> one storage image (written without a declared
//                        format: shaderStorageImageWriteWithoutFormat). Output firstOutput + c goes to
//                        channel c, as value * scale[c] + offset[c]; channels past channelCount get 0,
//                        alpha 1.
//
// The value arithmetic is texel * scale + offset in FP32; with scale 1 and offset 0 it is exact.

module image_to_buffer;

struct CynnlImageChannelMap {
    uint firstDim;
    uint channelCount;
    uint pad0;
    uint pad1;
    float4 scale;
    float4 offset;
};

struct CynnlImagesToBufferPC {
    uint2 origin;
    uint2 extent;
    uint inputDim;
    uint imageCount;
    uint pad0;
    uint pad1;
    CynnlImageChannelMap maps[4];
};

// ---------------------------------------------------------------------------------------------
// Images -> buffer
// ---------------------------------------------------------------------------------------------
[[vk::push_constant]] ConstantBuffer<CynnlImagesToBufferPC> pcIn;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gPackedInputs;
[[vk::binding(1, 0)]] Texture2D<float4> gImage0;
[[vk::binding(2, 0)]] Texture2D<float4> gImage1;
[[vk::binding(3, 0)]] Texture2D<float4> gImage2;
[[vk::binding(4, 0)]] Texture2D<float4> gImage3;

float4 loadImage(uint i, int3 p) {
    float4 v;
    if (i == 0u) {
        v = gImage0.Load(p);
    } else if (i == 1u) {
        v = gImage1.Load(p);
    } else if (i == 2u) {
        v = gImage2.Load(p);
    } else {
        v = gImage3.Load(p);
    }
    return v;
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainImagesToBuffer(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pcIn.extent.x || tid.y >= pcIn.extent.y) {
        return;
    }
    const uint s = tid.y * pcIn.extent.x + tid.x;
    const int3 p = int3(int(pcIn.origin.x + tid.x), int(pcIn.origin.y + tid.y), 0);
    const uint base = s * pcIn.inputDim;
    [ForceUnroll]
    for (uint i = 0u; i < 4u; ++i) {
        if (i < pcIn.imageCount) {
            const CynnlImageChannelMap m = pcIn.maps[i];
            const float4 v = loadImage(i, p);
            [ForceUnroll]
            for (uint c = 0u; c < 4u; ++c) {
                if (c < m.channelCount) {
                    gPackedInputs[base + m.firstDim + c] = v[c] * m.scale[c] + m.offset[c];
                }
            }
        }
    }
}

