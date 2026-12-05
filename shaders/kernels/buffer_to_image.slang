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

module buffer_to_image;

struct CynnlBufferToImagePC {
    uint2 origin;
    uint2 extent;
    uint outputDim;
    uint firstOutput;
    uint channelCount;
    uint pad0;
    float4 scale;
    float4 offset;
};

// ---------------------------------------------------------------------------------------------
// Buffer -> image
// ---------------------------------------------------------------------------------------------
[[vk::push_constant]] ConstantBuffer<CynnlBufferToImagePC> pcOut;

[[vk::binding(0, 0)]] StructuredBuffer<float> gNetworkOutputs;
[[vk::binding(1, 0)]] WTexture2D<float4> gOutputImage;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainBufferToImage(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pcOut.extent.x || tid.y >= pcOut.extent.y) {
        return;
    }
    const uint s = tid.y * pcOut.extent.x + tid.x;
    const uint base = s * pcOut.outputDim + pcOut.firstOutput;
    float4 v = float4(0.0, 0.0, 0.0, 1.0);
    [ForceUnroll]
    for (uint c = 0u; c < 4u; ++c) {
        if (c < pcOut.channelCount) {
            v[c] = gNetworkOutputs[base + c] * pcOut.scale[c] + pcOut.offset[c];
        }
    }
    gOutputImage.Store(uint2(pcOut.origin.x + tid.x, pcOut.origin.y + tid.y), v);
}
