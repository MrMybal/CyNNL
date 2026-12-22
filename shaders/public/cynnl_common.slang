// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

module cynnl_common;

public static const uint CYNNL_MAX_HIDDEN = 128u;
public static const uint CYNNL_MAX_LAYERS = 7u; // up to 6 hidden + 1 output

// Activation IDs (match cynnl::Activation enum)
public static const uint CYNNL_ACT_NONE       = 0u;
public static const uint CYNNL_ACT_RELU       = 1u;
public static const uint CYNNL_ACT_LEAKY_RELU = 2u;
public static const uint CYNNL_ACT_HARD_SWISH = 3u;
public static const uint CYNNL_ACT_SILU       = 4u;
public static const uint CYNNL_ACT_SIGMOID    = 5u;
public static const uint CYNNL_ACT_SOFTPLUS   = 6u;
public static const uint CYNNL_ACT_SAFE_EXP   = 7u;

// Loss IDs (match cynnl::LossType enum)
// Non-finite encoding inputs (NaN, +-Inf) become 0 before any arithmetic (cynnl::sanitizeInput).
public float cynnlSanitizeInput(float x) {
    return isfinite(x) ? x : 0.0;
}

// Inputs of the encodings that multiply them, bounded so that no product overflows
// (cynnl::triangleWaveInput: 2^24, from which every float is an integer; cynnl::sphericalHarmonicsInput:
// 2^40, only without normalization).
public float cynnlTriangleWaveInput(float x) {
    return clamp(cynnlSanitizeInput(x), -16777216.0, 16777216.0);
}
public float3 cynnlSphericalHarmonicsInput(float3 v) {
    return clamp(v, -1099511627776.0, 1099511627776.0);
}

// Grid2D (cynnl::gridCoordinate, cynnl::gridNextVertex): position in [0, 1], and the vertex after vertex
// i of N cells. gridFlags: CynnlEncodingSliceDesc::gridFlags.
public static const uint CYNNL_GRID_FLAG_PERIODIC = 1u;
public float cynnlGridCoord(float x, uint gridFlags) {
    x = cynnlSanitizeInput(x);
    return (gridFlags & CYNNL_GRID_FLAG_PERIODIC) != 0u ? x - floor(x) : clamp(x, 0.0, 1.0);
}
public uint cynnlGridNext(uint i, uint N, uint gridFlags) {
    return ((gridFlags & CYNNL_GRID_FLAG_PERIODIC) != 0u && i + 1u == N) ? 0u : i + 1u;
}

// Frequency encoding, exact argument reduction (cynnl::frequencyReduceTurns): for octave k,
// t = x * 2^(k-1), r = |t| < 2^24 ? t - floor(t) : 0, phase = CYNNL_FREQ_TWO_PI * r.
public static const float CYNNL_FREQ_TWO_PI = 6.28318530717958647692;
public float cynnlFrequencyReduceTurns(float t) {
    return (abs(t) < 16777216.0) ? (t - floor(t)) : 0.0;
}

public static const uint CYNNL_LOSS_L2          = 0u;
public static const uint CYNNL_LOSS_RELATIVE_L2 = 1u;
public static const uint CYNNL_LOSS_L1          = 2u;
public static const uint CYNNL_LOSS_RELATIVE_L1 = 3u;
public static const uint CYNNL_LOSS_HUBER       = 4u;
// Split train API (v0.3): the targets binding carries dL/dOutput supplied by the host, already
// normalised by the host's own loss; it is multiplied by gradScale and the train-state loss scale.
public static const uint CYNNL_LOSS_EXTERNAL    = 5u;

// Encoding IDs (match cynnl::EncodingType enum)
public static const uint CYNNL_ENC_IDENTITY            = 0u;
public static const uint CYNNL_ENC_FREQUENCY           = 1u;
public static const uint CYNNL_ENC_TRIANGLE_WAVE       = 2u;
public static const uint CYNNL_ENC_ONE_BLOB            = 3u;
public static const uint CYNNL_ENC_SPHERICAL_HARMONICS = 4u;
public static const uint CYNNL_ENC_GRID_2D             = 5u;
public static const uint CYNNL_ENC_HASH_GRID_3D        = 6u;
public static const uint CYNNL_ENC_COMPOSITE           = 7u;

public static const float CYNNL_PI = 3.14159265358979323846;

// Per-network GPU train state (v0.3): uint32 words, 256-byte stride per network, exposed by
// VkNetwork::trainStateBuffer(networkId). Float values are stored as raw bits (asfloat()).
public static const uint CYNNL_TRAIN_STATE_LOSS       = 0u; // loss of the last recorded step
public static const uint CYNNL_TRAIN_STATE_LOSS_SCALE = 1u; // scale the loss kernels apply
public static const uint CYNNL_TRAIN_STATE_GOOD_STEPS = 2u;
public static const uint CYNNL_TRAIN_STATE_MLP_STEP   = 3u;
public static const uint CYNNL_TRAIN_STATE_ENC_STEP   = 4u;
public static const uint CYNNL_TRAIN_STATE_NON_FINITE = 5u;
public static const uint CYNNL_TRAIN_STATE_ACTIVE     = 6u;
public static const uint CYNNL_TRAIN_STATE_INV_SCALE  = 7u;
public static const uint CYNNL_TRAIN_STATE_SAMPLES    = 8u;
public static const uint CYNNL_TRAIN_STATE_SKIPPED    = 9u;
public static const uint CYNNL_TRAIN_STATE_STRIDE_U32 = 64u;

public struct CynnlActivationParams {
    public float leakyAlpha;
    public float softplusBeta;
    public float safeExpMaxLog;
};

public float cynnlSigmoid(float x) {
    if (x >= 0.0) {
        float z = exp(-x);
        return 1.0 / (1.0 + z);
    }
    float z = exp(x);
    return z / (1.0 + z);
}

public float cynnlActivateForward(uint act, float x, CynnlActivationParams p) {
    switch (act) {
    case CYNNL_ACT_NONE:
        return x;
    case CYNNL_ACT_RELU:
        return max(x, 0.0);
    case CYNNL_ACT_LEAKY_RELU:
        return (x > 0.0) ? x : (p.leakyAlpha * x);
    case CYNNL_ACT_HARD_SWISH:
        if (x <= -3.0) return 0.0;
        if (x >= 3.0) return x;
        return x * (x + 3.0) * (1.0 / 6.0);
    case CYNNL_ACT_SILU:
        return x * cynnlSigmoid(x);
    case CYNNL_ACT_SIGMOID:
        return cynnlSigmoid(x);
    case CYNNL_ACT_SOFTPLUS: {
        float bx = p.softplusBeta * x;
        if (bx > 20.0) return x;
        if (bx < -20.0) return exp(bx) / p.softplusBeta;
        return log(1.0 + exp(bx)) / p.softplusBeta;
    }
    case CYNNL_ACT_SAFE_EXP:
        return exp(clamp(x, -10.0, p.safeExpMaxLog));
    default:
        return x;
    }
}

public float cynnlActivateBackward(uint act, float preAct, float dOut, CynnlActivationParams p) {
    switch (act) {
    case CYNNL_ACT_NONE:
        return dOut;
    case CYNNL_ACT_RELU:
        return (preAct > 0.0) ? dOut : 0.0;
    case CYNNL_ACT_LEAKY_RELU:
        return (preAct > 0.0) ? dOut : (p.leakyAlpha * dOut);
    case CYNNL_ACT_HARD_SWISH:
        if (preAct <= -3.0) return 0.0;
        if (preAct >= 3.0) return dOut;
        return dOut * ((2.0 * preAct + 3.0) * (1.0 / 6.0));
    case CYNNL_ACT_SILU: {
        float s = cynnlSigmoid(preAct);
        return dOut * (s * (1.0 + preAct * (1.0 - s)));
    }
    case CYNNL_ACT_SIGMOID: {
        float s = cynnlSigmoid(preAct);
        return dOut * (s * (1.0 - s));
    }
    case CYNNL_ACT_SOFTPLUS:
        return dOut * cynnlSigmoid(p.softplusBeta * preAct);
    case CYNNL_ACT_SAFE_EXP:
        if (preAct <= -10.0 || preAct >= p.safeExpMaxLog) return 0.0;
        return dOut * exp(preAct);
    default:
        return dOut;
    }
}

// Spatial 3D prime hash (matches cynnl::hashGrid3DCoords on CPU)
public uint cynnlHashGrid3DCoords(uint x, uint y, uint z, uint tableMask) {
    return ((x * 1u) ^ (y * 2654435761u) ^ (z * 805459861u)) & tableMask;
}

// Universal Vulkan 1.3 float atomic add via CAS (works on NVIDIA, AMD, Intel, ARM, Lavapipe)
public void cynnlAtomicAddFloat(RWStructuredBuffer<uint> buf, uint idx, float delta) {
    if (delta == 0.0) return;
    uint expected = buf[idx];
    for (;;) {
        uint desired = asuint(asfloat(expected) + delta);
        uint prev = 0u;
        InterlockedCompareExchange(buf[idx], expected, desired, prev);
        if (prev == expected) {
            break;
        }
        expected = prev;
    }
}

// INT8 symmetric quantization helpers for DP4a.
// Rounding is half-away-from-zero, bit-identical to std::round on the CPU reference (SPIR-V
// Round leaves the .5 direction implementation-defined, so it is not used).
// Exact std::round: v - trunc(v) is exact, unlike floor(abs(v) + 0.5) which rounds 0.49999997 up.
public float cynnlRoundHalfAwayFromZero(float v) {
    float t = trunc(v);
    if (abs(v - t) >= 0.5) t += sign(v);
    return t;
}

// Same rule as cynnl::quantizeToInt8: NaN -> 0, round half away from zero, clamp to [-127, 127].
public int cynnlQuantizeInt8(float val, float invScale) {
    float v = val * invScale;
    if (isnan(v)) return 0;
    return int(clamp(cynnlRoundHalfAwayFromZero(v), -127.0, 127.0));
}

// Quantization-aware training, the reference scheme of cynnl/core/qat.hpp: symmetric INT8 with a
// dynamic scale per vector (weight row or per-sample layer input).
//   m = 0; for each x: m = cynnlMaxAbsAccumulate(m, x)   (NaN entries ignored, like std::max)
//   scale = cynnlInt8SymmetricScale(m); invScale = 1 / scale
//   fq(x) = cynnlFakeQuant(x, scale, invScale)
// Backward: straight-through estimator, d fq(x) / dx = 1 (cynnlFakeQuantBackward).
public float cynnlMaxAbsAccumulate(float m, float x) {
    float a = abs(x);
    return (m < a) ? a : m;
}

public float cynnlInt8SymmetricScale(float maxAbs) {
    return (maxAbs > 1e-8) ? (maxAbs / 127.0) : 1.0;
}

public float cynnlFakeQuant(float x, float scale, float invScale) {
    return float(cynnlQuantizeInt8(x, invScale)) * scale;
}

public float cynnlFakeQuantBackward(float dy) {
    return dy;
}

public uint cynnlPackInt8x4(int q0, int q1, int q2, int q3) {
    return (uint(q0 & 0xFF)) |
           (uint(q1 & 0xFF) << 8u) |
           (uint(q2 & 0xFF) << 16u) |
           (uint(q3 & 0xFF) << 24u);
}

// One layer of the CoopVec weight layout (mirrored by cynnl::vk::CoopLayerMeta, shader_types.hpp).
// Defined here since 0.4 (cynnl_coopvec re-exports it) so that modules without cooperative vectors
// can name it.
public struct CynnlCoopLayerMeta {
    public uint inDim;
    public uint outDim;
    public uint paddedIn;
    public uint paddedOut;
    public uint srcWeightOffset;
    public uint srcBiasOffset;
    public uint dstWeightHalfOff;
    public uint dstBiasHalfOff;
    public uint optWeightByteOff;
    public uint useBias;
    public uint activation;
    public uint pad0;
};

// ---------------------------------------------------------------------------------------------
// Where the evaluators read a network (v0.4). Every read-only network buffer parameter of the
// public modules is generic over one of these two interfaces, so a host passes either
//   - bound buffers: ByteAddressBuffer / RWByteAddressBuffer (ICynnlBytes) and
//     StructuredBuffer<T> / RWStructuredBuffer<T> (ICynnlArray<T>), as in 0.3; or
//   - device addresses (VK_KHR_buffer_device_address, e.g. Cyveyl's PathHookContext::hostData):
//     CynnlBytesAt and CynnlArrayAt<T>, built from GpuBuffer::deviceAddress() / BufferSlice::address.
// Addresses: CynnlBytesAt 4-byte aligned, CynnlArrayAt<T> aligned to T; the buffer must have been
// created with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT (VkNetworkCreateInfo::deviceAddressBuffers).
// Both forms compile to the same arithmetic.
// ---------------------------------------------------------------------------------------------
public interface ICynnlBytes {
    // The 32-bit word at byteOffset (a multiple of 4).
    public uint Load(uint byteOffset);
}

public interface ICynnlArray<T> {
    public __subscript(uint index) -> T { get; }
}

public extension ByteAddressBuffer : ICynnlBytes {}
public extension RWByteAddressBuffer : ICynnlBytes {}
public extension<T> StructuredBuffer<T> : ICynnlArray<T> {}
public extension<T> RWStructuredBuffer<T> : ICynnlArray<T> {}

// Bytes at a device address (read-only use).
public struct CynnlBytesAt : ICynnlBytes {
    public uint64_t address;
    public __init(uint64_t deviceAddress) { address = deviceAddress; }
    public uint Load(uint byteOffset) {
        return ((uint*)address)[byteOffset >> 2u];
    }
};

// An array of T at a device address (read-only use).
public struct CynnlArrayAt<T> : ICynnlArray<T> {
    public uint64_t address;
    public __init(uint64_t deviceAddress) { address = deviceAddress; }
    public __subscript(uint index) -> T {
        get { return ((T*)address)[index]; }
    }
};

// IEEE-754 binary16 load from packed uint16 stored in a byte buffer
public float cynnlLoadHalfAsFloat<TBytes : ICynnlBytes>(TBytes buf, uint halfElemIdx) {
    uint word = buf.Load((halfElemIdx >> 1u) * 4u);
    uint h16 = ((halfElemIdx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
    return f16tof32(h16);
}

// Loads two consecutive halves. Fast path when the index is even (one aligned 32-bit load);
// odd indices (e.g. parameter blocks written by 0.2 with an odd paramOffset) fall back to two
// scalar loads instead of an unaligned ByteAddressBuffer access.
public float2 cynnlLoadHalf2AsFloat2<TBytes : ICynnlBytes>(TBytes buf, uint halfIdx) {
    if ((halfIdx & 1u) != 0u) {
        return float2(cynnlLoadHalfAsFloat(buf, halfIdx), cynnlLoadHalfAsFloat(buf, halfIdx + 1u));
    }
    uint word = buf.Load(halfIdx * 2u);
    return float2(f16tof32(word & 0xFFFFu), f16tof32(word >> 16u));
}

// ---------------------------------------------------------------------------------------------
// Linear dispatch indexing (v0.3). Host-side cynnl::vk::dispatchLinear() folds a 1D group count
// that may exceed maxComputeWorkGroupCount[0] (65535 on many GPUs) into (x, y); Z stays free for a
// kernel-specific dimension (grid level, layer, ...). Groups past the real count must be rejected
// by the kernel's own bounds check (sample < count).
// ---------------------------------------------------------------------------------------------
public uint cynnlLinearGroupIndex(uint3 groupId) {
    uint3 n = WorkgroupCount();
    return groupId.y * n.x + groupId.x;
}

public uint cynnlLinearThreadIndex(uint3 groupId, uint3 groupThreadId, uint groupSize) {
    return cynnlLinearGroupIndex(groupId) * groupSize + groupThreadId.x;
}

// ---------------------------------------------------------------------------------------------
// Reservoir sampling (v0.3, I13): bit-exact ports of cynnl::pcgHash / cynnl::gatherIndex
// (include/cynnl/core/gather.hpp). The 64-bit seed is passed as (low, high) 32-bit words.
// ---------------------------------------------------------------------------------------------
public uint cynnlPcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// s = pcgHash(uint32(seed) ^ pcgHash(uint32(seed >> 32))): shared by every sample of one batch.
public uint cynnlGatherSeed(uint seedLo, uint seedHi) {
    return cynnlPcgHash(seedLo ^ cynnlPcgHash(seedHi));
}

// Pool index of batch sample i (0 when poolCount == 0); gatherSeed from cynnlGatherSeed().
public uint cynnlGatherIndexFromSeed(uint gatherSeed, uint i, uint poolCount) {
    return (poolCount == 0u) ? 0u : (cynnlPcgHash(i ^ gatherSeed) % poolCount);
}

public uint cynnlGatherIndex(uint seedLo, uint seedHi, uint i, uint poolCount) {
    return cynnlGatherIndexFromSeed(cynnlGatherSeed(seedLo, seedHi), i, poolCount);
}
