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
public static const uint CYNNL_LOSS_L2          = 0u;
public static const uint CYNNL_LOSS_RELATIVE_L2 = 1u;
public static const uint CYNNL_LOSS_L1          = 2u;
public static const uint CYNNL_LOSS_RELATIVE_L1 = 3u;
public static const uint CYNNL_LOSS_HUBER       = 4u;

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

// INT8 symmetric quantization helpers for DP4a
public int cynnlQuantizeInt8(float val, float invScale) {
    return clamp(int(round(val * invScale)), -127, 127);
}

public uint cynnlPackInt8x4(int q0, int q1, int q2, int q3) {
    return (uint(q0 & 0xFF)) |
           (uint(q1 & 0xFF) << 8u) |
           (uint(q2 & 0xFF) << 16u) |
           (uint(q3 & 0xFF) << 24u);
}

// IEEE-754 binary16 load from packed uint16 stored in ByteAddressBuffer
public float cynnlLoadHalfAsFloat(ByteAddressBuffer buf, uint halfElemIdx) {
    uint word = buf.Load((halfElemIdx >> 1u) * 4u);
    uint h16 = ((halfElemIdx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
    return f16tof32(h16);
}

public float2 cynnlLoadHalf2AsFloat2(ByteAddressBuffer buf, uint alignedHalfIdx) {
    uint word = buf.Load(alignedHalfIdx * 2u);
    return float2(f16tof32(word & 0xFFFFu), f16tof32(word >> 16u));
}
