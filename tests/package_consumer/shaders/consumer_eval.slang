// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT
//
// Package consumer smoke shader: imports CyNNL's public modules and a local module.

import cynnl;
import consumer_helpers;

[[vk::binding(0, 0)]] StructuredBuffer<float> gIn;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gOut;

[shader("compute")]
[numthreads(64, 1, 1)]
void mainConsumerEval(uint3 tid : SV_DispatchThreadID) {
    CynnlActivationParams ap;
    ap.leakyAlpha = 0.01;
    ap.softplusBeta = 1.0;
    ap.safeExpMaxLog = 15.0;
    gOut[tid.x] = consumerScale(cynnlActivateForward(CYNNL_ACT_SILU, gIn[tid.x], ap));
}
