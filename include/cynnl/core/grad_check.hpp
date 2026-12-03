// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/encoding.hpp"
#include "cynnl/core/loss.hpp"
#include "cynnl/core/mlp.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace cynnl {

// An entry fails when |analytical - numerical| > absTol + relTol * max(|analytical|, |numerical|)
// (central finite differences with step eps).
struct GradCheckOptions {
    float eps = 1e-3f;
    double absTol = 2e-3;
    double relTol = 2e-2;
    uint32_t maxIndicesToCheck = 256; // Cap for huge hash grids (samples uniformly + deterministic); 0 checks nothing
    uint64_t seed = 1337;
};

// passed is false when any entry failed OR when nothing was checked (checkedCount == 0,
// e.g. maxIndicesToCheck == 0 or encoding parameters requested on a parameter-free encoding);
// detail then starts with "nothing checked".
struct GradCheckReport {
    bool passed = false;
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    uint64_t worstIndex = 0;
    double worstAnalytical = 0.0;
    double worstNumerical = 0.0;
    uint64_t checkedCount = 0;
    std::string detail;
};

[[nodiscard]] GradCheckReport checkActivationGradient(
    Activation act, std::span<const float> testPoints,
    float leakyAlpha = 0.01f, float softplusBeta = 1.0f, float safeExpMaxLog = 10.0f,
    const GradCheckOptions& opt = {});

[[nodiscard]] GradCheckReport checkLossGradient(
    const LossParams& lossParams, std::span<const float> pred, std::span<const float> target,
    uint32_t sampleCount, uint32_t outputDim, const GradCheckOptions& opt = {});

[[nodiscard]] GradCheckReport checkEncodingInputGradient(
    const IEncoding& encoding, std::span<const float> inputs, std::span<const float> params,
    uint32_t sampleCount, const GradCheckOptions& opt = {});

[[nodiscard]] GradCheckReport checkEncodingParamGradient(
    const IEncoding& encoding, std::span<const float> inputs, std::span<const float> params,
    uint32_t sampleCount, const GradCheckOptions& opt = {});

[[nodiscard]] GradCheckReport checkMlpWeightGradient(
    const CpuMlp& mlp, std::span<const float> inputs, std::span<const float> allParams,
    uint32_t sampleCount, uint32_t networkId = 0, const GradCheckOptions& opt = {});

[[nodiscard]] GradCheckReport checkMlpInputGradient(
    const CpuMlp& mlp, std::span<const float> inputs, std::span<const float> allParams,
    uint32_t sampleCount, uint32_t networkId = 0, const GradCheckOptions& opt = {});

// End-to-end check: Encoding -> MLP -> Loss w.r.t. MLP weights and encoding params
[[nodiscard]] GradCheckReport checkNetworkEndToEndGradient(
    const CpuNetwork& network, std::span<const float> inputs, std::span<const float> targets,
    uint32_t sampleCount, bool checkEncodingParams, uint32_t networkId = 0,
    const GradCheckOptions& opt = {});

} // namespace cynnl
