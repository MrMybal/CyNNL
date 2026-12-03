// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/loss.hpp"

#include <cmath>
#include <limits>

namespace cynnl {

float computeLossAndGrad(std::span<const float> pred,
                         std::span<const float> target,
                         std::span<float> dPred,
                         uint32_t sampleCount,
                         uint32_t outputDim,
                         const LossParams& params) noexcept {
    const size_t total = static_cast<size_t>(sampleCount) * outputDim;
    if (total == 0u) {
        return 0.0f;
    }

    if (params.type == LossType::External) {
        // External losses are evaluated by the caller (CpuNetwork::trainStepFromOutputGrad).
        for (float& g : dPred) {
            g = 0.0f;
        }
        return std::numeric_limits<float>::quiet_NaN();
    }

    const double invN = 1.0 / static_cast<double>(total);
    const float gradNorm = static_cast<float>(invN) * params.lossScale;
    const bool writeGrad = !dPred.empty();
    double sumLoss = 0.0;

    switch (params.type) {
    case LossType::L2:
        for (size_t i = 0; i < total; ++i) {
            const float diff = pred[i] - target[i];
            sumLoss += static_cast<double>(diff) * diff;
            if (writeGrad) {
                dPred[i] = 2.0f * diff * gradNorm;
            }
        }
        break;

    case LossType::RelativeL2:
        for (size_t i = 0; i < total; ++i) {
            const float p = pred[i];
            const float diff = p - target[i];
            const float denom = p * p + params.epsilon; // stopgrad(p)^2 + eps
            sumLoss += static_cast<double>(diff * diff) / static_cast<double>(denom);
            if (writeGrad) {
                dPred[i] = (2.0f * diff / denom) * gradNorm;
            }
        }
        break;

    case LossType::L1:
        for (size_t i = 0; i < total; ++i) {
            const float diff = pred[i] - target[i];
            sumLoss += static_cast<double>(std::fabs(diff));
            if (writeGrad) {
                const float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
                dPred[i] = sgn * gradNorm;
            }
        }
        break;

    case LossType::RelativeL1:
        for (size_t i = 0; i < total; ++i) {
            const float p = pred[i];
            const float diff = p - target[i];
            const float denom = std::fabs(p) + params.epsilon; // |stopgrad(p)| + eps
            sumLoss += static_cast<double>(std::fabs(diff)) / static_cast<double>(denom);
            if (writeGrad) {
                const float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
                dPred[i] = (sgn / denom) * gradNorm;
            }
        }
        break;

    case LossType::Huber: {
        const float delta = params.huberDelta;
        for (size_t i = 0; i < total; ++i) {
            const float diff = pred[i] - target[i];
            const float absD = std::fabs(diff);
            if (absD <= delta) {
                sumLoss += 0.5 * static_cast<double>(diff) * diff;
                if (writeGrad) {
                    dPred[i] = diff * gradNorm;
                }
            } else {
                sumLoss += static_cast<double>(delta * (absD - 0.5f * delta));
                if (writeGrad) {
                    const float sgn = (diff > 0.0f) ? 1.0f : -1.0f;
                    dPred[i] = delta * sgn * gradNorm;
                }
            }
        }
        break;
    }
    case LossType::External:
        break;
    }

    return static_cast<float>(sumLoss * invN);
}

float computeLossDetachedRef(std::span<const float> pred,
                             std::span<const float> target,
                             std::span<const float> detachedPredRef,
                             uint32_t sampleCount,
                             uint32_t outputDim,
                             const LossParams& params) noexcept {
    const size_t total = static_cast<size_t>(sampleCount) * outputDim;
    if (total == 0u) {
        return 0.0f;
    }

    if (params.type == LossType::External) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    const double invN = 1.0 / static_cast<double>(total);
    double sumLoss = 0.0;

    switch (params.type) {
    case LossType::L2:
        for (size_t i = 0; i < total; ++i) {
            const float diff = pred[i] - target[i];
            sumLoss += static_cast<double>(diff) * diff;
        }
        break;

    case LossType::RelativeL2:
        for (size_t i = 0; i < total; ++i) {
            const float ref = detachedPredRef[i];
            const float diff = pred[i] - target[i];
            const float denom = ref * ref + params.epsilon;
            sumLoss += static_cast<double>(diff * diff) / static_cast<double>(denom);
        }
        break;

    case LossType::L1:
        for (size_t i = 0; i < total; ++i) {
            sumLoss += static_cast<double>(std::fabs(pred[i] - target[i]));
        }
        break;

    case LossType::RelativeL1:
        for (size_t i = 0; i < total; ++i) {
            const float ref = detachedPredRef[i];
            const float diff = pred[i] - target[i];
            const float denom = std::fabs(ref) + params.epsilon;
            sumLoss += static_cast<double>(std::fabs(diff)) / static_cast<double>(denom);
        }
        break;

    case LossType::Huber: {
        const float delta = params.huberDelta;
        for (size_t i = 0; i < total; ++i) {
            const float absD = std::fabs(pred[i] - target[i]);
            if (absD <= delta) {
                sumLoss += 0.5 * static_cast<double>(absD) * absD;
            } else {
                sumLoss += static_cast<double>(delta * (absD - 0.5f * delta));
            }
        }
        break;
    }
    case LossType::External:
        break;
    }

    return static_cast<float>(sumLoss * invN);
}

} // namespace cynnl
