#pragma once

#include <torch/extension.h>

#include <tuple>

// Returns (uni [N, UNI_CHANNELS], amplitude [N, 1]) of the density law.
std::tuple<torch::Tensor, torch::Tensor>
fusedPointReferencePayloadCUDA(
    const torch::Tensor& vertices,
    const torch::Tensor& quaternion,
    const torch::Tensor& log_scales,
    const torch::Tensor& filter_variance,
    const torch::Tensor& opacity_logit,
    double peak_alpha);

torch::Tensor fusedPointReferenceVisibilityCUDA(
    const torch::Tensor& control_points,
    const torch::Tensor& log_scales,
    const torch::Tensor& projection,
    double support_scale,
    int64_t width,
    int64_t height,
    double pixel_pad);
