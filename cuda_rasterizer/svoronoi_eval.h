#pragma once

#include <torch/extension.h>

#include <tuple>

// Exact spherical Voronoi colour of each point from its sites, colors and log_tau.
torch::Tensor evalSVoronoiReferenceForwardCUDA(
    const torch::Tensor& sites,
    const torch::Tensor& colors,
    const torch::Tensor& log_tau,
    const torch::Tensor& points,
    const torch::Tensor& campos);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
evalSVoronoiReferenceBackwardCUDA(
    const torch::Tensor& grad_color,
    const torch::Tensor& sites,
    const torch::Tensor& colors,
    const torch::Tensor& log_tau,
    const torch::Tensor& points,
    const torch::Tensor& campos,
    bool need_sites,
    bool need_colors,
    bool need_log_tau,
    bool need_points);
