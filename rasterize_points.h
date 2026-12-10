/*
 * The original code is under the following copyright:
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE_GS.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 * 
 * The modifications of the code are under the following copyright:
 * Copyright 2026 The Spaghetti Splatting Authors
 * theialab research group, https://theialab.ca/
 * All rights reserved.
 * The modifications are under the LICENSE.md file.
 *
 * For inquiries contact George Shramko, george_shramko@sfu.ca
 */

 #pragma once
 #include <torch/extension.h>
 #include <tuple>
	
// Forward of both routes: training if source_segments is empty, else eval of source_segments.
std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
RasterizeSegmentsCUDA(
	const torch::Tensor& background,   // [3]
	const torch::Tensor& points,       // [R * 2 * 3], points A and B of each segment
	const torch::Tensor& uni,          // [R, UNI_CHANNELS]
	const torch::Tensor& amplitudes,   // [R, 1], one amplitude per segment
	const torch::Tensor& colors,       // [R, 3]; empty on the eval route
	const torch::Tensor& colors_b,     // [R, 3] per vertex; else empty
	const torch::Tensor& source_segments, // [P] int64; empty on the training route
	const torch::Tensor& sv_sites,     // [V, 8, 3]; empty on the training route
	const torch::Tensor& sv_colors,    // [V, 8, 3]
	const torch::Tensor& sv_log_tau,   // [V, 8]
	const int color_mode,              // ColorMode: 0 per segment, 1 per vertex
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const torch::Tensor& campos,
	const int image_height,
	const int image_width,
	const float w_aa_px,
	const int kernel,                  // Kernel: 0 Gaussian, 1 Beta
	const int beta_extent,             // BetaExtent of the Beta kernel: 0 kernel support, 1 alpha cut at 1/255
	const bool render_aux,
	const bool record_buckets,
	const torch::Tensor& kernel_shape); // [R] float32 b of each segment for the Beta kernel; empty for the Gaussian

// Backward of the training route; it reads the alpha channel (index 1) of dL_daux.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
RasterizeSegmentsBackwardCUDA(
	const torch::Tensor& background,
	const torch::Tensor& points,
	const torch::Tensor& uni,
	const torch::Tensor& amplitudes,   // [R, 1], one amplitude per segment
	const torch::Tensor& colors,
	const torch::Tensor& colors_b,     // [R, 3] per vertex; else empty
	const int color_mode,              // ColorMode: 0 per segment, 1 per vertex
	const torch::Tensor& viewmatrix,
	const torch::Tensor& campos,
	const float tan_fovx,
	const float tan_fovy,
	const torch::Tensor& dL_dcolor,    // [3, H, W]
	const torch::Tensor& dL_daux,      // [2, H, W]
	const int num_rendered,
	const torch::Tensor& geom_buffer,
	const torch::Tensor& binning_buffer,
	const torch::Tensor& image_buffer,
	const int kernel,                  // the kernel of the forward
	const torch::Tensor& kernel_shape); // the tensor of the forward

std::tuple<torch::Tensor, torch::Tensor> ComputeRelocationCUDA(
	torch::Tensor& opacity_old,
	torch::Tensor& scale_old,
	torch::Tensor& N,
	torch::Tensor& binoms,
	const int n_max);
