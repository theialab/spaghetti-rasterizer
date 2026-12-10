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

#ifndef CUDA_RASTERIZER_H_INCLUDED
#define CUDA_RASTERIZER_H_INCLUDED

#include <cstdint>
#include "render_mode.h"
#include <functional>

namespace CudaRasterizer
{
	// Eval-route colour tables; source_segments maps each rendered primitive to its source segment.
	struct VisibleSVoronoiInput
	{
		const int64_t* source_segments;
		const float* sites;
		const float* site_colors;
		const float* log_tau;
	};

	class Rasterizer
	{
	public:

		// With a null visible_svoronoi the render reads colors and colors_b, else the eval tables.
		static int forward(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			const int P,
			const float* background,
			const int width, int height,
			const float* segment_points,
			const float* uni,
			const float w_aa_px,
			const float* colors,
			const float* colors_b,
			const float* amplitudes,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
			const RenderMode mode,
			const ColorMode color_mode,
			float* out_color,
			float* out_aux,
			int* radii,
			const VisibleSVoronoiInput* visible_svoronoi,
			const KernelType kernel,
			const BetaExtent beta_extent,
			const float* kernel_shape
			);

		// Backward of the Training render, from the buffers of its forward.
		static void backward(
			const int P, int R,
			const float* background,
			const int width, int height,
			const float* segment_points,
			const float* uni,
			const float* amplitudes,
			const float* colors,
			const float* colors_b,
			const ColorMode color_mode,
			const float* viewmatrix,
			const float* campos,
			const float tan_fovx, float tan_fovy,
			char* geom_buffer,
			char* binning_buffer,
			char* image_buffer,
			const float* dL_dpix,
			const float* dL_daux,
			float* dL_dsegment_points,
			float* dL_duni,
			float* dL_damplitudes,
			float* dL_dcolor,
			float* dL_dcolor_b,
			float* dL_dscreen,
			const KernelType kernel,
			float* dL_dshape_screen,
			float* dL_dkernel_shape
			);

		// Shape parameters of one segment for the kernel: 0 for the Gaussian kernel, 1 (b) for the Beta kernel.
		static int shapeParams(const KernelType kernel);
	};
};

#endif
