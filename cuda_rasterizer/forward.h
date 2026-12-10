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

 #ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
 #define CUDA_RASTERIZER_FORWARD_H_INCLUDED
 
 #include <cuda.h>
 #include "cuda_runtime.h"
 #define GLM_FORCE_CUDA
 #include <glm/glm.hpp>
 #include "config.h"

 // Outline record of the tile test of one primitive (auxiliary.h).
 struct TileOutline;

 namespace FORWARD
 {
	 // Project, cull, pack and bin each rendered primitive with the kernel Kernel.
	 template <class Kernel>
	 void preprocess(int P,
		 const float* segment_points,
		 const float w_aa_px,
		 const float* amplitudes,
		 const float* viewmatrix,
		 const float* projmatrix,
		 const glm::vec3* cam_pos,
		 const int W, int H,
		 int* radii,
		 float2* quad_image,
		 float2* b_image,
		 float* depths,
		 float4* conic_f,
		 float2* a_image,
		 uint2* rect_min,
		 uint2* rect_max,
		 const dim3 grid,
		 uint32_t* tiles_touched,
		 float4* bisectors,
		 float4* aniso,
		 const float* uni,
		 const int64_t* source_segments,
		 const BetaExtent beta_extent,
		 const RenderMode mode,
		 const float* kernel_shape,
		 float* kernel_records,
		 TileOutline* outline);

	 // Main rasterization method; beta = w_aa_px^2 is the variance of the pixel filter.
	 template <class Kernel>
	 void render(
		 const dim3 grid, dim3 block,
		 const uint2* ranges,
		 const uint32_t* point_list,
		 uint32_t* accepted_fragment_mask,
		 float4* bucket_color_transmittance,
		 uint32_t* bucket_tile_index,
		 float* foreground,
		 int W, int H,
		 const float2* b_image,
		 const float* features,
		 const float* features_b,
		 const float4* conic_f,
		 const float2* a_image,
		 float* final_T,
		 const float* bg_color,
		 float* out_color,
		 float* out_aux,
		 const float4* bisectors,
		 const float* segment_points,
		 const float* viewmatrix,
		 const float4* aniso,
		 const int64_t* source_segments,
		 const float beta,
		 const RenderMode mode,
		 const ColorMode color_mode,
		 const float* kernel_records
		 );
 }
 
 
 #endif
