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

 #ifndef CUDA_RASTERIZER_BACKWARD_H_INCLUDED
 #define CUDA_RASTERIZER_BACKWARD_H_INCLUDED
 
 #include <cuda.h>
 #include "cuda_runtime.h"
 #define GLM_FORCE_CUDA
 #include <glm/glm.hpp>
 #include "config.h"
 
 namespace BACKWARD
 {
	 // Backward of the render, then of the preprocess of each primitive, with the kernel Kernel.
	 template <class Kernel>
	 void render(
		 const int P,
		 const uint2* ranges,
		 const uint32_t* point_list,
		 const uint32_t* accepted_fragment_mask,
		 const float4* bucket_color_transmittance,
		 const uint32_t* bucket_tile_index,
		 const uint32_t bucket_count,
		 const float* foreground,
		 const float* final_Ts,
		 int W, int H,
		 const float* bg_color,
		 const float4* conic_f,
		 const float2* b_image,
		 const float2* a_image,
		 const float4* bisectors,
		 const float4* aniso,
		 const float* colors,
		 const float* colors_b,
		 const ColorMode color_mode,
		 const float* segment_points,
		 const float* amplitudes,
		 const float* viewmatrix,
		 const glm::vec3* cam_pos,
		 const float focal_x, const float focal_y,
		 const float* uni,
		 const float* dL_dpixels,
		 const float* dL_depths,
		 float* dL_dcolors,
		 float* dL_dcolors_b,
		 float* dL_dscreen,
		 float* dL_damplitudes,
		 float* dL_dsegment_points,
		 float* dL_duni,
		 const float* kernel_records,
		 float* dL_dshape_screen,
		 float* dL_dkernel_shape
		 );
 }
 
 #endif
