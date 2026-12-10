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

 #include "rasterizer.h"
 #include <cuda_runtime_api.h>

 // Outline record of the tile test of one primitive (auxiliary.h).
 struct TileOutline;

 namespace CudaRasterizer
 {
	 template <typename T>
	 static void obtain(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment)
	 {
		 std::size_t offset = (reinterpret_cast<std::uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
		 ptr = reinterpret_cast<T*>(offset);
		 chunk = reinterpret_cast<char*>(ptr + count);
	 }
 
	 struct GeometryState
	 {
		 size_t scan_size;
		 float* depths;
		 char* scanning_space;
		 float2* b_image;
		 float4* conic_f;
		 // Eval-route colours: rgb per segment or at endpoint A, rgb_b at endpoint B.
		 float* rgb;
		 float* rgb_b;
		 uint32_t* point_offsets;
		 uint32_t* tiles_touched;
		 float2* quad_image;
		 float2* a_image;

		 float4* bisectors;  // [P] {Q0, lambda_int or kappa0 (SPAGHETTI_ETA >= 2), cutoff_q2, i_B / i_c}
		 float4* aniso;  // [P] {c_300, c_301, c_311, +- i_A / i_c}

		 uint2* rect_min;
		 uint2* rect_max;

		 // [P] kernel record of each primitive (Beta: gamma, the sign bit marks a clamp); null without a shape.
		 float* kernel_records;
		 // [P] outline record of each binned primitive; null for a kernel without the tile outline.
		 TileOutline* outline;

		 template <class Kernel>
		 static GeometryState fromChunk(char*& chunk, size_t P);
	 };
 
	 struct ImageState
	 {
		 uint2* ranges;
		 float* accum_alpha;
		 // Accumulated colour without the background, for the bucket backward.
		 float* foreground;
 
		 static ImageState fromChunk(
		     char*& chunk, size_t N, bool record_buckets);
	 };
 
	 struct BinningState
	 {
		 size_t sorting_size;
		 uint64_t* point_list_keys_unsorted;
		 uint64_t* point_list_keys;
		 uint32_t* point_list_unsorted;
		 uint32_t* point_list;
		 char* list_sorting_space;
		 // Bucket backward records, indexed [entry][warp], [bucket][pixel] and [bucket].
		 uint32_t* accepted_fragment_mask;
		 float4* bucket_color_transmittance;
		 uint32_t* bucket_tile_index;
		 size_t bucket_count;
 
		 static BinningState fromChunk(
		     char*& chunk, size_t P, size_t tile_count,
		     bool record_buckets);
	 };
 };
