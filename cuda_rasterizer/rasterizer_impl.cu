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

 #include "rasterizer_impl.h"
 #include <cuda.h>
 #include "cuda_runtime.h"
 #include <cub/cub.cuh>
 #include <cub/device/device_radix_sort.cuh>
 #define GLM_FORCE_CUDA
 #include <glm/glm.hpp>
 
 #include <cooperative_groups.h>
 namespace cg = cooperative_groups;
 
 #include "auxiliary.h"
 #include "forward.h"
 #include "backward.h"
 #include "svoronoi_eval_internal.h"

 // Helper function to find the next-highest bit of the MSB on the CPU.
 uint32_t getHigherMsb(uint32_t n)
 {
	 uint32_t msb = sizeof(n) * 4;
	 uint32_t step = msb;
	 while (step > 1)
	 {
		 step /= 2;
		 if (n >> msb)
			 msb += step;
		 else
			 msb -= step;
	 }
	 if (n >> msb)
		 msb++;
	 return msb;
 }
 
 // Emits one [tile | depth] key and primitive ID for each primitive / tile overlap.
 template <class Kernel>
 __global__ void duplicateWithKeys(
	 int P,
	 const float* depths,
	 const uint32_t* offsets,
	 const float2* quad_image,
	 uint2* rect_min,
	 uint2* rect_max,
	 uint64_t* segment_keys_unsorted,
	 uint32_t* segment_values_unsorted,
	 int* radii,
	 dim3 grid,
	 int W,
	 const TileOutline* outline)
 {
	 auto idx = cg::this_grid().thread_rank();
	 if (idx >= P)
		 return;

	 // Generate no key/value pair for invisible primitives.
	 if (radii[idx] > 0)
	 {	 uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		 uint2 rect_min_conv = rect_min[idx];
	 	 uint2 rect_max_conv = rect_max[idx];
		 // quad_image holds the endpoints A, B and the pad pair (p_perp, p_along) of each primitive.
		 const int pt_off = 3 * idx;
		 const float2 a_img = quad_image[pt_off];
		 const float2 b_img = quad_image[pt_off + 1];
		 const float2 pads = quad_image[pt_off + 2];
		 // This loop calls tileXSpan as preprocessCUDA does, so it emits tiles_touched pairs.
		 for (int y = rect_min_conv.y; y < rect_max_conv.y; y++)
		 {
			 int sx0, sx1;
			 const bool intersects = tileXSpan<Kernel>(
			     a_img, b_img, pads.x, pads.y, outline, idx, y, W,
			     (int)rect_min_conv.x, (int)rect_max_conv.x,
			     sx0, sx1);
			 if (!intersects)
				 continue;
			 for (int x = sx0; x < sx1; x++)
			 {
				 uint64_t key = y * grid.x + x;
				 key <<= 32;
				 key |= *((uint32_t*)&depths[idx]);
				 segment_keys_unsorted[off] = key;
				 segment_values_unsorted[off] = (uint32_t)idx;
				 off++;
			 }
		 }
	 }
 }
 
 // Finds the start and end of each tile's range in the sorted key list.
 __global__ void identifyTileRanges(
	 int L, uint64_t* point_list_keys, uint2* ranges)
 {
	 auto idx = cg::this_grid().thread_rank();
	 if (idx >= L)
		 return;
 
	 uint64_t key = point_list_keys[idx];
	 uint32_t currtile = key >> 32;
	 if (idx == 0)
		 ranges[currtile].x = 0;
	 else
	 {
		 uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		 if (currtile != prevtile)
		 {
			 ranges[prevtile].y = idx;
			 ranges[currtile].x = idx;
		 }
	 }
	 if (idx == L - 1)
		 ranges[currtile].y = L;
 }
 
 template <class Kernel>
 CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(
	 char*& chunk, size_t P)
 {
	 GeometryState geom;
	 obtain(chunk, geom.depths, P, 128);
	 obtain(chunk, geom.b_image, P, 128);
	 obtain(chunk, geom.conic_f, P, 128);
	 obtain(chunk, geom.a_image, P, 128);
	 obtain(chunk, geom.rgb, P * 3, 128);
	 obtain(chunk, geom.rgb_b, P * 3, 128);
	 obtain(chunk, geom.tiles_touched, P, 128);
	 cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	 obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	 obtain(chunk, geom.point_offsets, P, 128);
	 obtain(chunk, geom.quad_image, 3 * P, 128);
    obtain(chunk, geom.bisectors, P, 128);
    obtain(chunk, geom.aniso, P, 128);
    obtain(chunk, geom.rect_min, P, 128);
    obtain(chunk, geom.rect_max, P, 128);
	 // The records of a kernel with a shape parameter and the outlines of a kernel with the tile outline.
	 geom.kernel_records = nullptr;
	 geom.outline = nullptr;
	 if constexpr (Kernel::kShapeParams > 0)
		 obtain(chunk, geom.kernel_records, P, 128);
	 if constexpr (Kernel::kTileOutline)
		 obtain(chunk, geom.outline, P, 128);

	 return geom;
 }

 CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(
	 char*& chunk, size_t N, bool record_buckets)
 {
	 ImageState img;
	 obtain(chunk, img.accum_alpha, N * PIXEL_ACCUM_CHANNELS, 128);
	 obtain(chunk, img.ranges, N, 128);
	 if (record_buckets)
		 obtain(chunk, img.foreground, N * NUM_CHANNELS, 128);
	 else
		 img.foreground = nullptr;
	 return img;
 }

 CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(
	 char*& chunk, size_t P, size_t tile_count,
	 bool record_buckets)
 {
	 BinningState binning;
	 obtain(chunk, binning.point_list, P, 128);
	 obtain(chunk, binning.point_list_unsorted, P, 128);
	 obtain(chunk, binning.point_list_keys, P, 128);
	 obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	 cub::DeviceRadixSort::SortPairs(
		 nullptr, binning.sorting_size,
		 binning.point_list_keys_unsorted, binning.point_list_keys,
		 binning.point_list_unsorted, binning.point_list, P);
	 obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	 // A tile's first bucket is (range.x >> 5) + tile, so this count bounds every bucket index.
	 binning.bucket_count = (P + 31) / 32 + tile_count + 1;
	 if (record_buckets) {
		 obtain(chunk, binning.accepted_fragment_mask, P * NUM_WARPS, 128);
		 obtain(chunk, binning.bucket_color_transmittance,
		        binning.bucket_count * BLOCK_SIZE, 128);
		 obtain(chunk, binning.bucket_tile_index, binning.bucket_count, 128);
	 } else {
		 binning.accepted_fragment_mask = nullptr;
		 binning.bucket_color_transmittance = nullptr;
		 binning.bucket_tile_index = nullptr;
	 }
	 return binning;
 }
 
 // Forward rendering procedure for differentiable rasterization of primitives with the kernel Kernel.
 template <class Kernel>
 static int forwardKernel(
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
	 const CudaRasterizer::VisibleSVoronoiInput* visible_svoronoi,
	 const BetaExtent beta_extent,
	 const float* kernel_shape
	 )
 {
	 using namespace CudaRasterizer;
	 const int64_t* const source_segments =
	     visible_svoronoi != nullptr ? visible_svoronoi->source_segments : nullptr;
	 const bool record_buckets = records_buckets(mode);

	 char* geometry_size = nullptr;
	 GeometryState::fromChunk<Kernel>(geometry_size, P);
	 const size_t chunk_size = size_t(geometry_size) + 128;
	 char* chunkptr = geometryBuffer(chunk_size);
	 GeometryState geomState = GeometryState::fromChunk<Kernel>(chunkptr, P);

	 dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	 dim3 block(BLOCK_X, BLOCK_Y, 1);
	 const cudaStream_t frontend_stream = static_cast<cudaStream_t>(0);

	 char* img_size = nullptr;
	 ImageState::fromChunk(
	     img_size, width * height, record_buckets);
	 const size_t img_chunk_size = size_t(img_size) + 128;
	 char* img_chunkptr = imageBuffer(img_chunk_size);
	 ImageState imgState = ImageState::fromChunk(
	     img_chunkptr, width * height, record_buckets);

	 FORWARD::preprocess<Kernel>(
		 P,
		 segment_points,
		 w_aa_px,
		 amplitudes,
		 viewmatrix, projmatrix,
		 (glm::vec3*)cam_pos,
		 width, height,
		 radii,
		 geomState.quad_image,
		 geomState.b_image,
		 geomState.depths,
		 geomState.conic_f,
		 geomState.a_image,
		 geomState.rect_min,
		 geomState.rect_max,
		 tile_grid,
		 geomState.tiles_touched,
		 geomState.bisectors,
		 geomState.aniso,
		 uni,
		 source_segments,
		 beta_extent,
		 mode,
		 kernel_shape,
		 geomState.kernel_records,
		 geomState.outline
		 );

	 // The eval route evaluates the colours of each visible primitive.
	 if (visible_svoronoi != nullptr)
	 {
		 FORWARD::evalVisibleSVoronoiReference8(
			 P,
			 geomState.tiles_touched,
			 visible_svoronoi->source_segments,
			 visible_svoronoi->sites,
			 visible_svoronoi->site_colors,
			 visible_svoronoi->log_tau,
			 segment_points,
			 color_mode == ColorMode::PerSegment,
			 cam_pos,
			 geomState.rgb,
			 geomState.rgb_b);
	 }

	 cub::DeviceScan::InclusiveSum(
		 geomState.scanning_space, geomState.scan_size,
		 geomState.tiles_touched, geomState.point_offsets, P,
		 frontend_stream);

	 int num_rendered;
	 cudaMemcpy(
	     &num_rendered, geomState.point_offsets + P - 1,
	     sizeof(int), cudaMemcpyDeviceToHost);

	 const size_t tile_count = size_t(tile_grid.x) * size_t(tile_grid.y);
	 char* binning_size = nullptr;
	 BinningState::fromChunk(binning_size, num_rendered, tile_count,
	                         record_buckets);
	 const size_t binning_chunk_size = size_t(binning_size) + 128;
	 char* binning_chunkptr = binningBuffer(binning_chunk_size);
	 BinningState binningState = BinningState::fromChunk(
	     binning_chunkptr, num_rendered, tile_count,
	     record_buckets);

	 duplicateWithKeys<Kernel> << <(P + 255) / 256, 256, 0, frontend_stream >> > (
		 P, geomState.depths,
		 geomState.point_offsets, geomState.quad_image,
		 geomState.rect_min,
		 geomState.rect_max, binningState.point_list_keys_unsorted,
		 binningState.point_list_unsorted, radii, tile_grid, width, geomState.outline);

	 int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	 // Sort the duplicated primitive IDs by key: the tile above the 32 bits of the depth.
	 cub::DeviceRadixSort::SortPairs(
		 binningState.list_sorting_space,
		 binningState.sorting_size,
		 binningState.point_list_keys_unsorted, binningState.point_list_keys,
		 binningState.point_list_unsorted, binningState.point_list,
		 num_rendered, 0, 32 + bit, frontend_stream);


	 cudaMemsetAsync(
		 imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2),
		 frontend_stream);

	 if (num_rendered > 0)
		 identifyTileRanges << <(num_rendered + 255) / 256, 256, 0,
		     frontend_stream >> > (
			 num_rendered,
			 binningState.point_list_keys,
			 imgState.ranges);

	 // Rejected and finished fragments keep a zero bit; unused buckets keep the sentinel tile.
	 if (binningState.accepted_fragment_mask != nullptr) {
		 cudaMemsetAsync(
		     binningState.accepted_fragment_mask, 0,
		     size_t(num_rendered) * NUM_WARPS * sizeof(uint32_t),
		     frontend_stream);
		 cudaMemsetAsync(
		     binningState.bucket_tile_index, 0xff,
		     binningState.bucket_count * sizeof(uint32_t),
		     frontend_stream);
	 }

	 const float* feature_ptr = visible_svoronoi != nullptr
		 ? geomState.rgb : colors;
	 const float* feature_ptr_b = color_mode == ColorMode::PerSegment
		 ? nullptr : (visible_svoronoi != nullptr
		              ? geomState.rgb_b : colors_b);
	 FORWARD::render<Kernel>(
		 tile_grid, block,
		 imgState.ranges,
		 binningState.point_list,
		 binningState.accepted_fragment_mask,
		 binningState.bucket_color_transmittance,
		 binningState.bucket_tile_index,
		 imgState.foreground,
		 width, height,
		 geomState.b_image,
		 feature_ptr,
		 feature_ptr_b,
		 geomState.conic_f,
		 geomState.a_image,
		 imgState.accum_alpha,
		 background,
		 out_color,
		 out_aux,
		 geomState.bisectors,
		 segment_points,
		 viewmatrix,
		 geomState.aniso,
		 source_segments,
		 // The pixel filter variance beta, the float32 product of the preprocess.
		 w_aa_px * w_aa_px,
		 mode,
		 color_mode,
		 geomState.kernel_records
	 );

	 return num_rendered;
 }

 // Produce necessary gradients for optimization from the bucket records of the forward pass, with the kernel Kernel.
 template <class Kernel>
 static void backwardKernel(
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
	 char* img_buffer,
	 const float* dL_dpix,
	 const float* dL_daux,
	 float* dL_dsegment_points,
	 float* dL_duni,
	 float* dL_damplitudes,
	 float* dL_dcolor,
	 float* dL_dcolor_b,
	 float* dL_dscreen,
	 float* dL_dshape_screen,
	 float* dL_dkernel_shape
	 )
 {
	 using namespace CudaRasterizer;
	 GeometryState geomState = GeometryState::fromChunk<Kernel>(geom_buffer, P);
	 const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	 const size_t tile_count = size_t(tile_grid.x) * size_t(tile_grid.y);
	 // The buffers hold the records of the Training render.
	 const bool record_buckets = records_buckets(RenderMode::Training);
	 BinningState binningState = BinningState::fromChunk(
	     binning_buffer, R, tile_count, record_buckets);
	 ImageState imgState = ImageState::fromChunk(
	     img_buffer, width * height, record_buckets);

	 const float focal_y = height / (2.0f * tan_fovy);
	 const float focal_x = width / (2.0f * tan_fovx);

	 BACKWARD::render<Kernel>(
		 P,
		 imgState.ranges,
		 binningState.point_list,
		 binningState.accepted_fragment_mask,
		 binningState.bucket_color_transmittance,
		 binningState.bucket_tile_index,
		 uint32_t(binningState.bucket_count),
		 imgState.foreground,
		 imgState.accum_alpha,
		 width, height,
		 background,
		 geomState.conic_f,
		 geomState.b_image,
		 geomState.a_image,
		 geomState.bisectors,
		 geomState.aniso,
		 colors,
		 colors_b,
		 color_mode,
		 segment_points,
		 amplitudes,
		 viewmatrix,
		 (glm::vec3*)campos,
		 focal_x, focal_y,
		 uni,
		 dL_dpix,
		 dL_daux,
		 dL_dcolor,
		 dL_dcolor_b,
		 dL_dscreen,
		 dL_damplitudes,
		 dL_dsegment_points,
		 dL_duni,
		 geomState.kernel_records,
		 dL_dshape_screen,
		 dL_dkernel_shape
		 );
 }

 // Forward rendering procedure for differentiable rasterization of primitives, with the kernel of the enum value.
 int CudaRasterizer::Rasterizer::forward(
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
	 )
 {
	 const auto forward_kernel = kernel == KernelType::Beta ? forwardKernel<BetaTraining>
		 : forwardKernel<GaussianKernel>;
	 return forward_kernel(geometryBuffer, binningBuffer, imageBuffer, P, background, width, height,
		 segment_points, uni, w_aa_px, colors, colors_b, amplitudes, viewmatrix, projmatrix, cam_pos, mode,
		 color_mode, out_color, out_aux, radii, visible_svoronoi, beta_extent, kernel_shape);
 }

 // Produce necessary gradients for optimization from the bucket records of the forward pass.
 void CudaRasterizer::Rasterizer::backward(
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
	 char* img_buffer,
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
	 )
 {
	 const auto backward_kernel = kernel == KernelType::Beta ? backwardKernel<BetaTraining>
		 : backwardKernel<GaussianKernel>;
	 backward_kernel(P, R, background, width, height, segment_points, uni, amplitudes, colors, colors_b,
		 color_mode, viewmatrix, campos, tan_fovx, tan_fovy, geom_buffer, binning_buffer, img_buffer, dL_dpix,
		 dL_daux, dL_dsegment_points, dL_duni, dL_damplitudes, dL_dcolor, dL_dcolor_b, dL_dscreen,
		 dL_dshape_screen, dL_dkernel_shape);
 }

 // Shape parameters of one segment for the kernel of the enum value.
 int CudaRasterizer::Rasterizer::shapeParams(const KernelType kernel)
 {
	 return kernel == KernelType::Beta ? BetaTraining::kShapeParams : GaussianKernel::kShapeParams;
 }
