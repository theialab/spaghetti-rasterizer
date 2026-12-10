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

#include <ATen/core/grad_mode.h>
#include <torch/extension.h>
#include <tuple>
#include <c10/cuda/CUDAGuard.h>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include <functional>
#include "cuda_rasterizer/utils.h"


std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

namespace {

void checkVisibleSVoronoiTensor(
    const torch::Tensor& tensor,
    const char* name,
    const at::ScalarType dtype,
    const torch::Device& device)
{
  TORCH_CHECK(tensor.defined(), name, " must be defined");
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(tensor.device() == device,
              name, " must be on device ", device);
}

// Checks of the eval-route inputs; the route has no backward, so it refuses gradients.
void checkVisibleSVoronoiInputs(
    const torch::Tensor& points,
    const torch::Tensor& source_segments,
    const torch::Tensor& sites,
    const torch::Tensor& site_colors,
    const torch::Tensor& log_tau,
    const bool record_buckets)
{
  TORCH_CHECK(!at::GradMode::is_enabled(),
              "visible-only SV8 rasterization requires torch.no_grad()");
  TORCH_CHECK(!record_buckets, "the eval route has no backward");
  for (const torch::Tensor& tensor : {sites, site_colors, log_tau, points}) {
    TORCH_CHECK(!tensor.requires_grad(),
                "visible-only SV8 rasterization takes no tensor that "
                "requires grad");
  }
  TORCH_CHECK(points.is_cuda(), "points must be a CUDA tensor");
  const torch::Device device = points.device();

  checkVisibleSVoronoiTensor(source_segments, "source_segments", torch::kInt64, device);
  checkVisibleSVoronoiTensor(sites, "sites", torch::kFloat32, device);
  checkVisibleSVoronoiTensor(
      site_colors, "site_colors", torch::kFloat32, device);
  checkVisibleSVoronoiTensor(log_tau, "log_tau", torch::kFloat32, device);

  TORCH_CHECK(source_segments.dim() == 1, "source_segments must have shape [P]");
  TORCH_CHECK(sites.dim() == 3 && sites.size(1) == 8 && sites.size(2) == 3,
              "sites must have shape [V, 8, 3]");
  TORCH_CHECK(site_colors.sizes() == sites.sizes(),
              "site_colors must have shape [V, 8, 3]");
  TORCH_CHECK(log_tau.dim() == 2 && log_tau.size(0) == sites.size(0)
                  && log_tau.size(1) == 8,
              "log_tau must have shape [V, 8]");
  TORCH_CHECK(sites.size(0) > 0,
              "sites must contain an entry when P is nonzero");
}

// The colour mode of the Python API, spaghetti_rasterizer.ColorMode.
ColorMode checkColorMode(const int color_mode)
{
  TORCH_CHECK(color_mode == static_cast<int>(ColorMode::PerSegment)
                  || color_mode == static_cast<int>(ColorMode::PerVertex),
              "color_mode must be ColorMode.PER_SEGMENT (0) or "
              "ColorMode.PER_VERTEX (1)");
  return static_cast<ColorMode>(color_mode);
}

// The kernel of the Python API, spaghetti_rasterizer.Kernel.
KernelType checkKernel(const int kernel)
{
  TORCH_CHECK(kernel == static_cast<int>(KernelType::Gaussian)
                  || kernel == static_cast<int>(KernelType::Beta),
              "kernel must be Kernel.GAUSSIAN (0) or Kernel.BETA (1)");
  return static_cast<KernelType>(kernel);
}

// The kernel of one render reads its shape parameters for each segment: none for the Gaussian, b for the Beta kernel.
void checkKernelShape(
    const torch::Tensor& kernel_shape, const torch::Tensor& points,
    const int64_t R, const KernelType kernel)
{
  const int params = CudaRasterizer::Rasterizer::shapeParams(kernel);
  TORCH_CHECK(kernel_shape.numel() == params * R,
              "kernel_shape must hold the shape parameters of each segment, ", params, " for each segment");
  if (params == 0)
    return;
  TORCH_CHECK(kernel_shape.is_cuda(), "kernel_shape must be a CUDA tensor");
  TORCH_CHECK(kernel_shape.device() == points.device(),
              "kernel_shape must be on device ", points.device());
  TORCH_CHECK(kernel_shape.scalar_type() == torch::kFloat32,
              "kernel_shape must have dtype float32");
}

}  // namespace

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
RasterizeSegmentsCUDA(
	const torch::Tensor& background,
	const torch::Tensor& points,
	const torch::Tensor& uni,
	const torch::Tensor& amplitudes,
	const torch::Tensor& colors,
	const torch::Tensor& colors_b,
	const torch::Tensor& source_segments,
	const torch::Tensor& sv_sites,
	const torch::Tensor& sv_colors,
	const torch::Tensor& sv_log_tau,
	const int color_mode_value,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const torch::Tensor& campos,
	const int image_height,
	const int image_width,
	const float w_aa_px,
	const int kernel_value,
	const int beta_extent_value,
	const bool render_aux,
	const bool record_buckets,
	const torch::Tensor& kernel_shape)
{
  // The kernels read the payload with the UNI_CHANNELS stride, so another width would misalign it.
  TORCH_CHECK(uni.dim() == 2 && uni.size(0) > 0
                  && uni.size(1) == UNI_CHANNELS,
              "uni must have shape [segments, ", UNI_CHANNELS, "]");
  const int64_t R = uni.size(0);
  TORCH_CHECK(points.numel() == 6 * R,
              "points must hold the two points of each segment");
  TORCH_CHECK(amplitudes.numel() == R,
              "amplitudes must hold one value for each segment");
  const KernelType kernel = checkKernel(kernel_value);
  checkKernelShape(kernel_shape, points, R, kernel);
  const bool shaped = CudaRasterizer::Rasterizer::shapeParams(kernel) > 0;
  TORCH_CHECK(!record_buckets || render_aux,
              "the bucket records need the auxiliary channels");
  TORCH_CHECK(beta_extent_value == static_cast<int>(BetaExtent::Support)
                  || beta_extent_value == static_cast<int>(BetaExtent::AlphaCut),
              "beta_extent must be BetaExtent.SUPPORT (0) or "
              "BetaExtent.ALPHA_CUT (1)");
  const ColorMode color_mode = checkColorMode(color_mode_value);
  const bool per_vertex = color_mode == ColorMode::PerVertex;
  const bool eval_route = source_segments.numel() > 0;
  if (eval_route) {
    checkVisibleSVoronoiInputs(
        points, source_segments, sv_sites, sv_colors, sv_log_tau, record_buckets);
    TORCH_CHECK(!kernel_shape.requires_grad(),
                "visible-only SV8 rasterization takes no tensor that "
                "requires grad");
  } else {
    // colors cannot stand in for colors_b, because (1 - t) c + t c is not c in float32.
    TORCH_CHECK(colors.dim() == 2 && colors.size(0) == R
                    && colors.size(1) == NUM_CHANNELS,
                "colors must have shape [segments, 3]");
    TORCH_CHECK(!per_vertex || colors_b.sizes() == colors.sizes(),
                "a per-vertex colour needs colors_b of shape [segments, 3]");
  }

  c10::cuda::CUDAGuard device_guard(points.device());

  // The two flags select one of the three render kernels.
  const RenderMode mode = record_buckets ? RenderMode::Training
      : (render_aux ? RenderMode::EvalWithAux : RenderMode::EvalColorOnly);

  const int P = eval_route ? static_cast<int>(source_segments.size(0))
                           : static_cast<int>(R);
  const int H = image_height;
  const int W = image_width;

  auto float_opts = points.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor radii = torch::full({P}, 0, points.options().dtype(torch::kInt32));
  
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  // Two auxiliary channels: depth and alpha.
  torch::Tensor out_aux = render_aux
      ? torch::full({2, H, W}, 0.0, float_opts)
      : torch::empty({0}, float_opts);

  const CudaRasterizer::VisibleSVoronoiInput visible_svoronoi{
      eval_route ? source_segments.data_ptr<int64_t>() : nullptr,
      eval_route ? sv_sites.data_ptr<float>() : nullptr,
      eval_route ? sv_colors.data_ptr<float>() : nullptr,
      eval_route ? sv_log_tau.data_ptr<float>() : nullptr};

  const int rendered = CudaRasterizer::Rasterizer::forward(
	geomFunc,
	binningFunc,
	imgFunc,
	P,
	background.contiguous().data_ptr<float>(),
	W, H,
	points.contiguous().data_ptr<float>(),
	uni.contiguous().data_ptr<float>(),
	w_aa_px,
	eval_route ? nullptr : colors.contiguous().data_ptr<float>(),
	eval_route || !per_vertex ? nullptr
	                          : colors_b.contiguous().data_ptr<float>(),
	amplitudes.contiguous().data_ptr<float>(),
	viewmatrix.contiguous().data_ptr<float>(),
	projmatrix.contiguous().data_ptr<float>(),
	campos.contiguous().data_ptr<float>(),
	mode,
	color_mode,
	out_color.contiguous().data_ptr<float>(),
	render_aux ? out_aux.contiguous().data_ptr<float>() : nullptr,
	radii.contiguous().data_ptr<int>(),
	eval_route ? &visible_svoronoi : nullptr,
	kernel,
	static_cast<BetaExtent>(beta_extent_value),
	shaped ? kernel_shape.contiguous().data_ptr<float>() : nullptr);
  return std::make_tuple(rendered, out_color, out_aux, radii, geomBuffer,
                         binningBuffer, imgBuffer);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
RasterizeSegmentsBackwardCUDA(
	const torch::Tensor& background,
	const torch::Tensor& points,
	const torch::Tensor& uni,
	const torch::Tensor& amplitudes,
	const torch::Tensor& colors,
	const torch::Tensor& colors_b,
	const int color_mode_value,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& campos,
	const float tan_fovx,
	const float tan_fovy,
	const torch::Tensor& dL_dcolor,
	const torch::Tensor& dL_daux,
	const int num_rendered,
	const torch::Tensor& geom_buffer,
	const torch::Tensor& binning_buffer,
	const torch::Tensor& image_buffer,
	const int kernel_value,
	const torch::Tensor& kernel_shape)
{
  // The training route renders every segment, so P is the segment count.
  const int P = uni.size(0);
  const int H = dL_dcolor.size(1);
  const int W = dL_dcolor.size(2);
  TORCH_CHECK(dL_daux.dim() == 3 && dL_daux.size(0) == 2
                  && dL_daux.size(1) == H && dL_daux.size(2) == W,
              "dL_daux must have shape [2, H, W]");
  const ColorMode color_mode = checkColorMode(color_mode_value);
  const bool per_vertex = color_mode == ColorMode::PerVertex;
  TORCH_CHECK(colors.numel() == NUM_CHANNELS * P,
              "colors must have shape [segments, 3]");
  TORCH_CHECK(!per_vertex || colors_b.sizes() == colors.sizes(),
              "a per-vertex colour needs colors_b of shape [segments, 3]");
  TORCH_CHECK(amplitudes.numel() == P,
              "amplitudes must hold one value for each segment");
  const KernelType kernel = checkKernel(kernel_value);
  checkKernelShape(kernel_shape, points, P, kernel);
  const int shape_params = CudaRasterizer::Rasterizer::shapeParams(kernel);

  auto options = points.options();
  torch::Tensor dL_dpoints = torch::zeros({2 * P, 3}, options);
  torch::Tensor dL_duni = torch::zeros({P, UNI_CHANNELS}, options);
  torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHANNELS}, options);
  // A per-segment colour has one colour adjoint.
  torch::Tensor dL_dcolors_b = per_vertex
      ? torch::zeros({P, NUM_CHANNELS}, options)
      : torch::empty({0}, options);
  torch::Tensor dL_damplitudes = torch::zeros({P, 1}, options);
  // The compact screen adjoints of the primitive-bucket backward.
  torch::Tensor dL_dscreen =
      torch::zeros({P, UNI_SCREEN_ADJOINTS}, options);
  // A kernel with a shape: dL/dgamma' and dL/dgamma of each segment, and the adjoint of its shape parameters.
  torch::Tensor dL_dshape_screen = shape_params > 0
      ? torch::zeros({P, UNI_SHAPE_ADJOINTS}, options)
      : torch::empty({0}, options);
  torch::Tensor dL_dkernel_shape = torch::zeros({P * shape_params}, options);

  if(P != 0)
  {  
	  CudaRasterizer::Rasterizer::backward(P, num_rendered,
	  background.contiguous().data_ptr<float>(),
	  W, H, 
	  points.contiguous().data_ptr<float>(),
	  uni.contiguous().data_ptr<float>(),
	  amplitudes.contiguous().data_ptr<float>(),
	  colors.contiguous().data_ptr<float>(),
	  per_vertex ? colors_b.contiguous().data_ptr<float>() : nullptr,
	  color_mode,
	  viewmatrix.contiguous().data_ptr<float>(),
	  campos.contiguous().data_ptr<float>(),
	  tan_fovx,
	  tan_fovy,
	  reinterpret_cast<char*>(geom_buffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binning_buffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(image_buffer.contiguous().data_ptr()),
	  dL_dcolor.contiguous().data_ptr<float>(),
	  dL_daux.contiguous().data_ptr<float>(),
	  dL_dpoints.contiguous().data_ptr<float>(),
	  dL_duni.contiguous().data_ptr<float>(),
	  dL_damplitudes.contiguous().data_ptr<float>(),
	  dL_dcolors.contiguous().data_ptr<float>(),
	  per_vertex ? dL_dcolors_b.contiguous().data_ptr<float>() : nullptr,
	  dL_dscreen.contiguous().data_ptr<float>(),
	  kernel,
	  shape_params > 0 ? dL_dshape_screen.contiguous().data_ptr<float>() : nullptr,
	  shape_params > 0 ? dL_dkernel_shape.contiguous().data_ptr<float>() : nullptr
	  );
  }

  return std::make_tuple(
      dL_dpoints, dL_duni, dL_damplitudes, dL_dcolors, dL_dcolors_b,
      dL_dkernel_shape);
}

std::tuple<torch::Tensor, torch::Tensor> ComputeRelocationCUDA(
	torch::Tensor& opacity_old,
	torch::Tensor& scale_old,
	torch::Tensor& N,
	torch::Tensor& binoms,
	const int n_max)
{
	const int P = opacity_old.size(0);
  
	torch::Tensor final_opacity = torch::full({P}, 0, opacity_old.options().dtype(torch::kFloat32));
	torch::Tensor final_scale = torch::full({3 * P}, 0, scale_old.options().dtype(torch::kFloat32));

	if(P != 0)
	{
		UTILS::ComputeRelocation(P,
			opacity_old.contiguous().data_ptr<float>(),
			scale_old.contiguous().data_ptr<float>(),
			N.contiguous().data_ptr<int>(),
			binoms.contiguous().data_ptr<float>(),
			n_max,
			final_opacity.contiguous().data_ptr<float>(),
			final_scale.contiguous().data_ptr<float>());
	}

	return std::make_tuple(final_opacity, final_scale);

}
