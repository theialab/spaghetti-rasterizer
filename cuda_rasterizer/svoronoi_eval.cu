#include "svoronoi_eval.h"
#include "svoronoi_eval_internal.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <tuple>

// Spherical Voronoi colour evaluators: differentiable for training, visible-only SV8 for eval.

namespace {

constexpr int kThreads = 256;
constexpr float kReferenceEpsilon = 1e-12f;
// Size bound for the per-thread site buffers.
constexpr int kMaxSites = 32;
constexpr int kVisibleReferenceSites = 8;
// Each primitive owns two points, A and B, in segment_points.
constexpr int kPointsPerPrimitive = 2;

__global__ void evalSVoronoiReferenceForwardKernel(
    const int64_t count,
    const int n_sites,
    const float* __restrict__ sites,
    const float* __restrict__ colors,
    const float* __restrict__ log_tau,
    const float* __restrict__ points,
    const float* __restrict__ campos,
    float* __restrict__ color) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (index >= count) {
    return;
  }

  const float vx = points[3 * index] - campos[0];
  const float vy = points[3 * index + 1] - campos[1];
  const float vz = points[3 * index + 2] - campos[2];
  const float view_length = sqrtf(vx * vx + vy * vy + vz * vz);
  const float view_scale = 1.0f / view_length;
  const float dx = vx * view_scale;
  const float dy = vy * view_scale;
  const float dz = vz * view_scale;

  const float* point_sites = sites + index * n_sites * 3;
  const float* point_colors = colors + index * n_sites * 3;
  const float* point_log_tau = log_tau + index * n_sites;
  float weight[kMaxSites];
  float max_logit = -1.0e30f;
  for (int k = 0; k < n_sites; ++k) {
    const float sx = point_sites[3 * k];
    const float sy = point_sites[3 * k + 1];
    const float sz = point_sites[3 * k + 2];
    const float site_length = sqrtf(sx * sx + sy * sy + sz * sz);
    const float site_scale = 1.0f / fmaxf(site_length, kReferenceEpsilon);
    const float ex = sx * site_scale - dx;
    const float ey = sy * site_scale - dy;
    const float ez = sz * site_scale - dz;
    const float squared_distance = ex * ex + ey * ey + ez * ez;
    const float distance = sqrtf(squared_distance);
    const float logit = -expf(point_log_tau[k]) * distance;
    weight[k] = logit;
    max_logit = fmaxf(max_logit, logit);
  }

  float weight_sum = 0.0f;
  for (int k = 0; k < n_sites; ++k) {
    const float value = expf(weight[k] - max_logit);
    weight[k] = value;
    weight_sum += value;
  }
  const float inverse_sum = 1.0f / weight_sum;
  float feature[3] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < n_sites; ++k) {
    const float w = weight[k] * inverse_sum;
    feature[0] += w * point_colors[3 * k];
    feature[1] += w * point_colors[3 * k + 1];
    feature[2] += w * point_colors[3 * k + 2];
  }
  #pragma unroll
  for (int channel = 0; channel < 3; ++channel) {
    color[3 * index + channel] = fmaxf(feature[channel] + 0.5f, 0.0f);
  }
}

// One 8-thread group per endpoint and one SV site per thread, with subwarp shuffle reductions.
__global__ void evalVisibleSVoronoiReference8SubwarpKernel(
    const int P,
    const uint32_t* __restrict__ tiles_touched,
    const int64_t* __restrict__ source_segments,
    const float* __restrict__ sites,
    const float* __restrict__ colors,
    const float* __restrict__ log_tau,
    const float* __restrict__ segment_points,
    const float* __restrict__ campos,
    float* __restrict__ rgb_a,
    float* __restrict__ rgb_b) {
  constexpr int kGroupWidth = kVisibleReferenceSites;
  const int lane = threadIdx.x & (kGroupWidth - 1);
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t output_index = thread_index / kGroupWidth;
  if (output_index >= 2LL * P) {
    return;
  }

  const int segment = static_cast<int>(output_index >> 1);
  unsigned group_mask = __activemask();
  uint32_t touched = 0;
  if (lane == 0) {
    touched = tiles_touched[segment];
  }
  touched = __shfl_sync(group_mask, touched, 0, kGroupWidth);
  if (touched == 0) {
    return;
  }

  group_mask = __activemask();
  const int endpoint = static_cast<int>(output_index & 1);
  int64_t vertex = 0;
  float dx = 0.0f;
  float dy = 0.0f;
  float dz = 0.0f;
  if (lane == 0) {
    const int64_t source_segment = source_segments[segment];
    // Primitive source_segment owns the table entries 2 source_segment and 2 source_segment + 1.
    vertex = 2 * source_segment + endpoint;
    const int point_index =
        kPointsPerPrimitive * static_cast<int>(source_segment) + endpoint;
    const float* point = segment_points + 3LL * point_index;
    const float vx = point[0] - campos[0];
    const float vy = point[1] - campos[1];
    const float vz = point[2] - campos[2];
    const float view_length = sqrtf(vx * vx + vy * vy + vz * vz);
    const float view_scale = 1.0f / fmaxf(
        view_length, kReferenceEpsilon);
    dx = vx * view_scale;
    dy = vy * view_scale;
    dz = vz * view_scale;
  }
  vertex = __shfl_sync(group_mask, vertex, 0, kGroupWidth);
  dx = __shfl_sync(group_mask, dx, 0, kGroupWidth);
  dy = __shfl_sync(group_mask, dy, 0, kGroupWidth);
  dz = __shfl_sync(group_mask, dz, 0, kGroupWidth);

  const int64_t site_index = vertex * kGroupWidth + lane;
  const float sx = sites[3 * site_index];
  const float sy = sites[3 * site_index + 1];
  const float sz = sites[3 * site_index + 2];
  const float site_length = sqrtf(sx * sx + sy * sy + sz * sz);
  const float site_scale = 1.0f / fmaxf(
      site_length, kReferenceEpsilon);
  const float ex = sx * site_scale - dx;
  const float ey = sy * site_scale - dy;
  const float ez = sz * site_scale - dz;
  const float squared_distance = ex * ex + ey * ey + ez * ez;
  const float distance = sqrtf(fmaxf(
      squared_distance, kReferenceEpsilon));
  const float logit = __fmul_rn(-expf(log_tau[site_index]), distance);

  float max_logit = logit;
  #pragma unroll
  for (int offset = kGroupWidth / 2; offset > 0; offset >>= 1) {
    max_logit = fmaxf(max_logit, __shfl_down_sync(
        group_mask, max_logit, offset, kGroupWidth));
  }
  max_logit = __shfl_sync(group_mask, max_logit, 0, kGroupWidth);

  const float value = expf(logit - max_logit);
  float weight_sum = value;
  #pragma unroll
  for (int offset = kGroupWidth / 2; offset > 0; offset >>= 1) {
    weight_sum += __shfl_down_sync(
        group_mask, weight_sum, offset, kGroupWidth);
  }
  weight_sum = __shfl_sync(group_mask, weight_sum, 0, kGroupWidth);
  const float inverse_sum = 1.0f / weight_sum;
  const float weight = value * inverse_sum;
  const float color_r = colors[3 * site_index];
  const float color_g = colors[3 * site_index + 1];
  const float color_b = colors[3 * site_index + 2];

  float feature_r = weight * color_r;
  float feature_g = weight * color_g;
  float feature_b = weight * color_b;
  #pragma unroll
  for (int offset = kGroupWidth / 2; offset > 0; offset >>= 1) {
    feature_r += __shfl_down_sync(
        group_mask, feature_r, offset, kGroupWidth);
    feature_g += __shfl_down_sync(
        group_mask, feature_g, offset, kGroupWidth);
    feature_b += __shfl_down_sync(
        group_mask, feature_b, offset, kGroupWidth);
  }

  if (lane == 0) {
    float* output = endpoint == 0
        ? rgb_a + 3LL * segment
        : rgb_b + 3LL * segment;
    output[0] = fmaxf(feature_r + 0.5f, 0.0f);
    output[1] = fmaxf(feature_g + 0.5f, 0.0f);
    output[2] = fmaxf(feature_b + 0.5f, 0.0f);
  }
}

// SV8 colour at the segment midpoint, in the operation order of evalSVoronoiReferenceForwardKernel.
__global__ void evalVisibleSVoronoiReference8MidpointKernel(
    const int P,
    const int n_sites,
    const uint32_t* __restrict__ tiles_touched,
    const int64_t* __restrict__ source_segments,
    const float* __restrict__ sites,
    const float* __restrict__ colors,
    const float* __restrict__ log_tau,
    const float* __restrict__ segment_points,
    const float* __restrict__ campos,
    float* __restrict__ rgb_a) {
  const int64_t output_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output_index >= static_cast<int64_t>(P)) {
    return;
  }

  const int segment = static_cast<int>(output_index);
  if (tiles_touched[segment] == 0) {
    return;
  }

  const int64_t source_segment = source_segments[segment];
  const int point_index = kPointsPerPrimitive * static_cast<int>(source_segment);
  const float* point_a = segment_points + 3LL * point_index;
  const float* point_b = segment_points + 3LL * (point_index + 1);
  // Add, then halve, as torch does: this order sets the rounding of the midpoint.
  const float mid_x = 0.5f * (point_a[0] + point_b[0]);
  const float mid_y = 0.5f * (point_a[1] + point_b[1]);
  const float mid_z = 0.5f * (point_a[2] + point_b[2]);

  const float vx = mid_x - campos[0];
  const float vy = mid_y - campos[1];
  const float vz = mid_z - campos[2];
  const float view_length = sqrtf(vx * vx + vy * vy + vz * vz);
  const float view_scale = 1.0f / view_length;
  const float dx = vx * view_scale;
  const float dy = vy * view_scale;
  const float dz = vz * view_scale;

  const float* point_sites = sites + source_segment * n_sites * 3;
  const float* point_colors = colors + source_segment * n_sites * 3;
  const float* point_log_tau = log_tau + source_segment * n_sites;
  float weight[kMaxSites];
  float max_logit = -1.0e30f;
  for (int k = 0; k < n_sites; ++k) {
    const float sx = point_sites[3 * k];
    const float sy = point_sites[3 * k + 1];
    const float sz = point_sites[3 * k + 2];
    const float site_length = sqrtf(sx * sx + sy * sy + sz * sz);
    const float site_scale = 1.0f / fmaxf(site_length, kReferenceEpsilon);
    const float ex = sx * site_scale - dx;
    const float ey = sy * site_scale - dy;
    const float ez = sz * site_scale - dz;
    const float squared_distance = ex * ex + ey * ey + ez * ez;
    const float distance = sqrtf(squared_distance);
    const float logit = -expf(point_log_tau[k]) * distance;
    weight[k] = logit;
    max_logit = fmaxf(max_logit, logit);
  }

  float weight_sum = 0.0f;
  for (int k = 0; k < n_sites; ++k) {
    const float value = expf(weight[k] - max_logit);
    weight[k] = value;
    weight_sum += value;
  }
  const float inverse_sum = 1.0f / weight_sum;
  float feature[3] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < n_sites; ++k) {
    const float w = weight[k] * inverse_sum;
    feature[0] += w * point_colors[3 * k];
    feature[1] += w * point_colors[3 * k + 1];
    feature[2] += w * point_colors[3 * k + 2];
  }
  #pragma unroll
  for (int channel = 0; channel < 3; ++channel)
    rgb_a[3LL * segment + channel] = fmaxf(feature[channel] + 0.5f, 0.0f);
}

__global__ void evalSVoronoiReferenceBackwardKernel(
    const int64_t count,
    const int n_sites,
    const float* __restrict__ grad_color,
    const float* __restrict__ sites,
    const float* __restrict__ colors,
    const float* __restrict__ log_tau,
    const float* __restrict__ points,
    const float* __restrict__ campos,
    float* __restrict__ grad_sites,
    float* __restrict__ grad_colors,
    float* __restrict__ grad_log_tau,
    float* __restrict__ grad_points) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (index >= count) {
    return;
  }

  const float vx = points[3 * index] - campos[0];
  const float vy = points[3 * index + 1] - campos[1];
  const float vz = points[3 * index + 2] - campos[2];
  const float view_length = sqrtf(vx * vx + vy * vy + vz * vz);
  const float view_scale = 1.0f / view_length;
  const float dx = vx * view_scale;
  const float dy = vy * view_scale;
  const float dz = vz * view_scale;

  const float* point_sites = sites + index * n_sites * 3;
  const float* point_colors = colors + index * n_sites * 3;
  const float* point_log_tau = log_tau + index * n_sites;
  float weight[kMaxSites];
  float max_logit = -1.0e30f;
  for (int k = 0; k < n_sites; ++k) {
    const float sx = point_sites[3 * k];
    const float sy = point_sites[3 * k + 1];
    const float sz = point_sites[3 * k + 2];
    const float site_length = sqrtf(sx * sx + sy * sy + sz * sz);
    const float site_scale = 1.0f / fmaxf(site_length, kReferenceEpsilon);
    const float ex = sx * site_scale - dx;
    const float ey = sy * site_scale - dy;
    const float ez = sz * site_scale - dz;
    const float squared_distance = ex * ex + ey * ey + ez * ez;
    const float distance = sqrtf(squared_distance);
    const float logit = -expf(point_log_tau[k]) * distance;
    weight[k] = logit;
    max_logit = fmaxf(max_logit, logit);
  }

  float weight_sum = 0.0f;
  for (int k = 0; k < n_sites; ++k) {
    const float value = expf(weight[k] - max_logit);
    weight[k] = value;
    weight_sum += value;
  }
  const float inverse_sum = 1.0f / weight_sum;
  float feature[3] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < n_sites; ++k) {
    const float w = weight[k] * inverse_sum;
    weight[k] = w;
    feature[0] += w * point_colors[3 * k];
    feature[1] += w * point_colors[3 * k + 1];
    feature[2] += w * point_colors[3 * k + 2];
  }

  float grad_feature[3];
  #pragma unroll
  for (int channel = 0; channel < 3; ++channel) {
    grad_feature[channel] = feature[channel] + 0.5f >= 0.0f
        ? grad_color[3 * index + channel]
        : 0.0f;
  }

  float color_dot[kMaxSites];
  float weighted_dot = 0.0f;
  for (int k = 0; k < n_sites; ++k) {
    color_dot[k] = grad_feature[0] * point_colors[3 * k]
        + grad_feature[1] * point_colors[3 * k + 1]
        + grad_feature[2] * point_colors[3 * k + 2];
    weighted_dot += weight[k] * color_dot[k];
  }

  float* point_grad_sites = grad_sites == nullptr
      ? nullptr : grad_sites + index * n_sites * 3;
  float* point_grad_colors = grad_colors == nullptr
      ? nullptr : grad_colors + index * n_sites * 3;
  float* point_grad_log_tau = grad_log_tau == nullptr
      ? nullptr : grad_log_tau + index * n_sites;
  float grad_dx = 0.0f;
  float grad_dy = 0.0f;
  float grad_dz = 0.0f;
  for (int k = 0; k < n_sites; ++k) {
    const float w = weight[k];
    if (point_grad_colors != nullptr) {
      point_grad_colors[3 * k] = w * grad_feature[0];
      point_grad_colors[3 * k + 1] = w * grad_feature[1];
      point_grad_colors[3 * k + 2] = w * grad_feature[2];
    }

    const float grad_logit = w * (color_dot[k] - weighted_dot);
    const float sx = point_sites[3 * k];
    const float sy = point_sites[3 * k + 1];
    const float sz = point_sites[3 * k + 2];
    const float site_length = sqrtf(sx * sx + sy * sy + sz * sz);
    const float site_scale = 1.0f / fmaxf(site_length, kReferenceEpsilon);
    const float mux = sx * site_scale;
    const float muy = sy * site_scale;
    const float muz = sz * site_scale;
    const float ex = mux - dx;
    const float ey = muy - dy;
    const float ez = muz - dz;
    const float squared_distance = ex * ex + ey * ey + ez * ez;
    const float distance = sqrtf(squared_distance);
    const float tau = expf(point_log_tau[k]);
    if (point_grad_log_tau != nullptr) {
      point_grad_log_tau[k] = -tau * distance * grad_logit;
    }
    // Only this divisor takes the epsilon guard; the forward uses the raw distance.
    const float safe_distance = fmaxf(distance, kReferenceEpsilon);
    const float scale = -tau * grad_logit / safe_distance;
    const float grad_mux = scale * ex;
    const float grad_muy = scale * ey;
    const float grad_muz = scale * ez;
    if (point_grad_sites != nullptr) {
      if (site_length >= kReferenceEpsilon) {
        const float radial = mux * grad_mux + muy * grad_muy + muz * grad_muz;
        point_grad_sites[3 * k] = site_scale * (grad_mux - mux * radial);
        point_grad_sites[3 * k + 1] = site_scale * (grad_muy - muy * radial);
        point_grad_sites[3 * k + 2] = site_scale * (grad_muz - muz * radial);
      } else {
        point_grad_sites[3 * k] = site_scale * grad_mux;
        point_grad_sites[3 * k + 1] = site_scale * grad_muy;
        point_grad_sites[3 * k + 2] = site_scale * grad_muz;
      }
    }
    // diff = normalized_site - normalized_view.
    grad_dx -= grad_mux;
    grad_dy -= grad_muy;
    grad_dz -= grad_muz;
  }

  if (grad_points != nullptr) {
    const float radial = dx * grad_dx + dy * grad_dy + dz * grad_dz;
    grad_points[3 * index] = view_scale * (grad_dx - dx * radial);
    grad_points[3 * index + 1] = view_scale * (grad_dy - dy * radial);
    grad_points[3 * index + 2] = view_scale * (grad_dz - dz * radial);
  }
}

void checkTensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32,
              name, " must have dtype torch.float32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void checkReferenceInputs(
    const torch::Tensor& sites,
    const torch::Tensor& colors,
    const torch::Tensor& log_tau,
    const torch::Tensor& points,
    const torch::Tensor& campos) {
  checkTensor(sites, "sites");
  checkTensor(colors, "colors");
  checkTensor(log_tau, "log_tau");
  checkTensor(points, "points");
  checkTensor(campos, "campos");
  TORCH_CHECK(sites.get_device() == colors.get_device()
                  && sites.get_device() == log_tau.get_device()
                  && sites.get_device() == points.get_device()
                  && sites.get_device() == campos.get_device(),
              "all reference evaluator tensors must use one CUDA device");
  TORCH_CHECK(points.dim() >= 1 && points.size(-1) == 3,
              "points must have shape [..., 3]");
  TORCH_CHECK(sites.dim() == points.dim() + 1 && sites.size(-1) == 3,
              "sites must have shape [..., n_sites, 3]");
  TORCH_CHECK(colors.sizes() == sites.sizes(),
              "colors must have the same shape as sites");
  const int64_t n_sites = sites.size(-2);
  TORCH_CHECK(n_sites >= 1 && n_sites <= kMaxSites,
              "n_sites must be in [1, ", kMaxSites, "]");
  TORCH_CHECK(log_tau.dim() == points.dim()
                  && log_tau.size(-1) == n_sites,
              "log_tau must have shape [..., n_sites]");
  TORCH_CHECK(campos.dim() == 1 && campos.numel() == 3,
              "campos must have shape [3]");
  for (int64_t dimension = 0; dimension + 1 < points.dim(); ++dimension) {
    TORCH_CHECK(sites.size(dimension) == points.size(dimension),
                "sites and points must have equal leading dimensions");
    TORCH_CHECK(log_tau.size(dimension) == points.size(dimension),
                "log_tau and points must have equal leading dimensions");
  }
}

}  // namespace

void FORWARD::evalVisibleSVoronoiReference8(
    const int P,
    const uint32_t* tiles_touched,
    const int64_t* source_segments,
    const float* sites,
    const float* colors,
    const float* log_tau,
    const float* segment_points,
    const bool midpoint,
    const float* campos,
    float* rgb_a,
    float* rgb_b) {
  if (P <= 0) {
    return;
  }
  const int64_t count = 2LL * P;
  if (midpoint) {
    // The per-segment law writes one colour for each visible segment, into rgb_a alone.
    const int blocks = static_cast<int>((P + kThreads - 1) / kThreads);
    evalVisibleSVoronoiReference8MidpointKernel<<<blocks, kThreads>>>(
        P,
        kVisibleReferenceSites,
        tiles_touched,
        source_segments,
        sites,
        colors,
        log_tau,
        segment_points,
        campos,
        rgb_a);
  } else {
    const int64_t threads = count * kVisibleReferenceSites;
    const int blocks = static_cast<int>(
        (threads + kThreads - 1) / kThreads);
    evalVisibleSVoronoiReference8SubwarpKernel<<<blocks, kThreads>>>(
        P,
        tiles_touched,
        source_segments,
        sites,
        colors,
        log_tau,
        segment_points,
        campos,
        rgb_a,
        rgb_b);
  }
}

torch::Tensor evalSVoronoiReferenceForwardCUDA(
    const torch::Tensor& sites,
    const torch::Tensor& colors,
    const torch::Tensor& log_tau,
    const torch::Tensor& points,
    const torch::Tensor& campos) {
  checkReferenceInputs(sites, colors, log_tau, points, campos);
  c10::cuda::CUDAGuard guard(sites.device());
  auto color = torch::empty_like(points);
  const int64_t count = points.numel() / 3;
  if (count == 0) {
    return color;
  }
  const int n_sites = static_cast<int>(sites.size(-2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(sites.get_device());
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  evalSVoronoiReferenceForwardKernel<<<blocks, kThreads, 0, stream>>>(
      count, n_sites, sites.data_ptr<float>(), colors.data_ptr<float>(),
      log_tau.data_ptr<float>(), points.data_ptr<float>(),
      campos.data_ptr<float>(), color.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return color;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
evalSVoronoiReferenceBackwardCUDA(
    const torch::Tensor& grad_color,
    const torch::Tensor& sites,
    const torch::Tensor& colors,
    const torch::Tensor& log_tau,
    const torch::Tensor& points,
    const torch::Tensor& campos,
    const bool need_sites,
    const bool need_colors,
    const bool need_log_tau,
    const bool need_points) {
  checkReferenceInputs(sites, colors, log_tau, points, campos);
  checkTensor(grad_color, "grad_color");
  TORCH_CHECK(grad_color.sizes() == points.sizes(),
              "grad_color must have the same shape as points");
  TORCH_CHECK(grad_color.get_device() == sites.get_device(),
              "grad_color must use the reference evaluator CUDA device");
  c10::cuda::CUDAGuard guard(sites.device());
  auto grad_sites = need_sites ? torch::empty_like(sites)
                               : torch::empty({0}, sites.options());
  auto grad_colors = need_colors ? torch::empty_like(colors)
                                 : torch::empty({0}, colors.options());
  auto grad_log_tau = need_log_tau ? torch::empty_like(log_tau)
                                   : torch::empty({0}, log_tau.options());
  auto grad_points = need_points ? torch::empty_like(points)
                                 : torch::empty({0}, points.options());
  const int64_t count = points.numel() / 3;
  if (count == 0
      || (!need_sites && !need_colors && !need_log_tau && !need_points)) {
    return {grad_sites, grad_colors, grad_log_tau, grad_points};
  }
  const int n_sites = static_cast<int>(sites.size(-2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(sites.get_device());
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  evalSVoronoiReferenceBackwardKernel<<<blocks, kThreads, 0, stream>>>(
      count, n_sites, grad_color.data_ptr<float>(), sites.data_ptr<float>(),
      colors.data_ptr<float>(), log_tau.data_ptr<float>(),
      points.data_ptr<float>(), campos.data_ptr<float>(),
      need_sites ? grad_sites.data_ptr<float>() : nullptr,
      need_colors ? grad_colors.data_ptr<float>() : nullptr,
      need_log_tau ? grad_log_tau.data_ptr<float>() : nullptr,
      need_points ? grad_points.data_ptr<float>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_sites, grad_colors, grad_log_tau, grad_points};
}
