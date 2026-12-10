#include "symmetric_congruence.h"

#include "config.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <tuple>

namespace {

constexpr int kThreads = 256;

// Payload of one primitive: quaternion with column 0 on the along axis, scales, s3d^2, amplitude.
__device__ __noinline__ void packPointReferencePayload(
    const float* q,
    const float* log_s,
    const float filter_variance,
    const float opacity_logit,
    const float peak_alpha,
    const float* point_a,
    const float* point_b,
    float* out,
    float* amplitude) {
  // Not inlined, because an inlined copy can change the float32 contraction of this body.
  const float q0 = q[0];
  const float q1 = q[1];
  const float q2 = q[2];
  const float q3 = q[3];
  const float norm = sqrtf(
      q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
  const float inverse_norm = 1.0f / fmaxf(norm, 1.0e-12f);
  const float w = q0 * inverse_norm;
  const float x = q1 * inverse_norm;
  const float y = q2 * inverse_norm;
  const float z = q3 * inverse_norm;

  // Rotation matrix of the unit quaternion (w, x, y, z).
  const float r00 = 1.0f - 2.0f * (y * y + z * z);
  const float r01 = 2.0f * (x * y - w * z);
  const float r02 = 2.0f * (x * z + w * y);
  const float r10 = 2.0f * (x * y + w * z);
  const float r11 = 1.0f - 2.0f * (x * x + z * z);
  const float r12 = 2.0f * (y * z - w * x);
  const float r20 = 2.0f * (x * z - w * y);
  const float r21 = 2.0f * (y * z + w * x);
  const float r22 = 1.0f - 2.0f * (x * x + y * y);

  const float s0 = expf(log_s[0]);
  const float s1 = expf(log_s[1]);
  const float s2 = expf(log_s[2]);

  // The along axis has the largest |R^T (B - A)| component, and a tie takes the lower axis.
  const float direction_x = point_b[0] - point_a[0];
  const float direction_y = point_b[1] - point_a[1];
  const float direction_z = point_b[2] - point_a[2];
  const float local_x = fabsf(direction_x * r00 + direction_y * r10 + direction_z * r20);
  const float local_y = fabsf(direction_x * r01 + direction_y * r11 + direction_z * r21);
  const float local_z = fabsf(direction_x * r02 + direction_y * r12 + direction_z * r22);
  int along = 0;
  if (local_y > local_x) {
    along = 1;
  }
  if (local_z > fmaxf(local_x, local_y)) {
    along = 2;
  }
  // q (x) p, p = (1, 0, 0, 0), (1, 1, 1, 1) / 2 or (1, -1, -1, -1) / 2, cycles column along to 0.
  const float pw = along == 0 ? 1.0f : 0.5f;
  const float pv = along == 0 ? 0.0f : (along == 1 ? 0.5f : -0.5f);
  out[0] = w * pw - x * pv - y * pv - z * pv;
  out[1] = w * pv + x * pw + y * pv - z * pv;
  out[2] = w * pv - x * pv + y * pw + z * pv;
  out[3] = w * pv + x * pv - y * pv + z * pw;
  out[4] = along == 0 ? s0 : (along == 1 ? s1 : s2);
  out[5] = along == 0 ? s1 : (along == 1 ? s2 : s0);
  out[6] = along == 0 ? s2 : (along == 1 ? s0 : s1);
  out[7] = filter_variance;

  const float theta = 1.0f / (1.0f + expf(-opacity_logit));
  // Vol3DGS peak density; the preprocess multiplies it by the amplitude factor K of the filters.
  *amplitude = -log1pf(-peak_alpha * theta);
}

__global__ void fusedPointReferencePayloadKernel(
    const int64_t count,
    const float* __restrict__ vertices,
    const float* __restrict__ quaternion,
    const float* __restrict__ log_scales,
    const float* __restrict__ filter_variance,
    const float* __restrict__ opacity_logit,
    const float peak_alpha,
    float* __restrict__ uni,
    float* __restrict__ amplitude) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (index >= count) {
    return;
  }
  const float* points = vertices + 6 * index;
  packPointReferencePayload(
      quaternion + 4 * index,
      log_scales + 3 * index,
      filter_variance[index],
      opacity_logit[index],
      peak_alpha,
      points,
      points + 3,
      uni + UNI_CHANNELS * index,
      amplitude + index);
}

__device__ __forceinline__ float pointVisibilityPlaneValue(
    const float x,
    const float y,
    const float z,
    const float* __restrict__ projection,
    const int column,
    const float sign,
    const float pad) {
  const float nx = sign * projection[column] + pad * projection[3];
  const float ny = sign * projection[4 + column] + pad * projection[7];
  const float nz = sign * projection[8 + column] + pad * projection[11];
  const float nw = sign * projection[12 + column] + pad * projection[15];
  return x * nx + y * ny + z * nz + nw;
}

__global__ void fusedPointReferenceVisibilityKernel(
    const int64_t count,
    const float* __restrict__ control_points,
    const float* __restrict__ log_scales,
    const float* __restrict__ projection,
    const float support_scale,
    const float pad_x,
    const float pad_y,
    bool* __restrict__ visible) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (index >= count) {
    return;
  }

  const float* points = control_points + 6 * index;
  const float center_x = 0.5f * (points[0] + points[3]);
  const float center_y = 0.5f * (points[1] + points[4]);
  const float center_z = 0.5f * (points[2] + points[5]);

  // The bounding sphere holds both vertices; a point has half_length zero.
  const float span_x = points[3] - points[0];
  const float span_y = points[4] - points[1];
  const float span_z = points[5] - points[2];
  const float half_length = 0.5f * sqrtf(
      span_x * span_x + span_y * span_y + span_z * span_z);

  const float* log_scale = log_scales + 3 * index;
  const float scale_x = expf(log_scale[0]);
  const float scale_y = expf(log_scale[1]);
  const float scale_z = expf(log_scale[2]);
  float maximum_scale = scale_x;
  maximum_scale = maximum_scale >= scale_y ? maximum_scale : scale_y;
  maximum_scale = maximum_scale >= scale_z ? maximum_scale : scale_z;
  const float radius = half_length + support_scale * maximum_scale;

  bool inside_side_planes = true;
  bool finite = isfinite(center_x) && isfinite(center_y)
      && isfinite(center_z) && isfinite(half_length) && isfinite(scale_x)
      && isfinite(scale_y) && isfinite(scale_z) && isfinite(radius);
#pragma unroll
  for (int side = 0; side < 4; ++side) {
    const int column = side < 2 ? 0 : 1;
    const float sign = (side & 1) ? -1.0f : 1.0f;
    const float pad = side < 2 ? pad_x : pad_y;
    const float nx = sign * projection[column] + pad * projection[3];
    const float ny = sign * projection[4 + column] + pad * projection[7];
    const float nz = sign * projection[8 + column] + pad * projection[11];
    const float signed_distance = pointVisibilityPlaneValue(
        center_x, center_y, center_z, projection, column, sign, pad);
    const float support = radius * sqrtf(nx * nx + ny * ny + nz * nz);
    const float roundoff_pad = 1.0e-6f * fmaxf(
        1.0f, fabsf(signed_distance) + support);
    finite = finite && isfinite(signed_distance) && isfinite(support);
    inside_side_planes = inside_side_planes
        && signed_distance + support >= -roundoff_pad;
  }

  const float w_x = projection[3];
  const float w_y = projection[7];
  const float w_z = projection[11];
  const float clip_w = center_x * w_x + center_y * w_y
      + center_z * w_z + projection[15];
  const float clip_w_support = radius
      * sqrtf(w_x * w_x + w_y * w_y + w_z * w_z);
  const float depth_roundoff_pad = 1.0e-6f * fmaxf(
      1.0f, fabsf(clip_w) + clip_w_support);
  finite = finite && isfinite(clip_w) && isfinite(clip_w_support);
  const bool certain_positive_w =
      clip_w - clip_w_support > 1.0e-3f + depth_roundoff_pad;
  visible[index] = !finite || !certain_positive_w || inside_side_planes;
}

void checkTensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32,
              name, " must have dtype torch.float32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// The peak-alpha cap of the density law.
void checkPointReferencePeakAlpha(const double peak_alpha) {
  TORCH_CHECK(std::isfinite(peak_alpha) && peak_alpha > 0.0
                  && peak_alpha <= 0.99,
              "peak_alpha must be in (0, 0.99]");
}

void checkPointReferenceInputs(
    const torch::Tensor& vertices,
    const torch::Tensor& quaternion,
    const torch::Tensor& log_scales,
    const torch::Tensor& filter_variance,
    const torch::Tensor& opacity_logit) {
  checkTensor(vertices, "vertices");
  checkTensor(quaternion, "quaternion");
  checkTensor(log_scales, "log_scales");
  checkTensor(filter_variance, "filter_variance");
  checkTensor(opacity_logit, "opacity_logit");
  const auto device = quaternion.get_device();
  TORCH_CHECK(vertices.get_device() == device
                  && log_scales.get_device() == device
                  && filter_variance.get_device() == device
                  && opacity_logit.get_device() == device,
              "point-reference inputs must be on the same CUDA device");
  TORCH_CHECK(quaternion.dim() == 2 && quaternion.size(1) == 4,
              "quaternion must have shape [N, 4]");
  TORCH_CHECK(log_scales.dim() == 2 && log_scales.size(1) == 3,
              "log_scales must have shape [N, 3]");
  TORCH_CHECK(filter_variance.dim() == 1,
              "filter_variance must have shape [N]");
  TORCH_CHECK(opacity_logit.dim() == 1,
              "opacity_logit must have shape [N]");
  const int64_t count = quaternion.size(0);
  TORCH_CHECK(vertices.dim() == 3 && vertices.size(0) == count
                  && vertices.size(1) == 2 && vertices.size(2) == 3,
              "vertices must have shape [N, 2, 3]");
  TORCH_CHECK(log_scales.size(0) == count
                  && filter_variance.size(0) == count
                  && opacity_logit.size(0) == count,
              "point-reference inputs must have the same batch size");
}

void checkPointReferenceVisibilityInputs(
    const torch::Tensor& control_points,
    const torch::Tensor& log_scales,
    const torch::Tensor& projection,
    const double support_scale,
    const int64_t width,
    const int64_t height,
    const double pixel_pad) {
  checkTensor(control_points, "control_points");
  checkTensor(log_scales, "log_scales");
  checkTensor(projection, "projection");
  TORCH_CHECK(log_scales.get_device() == control_points.get_device()
                  && projection.get_device() == control_points.get_device(),
              "point visibility inputs must be on the same CUDA device");
  TORCH_CHECK(control_points.dim() == 3 && control_points.size(1) == 2
                  && control_points.size(2) == 3,
              "control_points must have shape [N, 2, 3]");
  TORCH_CHECK(log_scales.dim() == 3
                  && log_scales.size(0) == control_points.size(0)
                  && log_scales.size(1) == 1 && log_scales.size(2) == 3,
              "log_scales must have shape [N, 1, 3]");
  TORCH_CHECK(projection.dim() == 2 && projection.size(0) == 4
                  && projection.size(1) == 4,
              "projection must have shape [4, 4]");
  TORCH_CHECK(std::isfinite(support_scale) && support_scale >= 2.0,
              "support_scale must be finite and at least two");
  TORCH_CHECK(width > 0 && height > 0,
              "image dimensions must be positive");
  TORCH_CHECK(std::isfinite(pixel_pad) && pixel_pad >= 0.0,
              "pixel_pad must be finite and nonnegative");
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor>
fusedPointReferencePayloadCUDA(
    const torch::Tensor& vertices,
    const torch::Tensor& quaternion,
    const torch::Tensor& log_scales,
    const torch::Tensor& filter_variance,
    const torch::Tensor& opacity_logit,
    const double peak_alpha) {
  checkPointReferenceInputs(
      vertices, quaternion, log_scales, filter_variance, opacity_logit);
  checkPointReferencePeakAlpha(peak_alpha);
  c10::cuda::CUDAGuard guard(quaternion.device());
  const int64_t count = quaternion.size(0);
  auto storage = torch::empty(
      {(UNI_CHANNELS + 1) * count}, quaternion.options());
  auto uni = storage.narrow(0, 0, UNI_CHANNELS * count)
                 .view({count, UNI_CHANNELS});
  auto amplitude = storage.narrow(0, UNI_CHANNELS * count, count)
                       .view({count, 1});
  if (count == 0) {
    return {uni, amplitude};
  }
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(
      quaternion.get_device());
  fusedPointReferencePayloadKernel<<<blocks, kThreads, 0, stream>>>(
      count, vertices.data_ptr<float>(),
      quaternion.data_ptr<float>(), log_scales.data_ptr<float>(),
      filter_variance.data_ptr<float>(),
      opacity_logit.data_ptr<float>(),
      static_cast<float>(peak_alpha),
      uni.data_ptr<float>(), amplitude.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {uni, amplitude};
}

torch::Tensor fusedPointReferenceVisibilityCUDA(
    const torch::Tensor& control_points,
    const torch::Tensor& log_scales,
    const torch::Tensor& projection,
    const double support_scale,
    const int64_t width,
    const int64_t height,
    const double pixel_pad) {
  checkPointReferenceVisibilityInputs(
      control_points, log_scales, projection, support_scale,
      width, height, pixel_pad);
  c10::cuda::CUDAGuard guard(control_points.device());
  const int64_t count = control_points.size(0);
  auto visible = torch::empty(
      {count}, control_points.options().dtype(torch::kBool));
  if (count == 0) {
    return visible;
  }
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  const float pad_x = 1.0f + 2.0f * static_cast<float>(pixel_pad)
      / static_cast<float>(width);
  const float pad_y = 1.0f + 2.0f * static_cast<float>(pixel_pad)
      / static_cast<float>(height);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(
      control_points.get_device());
  fusedPointReferenceVisibilityKernel<<<blocks, kThreads, 0, stream>>>(
      count, control_points.data_ptr<float>(), log_scales.data_ptr<float>(),
      projection.data_ptr<float>(), static_cast<float>(support_scale),
      pad_x, pad_y, visible.data_ptr<bool>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return visible;
}
