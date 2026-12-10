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

#include "forward.h"
#include "auxiliary.h"
#include "kernels/gaussian.cuh"
#include "kernels/beta.cuh"
#include <cooperative_groups.h>
#include <type_traits>
namespace cg = cooperative_groups;

// Outline record of one binned segment; not inlined, so it cannot change the float32 code of preprocessCUDA.
static __device__ __noinline__ TileOutline tileOutlineRecord(const float2 a_img, const float2 b_img, const float2 e,
	const float2 u_norm, const float k, const float g_max, const float c00, const float c01, const float c11,
	const float c3_00, const float c3_01, const float c3_11, const float ratio_a, const float ratio_b,
	const float cutoff_q2, const float p_along, const float beta, const int W, const int H)
{
	// Station conics c_X = g_X^2 c_3 + beta I at both ends, half widths w_X = k sqrt(n^T c_X n), end lengths
	// and a float32 margin, with beta = w_aa_px^2. A degenerate or nonfinite record keeps the rectangle.
	TileOutline o = {};
	const float e2 = e.x * e.x + e.y * e.y;
	const float L = sqrtf(e2);
	// det c_3 in float32, with the form of the colour-only record of the render.
	const float det3 = fmaxf(c3_00 * c3_11 - c3_01 * c3_01, 0.0f);
	const float tr3 = c3_00 + c3_11;
	// vf = c_f n / (n^T c_f n) of the midpoint conic.
	const float2 cf_n = {c00 * u_norm.x + c01 * u_norm.y, c01 * u_norm.x + c11 * u_norm.y};
	const float s_f = u_norm.x * cf_n.x + u_norm.y * cf_n.y;
	o.vf = {cf_n.x / s_f, cf_n.y / s_f};
	const float2 c3_n = {c3_00 * u_norm.x + c3_01 * u_norm.y, c3_01 * u_norm.x + c3_11 * u_norm.y};
	const float s_3 = u_norm.x * c3_n.x + u_norm.y * c3_n.y;
	// At each end: G = g^2, w = k sqrt(n^T c n), v = c n / (n^T c n) and kappa = k sqrt(det c / (n^T c n)) / L.
	const float g_end[2] = {ratio_a, ratio_b};
	float w[2], kappa[2];
	float2 v[2];
	for (int x = 0; x < 2; x++) {
		const float G = g_end[x] * g_end[x];
		const float s_x = G * s_3 + beta;
		const float det_x = G * G * det3 + G * beta * tr3 + beta * beta;
		w[x] = k * sqrtf(s_x);
		v[x] = {(G * c3_n.x + beta * u_norm.x) / s_x, (G * c3_n.y + beta * u_norm.y) / s_x};
		kappa[x] = k * sqrtf(det_x / s_x) / L;
	}
	o.wa = w[0];
	o.wb = w[1];
	o.va = v[0];
	o.vb = v[1];
	o.ka = kappa[0];
	o.kb = kappa[1];
	// Margin m = r R + 0.02 px + 4 u D at the widest station, with r = 16 u tr_max^2 / det_max and u = 2^-24.
	const float G_max = g_max * g_max;
	const float tr_max = G_max * tr3 + 2.0f * beta;
	const float det_max = G_max * G_max * det3 + G_max * beta * tr3 + beta * beta;
	const float u = 5.9604644775390625e-8f;
	const float r = 16.0f * u * tr_max * tr_max / det_max;
	// The coordinate term: the render rounds d = pix - a by up to u |d|.
	const float D = fmaxf(fmaxf(fabsf(a_img.x), fabsf(a_img.y)), fmaxf(fabsf(b_img.x), fabsf(b_img.y)))
		+ (float)W + (float)H;
	const bool degenerate = !(det_max > 0.0f) || !isfinite(det_max) || (beta == 0.0f && det3 == 0.0f);
	// An end where the colour-only product cutoff h_adj det c is above 1e37 or nonfinite takes the strip.
	const float a3x = c3_11 * e.x - c3_01 * e.y;
	const float a3y = c3_00 * e.y - c3_01 * e.x;
	const float eta = fmaxf(e.x * a3x + e.y * a3y, 0.0f);
	const float g_station[2] = {ratio_a, ratio_a + (ratio_b - ratio_a)};
	for (int x = 0; x < 2; x++) {
		const float G = g_station[x] * g_station[x];
		const float h_adj = fmaf(G, eta, beta * e2);
		const float det = fmaf(G, fmaf(G, det3, beta * tr3), beta * beta);
		const float product = cutoff_q2 * h_adj * det;
		if (!isfinite(product) || product > 1e37f)
			o.flags |= x == 0 ? TILE_OUTLINE_STRIP_A : TILE_OUTLINE_STRIP_B;
	}
	// R is the largest distance of an outline corner from the segment a + t e, t in [0, 1].
	float2 corner[12];
	tileOutlineCorners(a_img, b_img, p_along, o, corner);
	bool record_finite = true;
	float R = 0.0f;
	for (int i = 0; i < 12; i++) {
		record_finite = record_finite && isfinite(corner[i].x) && isfinite(corner[i].y);
		const float dx = corner[i].x - a_img.x, dy = corner[i].y - a_img.y;
		const float t = fminf(fmaxf((dx * e.x + dy * e.y) / e2, 0.0f), 1.0f);
		R = fmaxf(R, hypotf(dx - t * e.x, dy - t * e.y));
	}
	o.m = r * R + 0.02f + 4.0f * u * D;
	// A strip end reads no kappa and no v of its end.
	const bool strip_a = (o.flags & TILE_OUTLINE_STRIP_A) != 0;
	const bool strip_b = (o.flags & TILE_OUTLINE_STRIP_B) != 0;
	record_finite = record_finite && isfinite(o.vf.x) && isfinite(o.vf.y) && isfinite(o.wa) && isfinite(o.wb)
		&& (strip_a || (isfinite(o.va.x) && isfinite(o.va.y) && isfinite(o.ka)))
		&& (strip_b || (isfinite(o.vb.x) && isfinite(o.vb.y) && isfinite(o.kb)))
		&& isfinite(R) && isfinite(r) && isfinite(o.m);
	if (degenerate || !record_finite)
		o.flags = TILE_OUTLINE_RECTANGLE;
	return o;
}

// Segment of one primitive after the cull of its kernel and the near-plane clip; keep is false for a cull of it.
struct ClippedSegment
{
	bool keep;
	float3 pA, pB, line_center;
	float depth;
	float4 pA_hom, pB_hom;
	float2 a_img, b_img;
};

// The cull of the kernel and the near-plane clip of the centerline of one primitive, and its endpoints in the image.
template <class Kernel>
__device__ __forceinline__ ClippedSegment clipSegment(const Kernel& kernel, const float* segment_points,
	const int offset, const float* viewmatrix, const float* projmatrix, const int W, const int H)
{
	ClippedSegment clipped;
	clipped.keep = false;
	float3 pA = {segment_points[offset], segment_points[offset + 1],
		segment_points[offset + 2]};
	float3 pB = {segment_points[offset + 3], segment_points[offset + 4],
		segment_points[offset + 5]};
	const float3 line_center = {(pA.x + pB.x) * 0.5f, (pA.y + pB.y) * 0.5f, (pA.z + pB.z) * 0.5f};
	const float depth = transformPoint4x3(line_center, viewmatrix).z;
	if (kernel.culls_depth(depth))
		return clipped;
	float4 pA_hom = transformPoint4x4(pA, projmatrix);
	float4 pB_hom = transformPoint4x4(pB, projmatrix);
	// The kernel culls the centerline; the clip keeps w >= UNI_CLIP_W_MIN (Liang-Barsky).
	const float4 d_hom = {pB_hom.x - pA_hom.x, pB_hom.y - pA_hom.y, pB_hom.z - pA_hom.z, pB_hom.w - pA_hom.w};
	if (kernel.culls_centerline(pA_hom, d_hom))
		return clipped;
	// Only the near plane k = 0 clips: a side-plane clip would move the endpoints of the vertex colours.
	const float num = pA_hom.w - UNI_CLIP_W_MIN;
	float t0 = 0.0f, t1 = 1.0f;
	if (d_hom.w != 0.0f) {
		const float tk = -num / d_hom.w;
		if (d_hom.w > 0.0f) t0 = fmaxf(t0, tk); else t1 = fminf(t1, tk);
	}
	if (t0 > t1)
		return clipped;
	pB_hom = {pA_hom.x + t1 * d_hom.x, pA_hom.y + t1 * d_hom.y, pA_hom.z + t1 * d_hom.z,
		pA_hom.w + t1 * d_hom.w};
	pA_hom = {pA_hom.x + t0 * d_hom.x, pA_hom.y + t0 * d_hom.y, pA_hom.z + t0 * d_hom.z,
		pA_hom.w + t0 * d_hom.w};
	const float2 a_img = {ndc2Pix(pA_hom.x / pA_hom.w, W), ndc2Pix(pA_hom.y / pA_hom.w, H)};
	const float2 b_img = {ndc2Pix(pB_hom.x / pB_hom.w, W), ndc2Pix(pB_hom.y / pB_hom.w, H)};
	return {true, pA, pB, line_center, depth, pA_hom, pB_hom, a_img, b_img};
}

// Conics c_3 and c_f of one primitive and the Jacobian at its Jacobian point; valid is false for a bad center w.
struct ScreenConics
{
	bool valid, jacobian_clamped;
	float safe_center_w;
	float3 jx, jy;
	float2 center_img;
	ScreenKernelFrame frame;
	float c3_00, c3_01, c3_11, c00, c01, c11;
};

// EWA projection with M = J R S; c_3 = M M^T + s3d^2 J J^T and c_f = c_3 + B.
template <class Kernel>
__device__ __forceinline__ ScreenConics projectConics(const Kernel& kernel, const float3 line_center,
	const float* uni, const int source_idx, const float* projmatrix, const float filter_variance, const int W,
	const int H)
{
	const float* U = uni + UNI_CHANNELS * source_idx;
	float4 center_hom = transformPoint4x4(line_center, projmatrix);
	bool screen_valid = center_hom.w > UNI_CLIP_W_MIN && isfinite(center_hom.w);
	float safe_center_w = screen_valid ? center_hom.w : 1.0f;
	float inv_w2 = 1.0f / (safe_center_w * safe_center_w);
	// The world-to-pixel Jacobian J = [jx; jy] at the Jacobian point of the kernel.
	float2 point;
	const bool jacobian_clamped = kernel.jacobian_point(center_hom, safe_center_w, point);
	const float3 jx = {
		0.5f * W * (safe_center_w * projmatrix[0] - point.x * projmatrix[3]) * inv_w2,
		0.5f * W * (safe_center_w * projmatrix[4] - point.x * projmatrix[7]) * inv_w2,
		0.5f * W * (safe_center_w * projmatrix[8] - point.x * projmatrix[11]) * inv_w2};
	const float3 jy = {
		0.5f * H * (safe_center_w * projmatrix[1] - point.y * projmatrix[3]) * inv_w2,
		0.5f * H * (safe_center_w * projmatrix[5] - point.y * projmatrix[7]) * inv_w2,
		0.5f * H * (safe_center_w * projmatrix[9] - point.y * projmatrix[11]) * inv_w2};
	const float2 center_img = {ndc2Pix(center_hom.x / safe_center_w, W),
		ndc2Pix(center_hom.y / safe_center_w, H)};
	const ScreenKernelFrame frame = screenKernelFrame(U, jx, jy);
	const float c3_00 = frame.c_int00 + kernel.filter_product(frame.filter_variance, dotFloat3(jx, jx));
	const float c3_01 = frame.c_int01 + kernel.filter_product(frame.filter_variance, dotFloat3(jx, jy));
	const float c3_11 = frame.c_int11 + kernel.filter_product(frame.filter_variance, dotFloat3(jy, jy));
	const float c00 = c3_00 + filter_variance;
	const float c01 = c3_01;
	const float c11 = c3_11 + filter_variance;
	return {screen_valid, jacobian_clamped, safe_center_w, jx, jy, center_img, frame, c3_00, c3_01, c3_11, c00, c01,
		c11};
}

// Constants of K, stations and point limit of one primitive; keep is false for a cull of the primitive.
struct KernelConstants
{
	bool keep, point_limit;
	float record, ratio_a, ratio_b, inv_h_adj, rho, q0, lambda_int;
	float2 e;
	ScreenAmplitudeFactors factors;
};

// The constants Q0 and lambda_int of K (kappa0 in the lambda_int slot for SPAGHETTI_ETA >= 2) and the cull.
template <class Kernel>
__device__ __forceinline__ KernelConstants kernelConstants(const Kernel& kernel, float* staged,
	const float* kernel_shape, const int source_idx, const ClippedSegment& clipped, const ScreenConics& conics,
	const float3 camera, const float amplitude)
{
	const float3 jx = conics.jx, jy = conics.jy;
	const float c00 = conics.c00, c01 = conics.c01, c11 = conics.c11;
	// The kernel stages the shape of the primitive in staged and reads it at the stations below.
	const float record = Kernel::stage_primitive(kernel_shape, source_idx, staged);
	kernel.prepare();
	// 1 / w_clip at each clipped endpoint over 1 / w_clip at the Jacobian point; w_clip = z_view.
	const float ratio_a = conics.safe_center_w / clipped.pA_hom.w;
	const float ratio_b = conics.safe_center_w / clipped.pB_hom.w;
	float det_c = c00 * c11 - c01 * c01;
	bool screen_valid = conics.valid && det_c > 0.0f && isfinite(det_c);
	float inv_det_c = screen_valid ? 1.0f / det_c : 0.0f;
	// Exact projected endpoints, not a Jacobian prediction, keep a shared vertex at one position.
	const float2 e = {clipped.b_img.x - clipped.a_img.x, clipped.b_img.y - clipped.a_img.y};
	// h_adj = e^T adj(c_f) e; det c_f cancels in the render, so the payload holds 1 / h_adj.
	float adj_ex = c11 * e.x - c01 * e.y;
	float adj_ey = c00 * e.y - c01 * e.x;
	float h_adj = e.x * adj_ex + e.y * adj_ey;
	float h = fmaxf(h_adj * inv_det_c, 0.0f);
	const float lambda = sqrtf(h);
	const float inv_h_adj = (h > 1e-8f) ? 1.0f / h_adj : 0.0f;
	// The preprocess decides the point limit from lambda and inv_h_adj; the render reads the tag.
	const bool point_limit = !(lambda > kernel.point_lambda()) || !(inv_h_adj > 0.0f);
	const float3 raw = {clipped.line_center.x - camera.x, clipped.line_center.y - camera.y,
		clipped.line_center.z - camera.z};
	const float inverse_ray_norm = rsqrtf(dotFloat3(raw, raw));
	float3 ray = {raw.x * inverse_ray_norm, raw.y * inverse_ray_norm,
		raw.z * inverse_ray_norm};
	// A clamped Jacobian takes the ray through the clamped view point, jx x jy / |jx x jy|.
	if (conics.jacobian_clamped) {
		const float3 n = {jx.y * jy.z - jx.z * jy.y, jx.z * jy.x - jx.x * jy.z,
			jx.x * jy.y - jx.y * jy.x};
		const float inverse_norm = rsqrtf(dotFloat3(n, n));
		ray = {n.x * inverse_norm, n.y * inverse_norm, n.z * inverse_norm};
	}
	const ScreenAmplitudeFactors factors = screenAmplitudeFactors(conics.frame, jx, jy, ray, e.x, e.y);
	const float rho = fmaxf(amplitude, 0.0f);
	// The two constants of the per-pixel factor K: Q0 = rho_theta A |n| and lambda_int.
	const float q0 = rho * factors.transverse_product * factors.normal_norm;
#if SPAGHETTI_ETA >= SPAGHETTI_ETA_ARC_LENGTH
	// The slot lambda_int holds kappa0 = |B - A| / s_0 of the unclipped 3D segment.
	const float3 segment = {clipped.pB.x - clipped.pA.x, clipped.pB.y - clipped.pA.y,
		clipped.pB.z - clipped.pA.z};
	const float lambda_int = sqrtf(dotFloat3(segment, segment)) / conics.frame.s[0];
#else
	const float lambda_int = sqrtf(factors.metric) / (factors.normal_norm * factors.ray_product);
#endif
	// A kernel without a peak cull culls a primitive of zero mass here.
	screen_valid = screen_valid && !kernel.culls_zero_mass(factors.exact, factors.metric);
	// Rejects a primitive with a nonpositive scale, or a nonfinite lambda_int or station amplitude.
	const float U_a = q0 * kernel.unfiltered(lambda_int, ratio_a).value;
	const float U_c = q0 * kernel.unfiltered(lambda_int, 1.0f).value;
	const float U_b = q0 * kernel.unfiltered(lambda_int, ratio_b).value;
#if SPAGHETTI_ETA >= SPAGHETTI_ETA_ARC_LENGTH
	// The adjoint reads kappa0^2, so kappa0^2 must be finite.
	screen_valid = screen_valid && factors.positive_scales && isfinite(lambda_int * lambda_int)
		&& isfinite(U_a) && isfinite(U_c) && isfinite(U_b);
#else
	screen_valid = screen_valid && factors.positive_scales && isfinite(lambda_int)
		&& isfinite(U_a) && isfinite(U_c) && isfinite(U_b);
#endif
	return {screen_valid, point_limit, record, ratio_a, ratio_b, inv_h_adj, rho, q0, lambda_int, e, factors};
}

// Peak optical depth of one primitive; keep is false for the peak cull of the primitive.
struct PeakCull
{
	bool keep;
	float peak;
};

// K at the two endpoints and at the center, the peak optical depth and the peak cull of the kernel.
template <class Kernel>
__device__ __forceinline__ PeakCull peakCull(const Kernel& kernel, const KernelConstants& constants,
	const ScreenConics& conics)
{
	// The support extent reads no peak.
	if constexpr (Kernel::kCompactSupport) {
		if (kernel.extent == BetaExtent::Support)
			return {true, 0.0f};
	}
	const ScreenAmplitudeFactors& factors = constants.factors;
	const float ratio_a = constants.ratio_a, ratio_b = constants.ratio_b;
	const float2 e = constants.e;
	// K at the stations reads the packed conics, the same floats that the render reads.
	const float4 cf = {conics.c00, conics.c01, conics.c11, 0.0f};
	const float4 taper = {conics.c3_00, conics.c3_01, conics.c3_11, 0.0f};
	const float lambda_int = constants.lambda_int;
	const float K_a = screenStationAmplitude(kernel, factors, lambda_int, ratio_a, cf, taper, e.x, e.y);
	const float K_c = screenStationAmplitude(kernel, factors, lambda_int, 1.0f, cf, taper, e.x, e.y);
	const float K_b = screenStationAmplitude(kernel, factors, lambda_int, ratio_b, cf, taper, e.x, e.y);
	// The peak optical depth, which the peak cull and the extent read.
	const float peak = constants.rho * fmaxf(K_a, fmaxf(K_c, K_b));
	return {!kernel.culls_peak(peak), peak};
}

// The level set q2 < cutoff_q2 of the extent of the kernel; the alpha cut is at EXTENT_CUT_TAU.
template <class Kernel>
__device__ __forceinline__ float extentCutoff(const Kernel& kernel, const float peak)
{
	return kernel.extent_cutoff(peak, EXTENT_CUT_TAU);
}

// Oriented quad of one primitive: the outline frame, the pads, the box and the largest corner radius.
struct OrientedQuad
{
	float2 u_norm;
	float k, g_max, p_perp, p_along;
	float min_x, max_x, min_y, max_y, max_corner_radius_px;
	bool finite;
};

// The oriented quad that holds the level set of the widest station conic: its pads, corners and box.
template <class Kernel>
__device__ __forceinline__ OrientedQuad orientedQuad(const Kernel& kernel, const ClippedSegment& clipped,
	const ScreenConics& conics, const KernelConstants& constants, const float cutoff_q2,
	const int W, const int H)
{
	const float2 a_img = clipped.a_img, b_img = clipped.b_img;
	const float2 e = constants.e, center_img = conics.center_img;
	const float c00 = conics.c00, c01 = conics.c01, c11 = conics.c11;
	const float c3_00 = conics.c3_00, c3_01 = conics.c3_01, c3_11 = conics.c3_11;
	// The unit normal and the unit direction of the projected segment.
	float centerline_len_px = hypotf(e.x, e.y);
	float2 safe_dir = (centerline_len_px < 1e-4f) ? make_float2(1.0f, 0.0f) : e;
	float safe_len_px = (centerline_len_px < 1e-4f) ? 1.0f : centerline_len_px;
	const float2 u_norm = {-safe_dir.y / safe_len_px, safe_dir.x / safe_len_px};
	const float2 u_dir = {safe_dir.x / safe_len_px, safe_dir.y / safe_len_px};

	// The oriented pads of the quad that holds the level set of the widest station conic c.
	float k = sqrtf(cutoff_q2);
	// The station conic grows with g, so the endpoint with the larger ratio is the widest station.
	const float g_max = fmaxf(constants.ratio_a, constants.ratio_b);
	const float stretch_max = fmaxf(g_max * g_max - 1.0f, 0.0f);
	const float c_max00 = c00 + stretch_max * c3_00;
	const float c_max01 = c01 + stretch_max * c3_01;
	const float c_max11 = c11 + stretch_max * c3_11;
	float var_perp = u_norm.x * (c_max00 * u_norm.x + c_max01 * u_norm.y)
		+ u_norm.y * (c_max01 * u_norm.x + c_max11 * u_norm.y);
	float var_along = u_dir.x * (c_max00 * u_dir.x + c_max01 * u_dir.y)
		+ u_dir.y * (c_max01 * u_dir.x + c_max11 * u_dir.y);
	float p_perp = k * sqrtf(fmaxf(var_perp, 1e-8f));
	float p_along;
	if (constants.point_limit) {
		p_along = k * sqrtf(fmaxf(var_along, 1e-8f));
	} else {
		// The square-root form stays at least k sqrt(var_along), also if float32 det cancels.
		const float x = u_norm.x * (c_max00 * u_dir.x + c_max01 * u_dir.y)
			+ u_norm.y * (c_max01 * u_dir.x + c_max11 * u_dir.y);
		const float det = c_max00 * c_max11 - c_max01 * c_max01;
		p_along = k * sqrtf(fmaxf(var_along, 1e-8f)
			+ 2.0f * fabsf(x) * sqrtf(fmaxf(det, 0.0f)) / fmaxf(var_perp, 1e-8f));
	}
	// The pad cap of the kernel, from the image diagonal.
	float diag = hypotf((float)W, (float)H);
	const float cap = kernel.pad_cap(diag, center_img, W, H);
	p_perp = fminf(p_perp, cap);
	p_along = fminf(p_along, cap);

	// The enclosing quad; the corner radius is measured from the center, which lies inside it.
	float2 quad[4];
	quad[3] = {a_img.x + u_norm.x * p_perp - u_dir.x * p_along,
		a_img.y + u_norm.y * p_perp - u_dir.y * p_along};
	quad[0] = {a_img.x - u_norm.x * p_perp - u_dir.x * p_along,
		a_img.y - u_norm.y * p_perp - u_dir.y * p_along};
	quad[2] = {b_img.x + u_norm.x * p_perp + u_dir.x * p_along,
		b_img.y + u_norm.y * p_perp + u_dir.y * p_along};
	quad[1] = {b_img.x - u_norm.x * p_perp + u_dir.x * p_along,
		b_img.y - u_norm.y * p_perp + u_dir.y * p_along};
	float min_x = quad[0].x, max_x = quad[0].x, min_y = quad[0].y, max_y = quad[0].y;
	float max_corner_radius_px = 0.0f;
	bool finite = true;
	for (int i = 0; i < 4; i++) {
		if (!isfinite(quad[i].x) || !isfinite(quad[i].y)) {
			finite = false;
			break;
		}
		min_x = fminf(min_x, quad[i].x);
		max_x = fmaxf(max_x, quad[i].x);
		min_y = fminf(min_y, quad[i].y);
		max_y = fmaxf(max_y, quad[i].y);
		max_corner_radius_px = fmaxf(max_corner_radius_px,
			hypotf(quad[i].x - center_img.x, quad[i].y - center_img.y));
	}
	return {u_norm, k, g_max, p_perp, p_along, min_x, max_x, min_y, max_y, max_corner_radius_px, finite};
}

// Tile rectangle [tx0, tx1) x [ty0, ty1) of one primitive; keep is false for a cull of the primitive.
struct TileRect
{
	bool keep;
	int tx0, ty0, tx1, ty1;
};

// The off-image cull of the kernel and the tile rectangle of the quad box; writes the pads and the rectangle.
template <class Kernel>
__device__ __forceinline__ TileRect binQuad(const Kernel& kernel, const OrientedQuad& quad, const int idx,
	const dim3 grid, const int W, const int H, float2* quad_image, uint2* rect_min, uint2* rect_max)
{
	TileRect rect;
	rect.keep = false;
	const float BOUNDS_EPS = 0.02f;
	if (quad.finite && kernel.culls_off_image(quad.min_x, quad.max_x, quad.min_y, quad.max_y, BOUNDS_EPS, W, H))
		return rect;
	quad_image[3 * idx + 2] = {quad.p_perp, quad.p_along};
	if (!quad.finite)
		return rect;

	// Bins the quad box, grown by BOUNDS_EPS, so that the tile rectangle holds the float32 quad.
	float min_x_screen = fminf(fmaxf(quad.min_x - BOUNDS_EPS, 0.0f), (float)(W - 1));
	float max_x_screen = fminf(fmaxf(quad.max_x + BOUNDS_EPS, 0.0f), (float)(W - 1));
	float min_y_screen = fminf(fmaxf(quad.min_y - BOUNDS_EPS, 0.0f), (float)(H - 1));
	float max_y_screen = fminf(fmaxf(quad.max_y + BOUNDS_EPS, 0.0f), (float)(H - 1));
	const int tx0 = max(0, min((int)grid.x, (int)floorf(min_x_screen / BLOCK_X)));
	const int ty0 = max(0, min((int)grid.y, (int)floorf(min_y_screen / BLOCK_Y)));
	const int tx1 = max(0, min((int)grid.x, (int)floorf(max_x_screen / BLOCK_X) + 1));
	const int ty1 = max(0, min((int)grid.y, (int)floorf(max_y_screen / BLOCK_Y) + 1));
	if (tx0 >= tx1 || ty0 >= ty1)
		return rect;
	rect_max[idx] = {(uint)tx1, (uint)ty1};
	rect_min[idx] = {(uint)tx0, (uint)ty0};
	return {true, tx0, ty0, tx1, ty1};
}

// Write the records that the render reads and the tile outline that the binning reads, for one binned primitive.
template <class Kernel>
__device__ __forceinline__ void packPrimitive(const int idx, const ClippedSegment& clipped,
	const ScreenConics& conics, const KernelConstants& constants, const OrientedQuad& quad, const float cutoff_q2,
	const float filter_variance, const RenderMode mode, const int W, const int H, int* radii, float2* a_image,
	float* depths, float2* b_image, float4* conic_f, float4* aniso, TileOutline* outline)
{
	const float c00 = conics.c00, c01 = conics.c01, c11 = conics.c11;
	const float c3_00 = conics.c3_00, c3_01 = conics.c3_01, c3_11 = conics.c3_11;
	const float ratio_a = constants.ratio_a;
	const bool point_limit = constants.point_limit;
	// radii is a positive visibility marker; the cap keeps this diagnostic radius within int.
	int radius_cap = (W > H) ? W : H;
	a_image[idx] = clipped.a_img;
	depths[idx] = clipped.depth;
	radii[idx] = max(1, (int)ceilf(fminf(quad.max_corner_radius_px, (float)radius_cap)));
	b_image[idx] = clipped.b_img;
	// c_f and 1 / h_adj, then c_3 and ratio_a, whose sign bit carries the point-limit tag.
	conic_f[idx] = {c00, c01, c11, constants.inv_h_adj};
	aniso[idx] = {c3_00, c3_01, c3_11, point_limit ? copysignf(ratio_a, -1.0f) : ratio_a};

	// The colour-only render bins with the tile outline. The other renders keep the rectangle: other tile lists
	// move the bucket bounds of the backward, and its float32 colour behind each fragment changes.
	if constexpr (Kernel::kTileOutline) {
		TileOutline o = {};
		o.flags = TILE_OUTLINE_RECTANGLE;
		if (mode == RenderMode::EvalColorOnly && !point_limit)
			o = tileOutlineRecord(clipped.a_img, clipped.b_img, constants.e, quad.u_norm, quad.k, quad.g_max, c00,
				c01, c11, c3_00, c3_01, c3_11, ratio_a, constants.ratio_b, cutoff_q2, quad.p_along, filter_variance,
				W, H);
		outline[idx] = o;
	}
}

// Count the tiles that the quad or the tile outline covers at each tile y, as duplicateWithKeys does.
template <class Kernel>
__device__ __forceinline__ uint32_t countTiles(const float2 a_img, const float2 b_img, const float p_perp,
	const float p_along, const TileOutline* outline, const int idx, const TileRect& rect, const int W)
{
	uint32_t n_tiles = 0;
	for (int ty = rect.ty0; ty < rect.ty1; ty++) {
		int sx0, sx1;
		if (tileXSpan<Kernel>(a_img, b_img, p_perp, p_along, outline, idx, ty, W, rect.tx0, rect.tx1, sx0, sx1))
			n_tiles += (uint32_t)(sx1 - sx0);
	}
	return n_tiles;
}

// Project, cull, pack and bin one rendered primitive; a cull leaves tiles_touched at zero.
template <class Kernel>
__global__ void __launch_bounds__(256, 4)
preprocessCUDA(int P,
	const float* segment_points,
	const float w_aa_px,
	const float* amplitudes,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const int W, int H,
	const dim3 grid,
	const float* uni,
	const int64_t* source_segments,
	int* radii,
	float2* quad_image,
	float2* b_image,
	float* depths,
	float4* conic_f,
	float2* a_image,
	uint2* rect_min,
	uint2* rect_max,
	uint32_t* tiles_touched,
	float4* bisectors,
	float4* aniso,
	const RenderMode mode,
	const float* kernel_shape,
	float* kernel_records,
	TileOutline* outline,
	const BetaExtent beta_extent)
{
	auto rank = cg::this_grid().thread_rank();
	if (rank >= P)
		return;
	// The kernel reads the staged values of this primitive.
	float staged[Kernel::kRenderValues > 0 ? Kernel::kRenderValues : 1];
	Kernel kernel = Kernel::from_staged(staged, 1);
	// A kernel with compact support takes the extent of the host.
	if constexpr (Kernel::kCompactSupport)
		kernel.extent = beta_extent;
	const int idx = static_cast<int>(rank);
	// The evaluation route maps each rendered primitive to its source segment.
	const int source_idx = source_segments != nullptr ? static_cast<int>(source_segments[idx]) : idx;
	const int offset = 6 * source_idx;

	radii[idx] = 0;
	tiles_touched[idx] = 0;

	const float amplitude = amplitudes[source_idx];
	const ClippedSegment clipped = clipSegment(kernel, segment_points, offset, viewmatrix, projmatrix, W, H);
	if (!clipped.keep)
		return;
	// The pixel filter B = w_aa_px^2 I, in pixel space.
	const float filter_variance = w_aa_px * w_aa_px;
	const float3 camera = {cam_pos->x, cam_pos->y, cam_pos->z};

	const ScreenConics conics = projectConics(kernel, clipped.line_center, uni, source_idx, projmatrix,
		filter_variance, W, H);
	const KernelConstants constants = kernelConstants(kernel, staged, kernel_shape, source_idx, clipped, conics,
		camera, amplitude);
	if (!constants.keep)
		return;
	// The render and the backward read the record of a binned primitive only.
	if constexpr (Kernel::kShapeParams > 0)
		kernel_records[idx] = constants.record;
	const PeakCull peak = peakCull(kernel, constants, conics);
	if (!peak.keep)
		return;

	const float cutoff_q2 = extentCutoff(kernel, peak.peak);
	// quad_image holds the two endpoints and the two pads; the render reads bisectors per fragment.
	quad_image[3 * idx] = clipped.a_img;
	quad_image[3 * idx + 1] = clipped.b_img;
	bisectors[idx] = {constants.q0, constants.lambda_int, cutoff_q2, constants.ratio_b};

	const OrientedQuad quad = orientedQuad(kernel, clipped, conics, constants, cutoff_q2, W, H);
	const TileRect rect = binQuad(kernel, quad, idx, grid, W, H, quad_image, rect_min, rect_max);
	if (!rect.keep)
		return;
	packPrimitive<Kernel>(idx, clipped, conics, constants, quad, cutoff_q2, filter_variance, mode, W, H, radii,
		a_image, depths, b_image, conic_f, aniso, outline);
	tiles_touched[idx] = countTiles<Kernel>(clipped.a_img, clipped.b_img, quad.p_perp, quad.p_along, outline, idx,
		rect, W);
}

// Pixel of this thread: its index, its position and whether it lies inside the image.
struct TilePixel
{
	uint32_t pix_id;
	float2 pixf;
	bool inside;
};

// Identify the current tile and the pixel of this thread.
__device__ __forceinline__ TilePixel tilePixel(const cg::thread_block& block, const int W, const int H)
{
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 local_pix = { block.thread_index().x, block.thread_index().y };
	if constexpr (BLOCK_X == 16 && BLOCK_Y == 16) {
		// Each warp covers one 8-by-4 microtile; the backward decodes bucket slots with this map.
		const uint32_t lane = block.thread_rank() & 31u;
		const uint32_t warp = block.thread_rank() >> 5;
		local_pix = { 8u * (warp & 1u) + (lane & 7u), 4u * (warp >> 1) + (lane >> 3) };
	}
	uint2 pix = { pix_min.x + local_pix.x, pix_min.y + local_pix.y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };
	bool inside = pix.x < W && pix.y < H;
	return {pix_id, pixf, inside};
}

// Record the tile of each backward bucket of 32 sorted entries in the range of this tile.
template <RenderMode MODE>
__device__ __forceinline__ void recordBucketTiles(const cg::thread_block& block,
	uint32_t* bucket_tile_index, const uint2 range, const uint32_t tile_id)
{
	if constexpr (records_buckets(MODE)) {
		if (bucket_tile_index != nullptr) {
			const uint32_t bucket_base = (range.x >> 5) + tile_id;
			const uint32_t tile_buckets = (range.y - range.x + 31) >> 5;
			for (uint32_t bucket = block.thread_rank(); bucket < tile_buckets; bucket += BLOCK_SIZE)
				bucket_tile_index[bucket_base + bucket] = tile_id;
		}
	}
}

// Shared arrays of one batch of primitives that the block fetches together.
struct FragmentBatch
{
	int* id;
	float4* conic;
	float3* pA3;
	float3* pB3;
	float4* bisectors;
	float2* a2;
	float2* b2;
	float4* aniso;
	// The staged values of the kernel, one column for each slot.
	float* values;
};

// Stage the colour-only record of one primitive in slot of the batch.
__device__ __forceinline__ void stageColorOnlyRecord(const FragmentBatch& batch, const uint32_t slot,
	const int coll_id, const float4* aniso, const float2* a_image, const float2* b_image,
	const float4* bisectors, const float beta)
{
	// The colour-only record comes from c_3, never from c_f; collected_b2 holds e = B - A.
	const float4 taper = aniso[coll_id];
	const float2 A2 = a_image[coll_id];
	const float2 B2 = b_image[coll_id];
	const float ex = B2.x - A2.x, ey = B2.y - A2.y;
	// a3 = adj(c_3) e, eta = e . a3, eps = e . e; adj(c_3) = [[c_311, -c_301], [-c_301, c_300]].
	const float a3x = taper.z * ex - taper.y * ey, a3y = taper.x * ey - taper.y * ex;
	// float32 can round eta and det c_3 below zero for a thin kernel, so both clamp at zero.
	const float eta = fmaxf(ex * a3x + ey * a3y, 0.0f), eps = ex * ex + ey * ey;
	const float det3 = fmaxf(taper.x * taper.z - taper.y * taper.y, 0.0f);
	const float tr3 = taper.x + taper.z;
	// The point limit keeps adj(c_3), not 1 / (eta + beta eps), which is 1/0 if e and beta are 0.
	float4 conic, record;
	if (signbit(taper.w)) {
		conic = {taper.z, -taper.y, eta, eps};
		record = {det3, tr3, taper.x, taper.w};
	} else {
		conic = {a3x, a3y, eta, eps};
		record = {det3, tr3, 1.0f / (eta + beta * eps), taper.w};
	}
	batch.conic[slot] = conic;
	batch.aniso[slot] = record;
	batch.a2[slot] = A2;
	batch.b2[slot] = {ex, ey};
	batch.bisectors[slot] = bisectors[coll_id];
}

// Stage the full record of one primitive, with its two world endpoints, in slot of the batch.
__device__ __forceinline__ void stageFullRecord(const FragmentBatch& batch, const uint32_t slot,
	const int coll_id, const float4* conic_f, const float* segment_points,
	const int64_t* source_segments, const float4* bisectors, const float2* a_image,
	const float2* b_image, const float4* aniso)
{
	batch.conic[slot] = conic_f[coll_id];
	const int pt_offset = 6 * (source_segments != nullptr
		? static_cast<int>(source_segments[coll_id]) : coll_id);
	batch.pA3[slot] = {segment_points[pt_offset], segment_points[pt_offset + 1],
		segment_points[pt_offset + 2]};
	batch.pB3[slot] = {segment_points[pt_offset + 3], segment_points[pt_offset + 4],
		segment_points[pt_offset + 5]};
	batch.bisectors[slot] = bisectors[coll_id];
	batch.a2[slot] = a_image[coll_id];
	batch.b2[slot] = b_image[coll_id];
	batch.aniso[slot] = aniso[coll_id];
}

// The backward reads the RGB and transmittance prefix at every bucket boundary.
template <RenderMode MODE>
__device__ __forceinline__ void recordBucketPrefix(const cg::thread_block& block,
	float4* bucket_color_transmittance, const uint2 range, const uint32_t tile_id, const int ordinal,
	const float* C, const float T)
{
	if constexpr (records_buckets(MODE)) {
		if (bucket_color_transmittance != nullptr && (ordinal & 31) == 0) {
			const uint32_t bucket = (range.x >> 5) + tile_id + (ordinal >> 5);
			bucket_color_transmittance[size_t(bucket) * BLOCK_SIZE + block.thread_rank()] =
				{C[0], C[1], C[2], T};
		}
	}
}

// The depth of the pixel interpolates the view z of the two world endpoints at t_bar.
template <RenderMode MODE>
__device__ __forceinline__ float fragmentDepth(const float3 Aw, const float3 Bw, const float* viewmatrix,
	const float t_bar)
{
	float depth_px = 0.0f;
	if constexpr (renders_aux(MODE)) {
		const float zA = transformPoint4x3(Aw, viewmatrix).z;
		const float zB = transformPoint4x3(Bw, viewmatrix).z;
		depth_px = (1.0f - t_bar) * zA + t_bar * zB;
	}
	return depth_px;
}

// The warp leader stores the ballot of the alpha-skip check in word [entry][warp] of the mask.
template <RenderMode MODE>
__device__ __forceinline__ void recordAcceptedBallot(const cg::thread_block& block,
	uint32_t* accepted_fragment_mask, const uint2 range, const int ordinal, const float alpha)
{
	if constexpr (records_buckets(MODE)) {
		const bool accepted_fragment = !(alpha < MIN_ALPHA_SKIP);
		if (accepted_fragment_mask != nullptr) {
			const unsigned active = __activemask();
			const unsigned accepted = __ballot_sync(active, accepted_fragment);
			const unsigned leader = __ffs(active) - 1;
			if ((block.thread_rank() & 31u) == leader)
				accepted_fragment_mask[size_t(range.x + ordinal) * NUM_WARPS
					+ (block.thread_rank() >> 5)] = accepted;
		}
	}
}

// Colour channel ch of one fragment: the segment colour, or the two vertex colours blended at t_bar.
template <ColorMode COLOR>
__device__ __forceinline__ float fragmentColor(const float* features, const float* features_b,
	const int j_id, const int ch, const float t_bar)
{
	constexpr uint32_t CHANNELS = NUM_CHANNELS;
	float c;
	if constexpr (COLOR == ColorMode::PerVertex)
		c = (1.0f - t_bar) * features[j_id * CHANNELS + ch]
			+ t_bar * features_b[j_id * CHANNELS + ch];
	else
		c = features[j_id * CHANNELS + ch];
	return c;
}

// Write the colour, the foreground, the final transmittance and the auxiliary channels of one pixel.
template <RenderMode MODE>
__device__ __forceinline__ void writePixel(const uint32_t pix_id, const int W, const int H,
	const float* C, const float T, const float D, const float* bg_color, float* foreground,
	float* final_T, float* out_color, float* out_aux)
{
	constexpr uint32_t CHANNELS = NUM_CHANNELS;
	if (foreground != nullptr) {
		for (int ch = 0; ch < CHANNELS; ch++)
			foreground[ch * H * W + pix_id] = C[ch];
	}
	if constexpr (renders_aux(MODE))
		final_T[pix_id] = T;
	for (int ch = 0; ch < CHANNELS; ch++)
		out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
	if constexpr (renders_aux(MODE)) {
		out_aux[pix_id + DEPTH_OFFSET * H * W] = D;
		out_aux[pix_id + ALPHA_OFFSET * H * W] = 1 - T;
	}
}

// Main rasterization method; one block works on one tile and each thread treats one pixel.
template <class Kernel, RenderMode MODE, ColorMode COLOR>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	uint32_t* __restrict__ accepted_fragment_mask,
	float4* __restrict__ bucket_color_transmittance,
	uint32_t* __restrict__ bucket_tile_index,
	float* __restrict__ foreground,
	int W, int H,
	const float2* __restrict__ b_image,
	const float* __restrict__ features,
	const float* __restrict__ features_b,
	const float4* __restrict__ conic_f,
	const float2* __restrict__ a_image,
	float* __restrict__ final_T,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_aux,
	const float4* __restrict__ bisectors,
	const float* __restrict__ segment_points,
	const float* __restrict__ viewmatrix,
	const float4* __restrict__ aniso,
	const int64_t* __restrict__ source_segments,
	const float beta,
	const float* __restrict__ kernel_records)
{
	// The colour-only render reads the fit of Kernel::ColorOnly.
	using RenderKernel = std::conditional_t<MODE == RenderMode::EvalColorOnly, typename Kernel::ColorOnly, Kernel>;
	auto block = cg::this_thread_block();
	const TilePixel pixel = tilePixel(block, W, H);
	// Done threads can help with fetching, but do not rasterize.
	bool done = !pixel.inside;

	// One round stages batch_slots primitives: the colour-only batch of the kernel, else one for each thread.
	constexpr int batch_slots = MODE == RenderMode::EvalColorOnly ? Kernel::kColorOnlyBatch : BLOCK_SIZE;
	// Load start/end range of IDs to process in bit sorted list.
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	const uint2 range = ranges[tile_id];
	const int rounds = ((range.y - range.x + batch_slots - 1) / batch_slots);
	int toDo = range.y - range.x;
	recordBucketTiles<MODE>(block, bucket_tile_index, range, tile_id);

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[batch_slots];
	__shared__ float4 collected_conic[batch_slots];
	__shared__ float3 collected_pA3[batch_slots];
	__shared__ float3 collected_pB3[batch_slots];
	__shared__ float4 collected_bisectors[batch_slots];
	__shared__ float2 collected_a2[batch_slots];
	__shared__ float2 collected_b2[batch_slots];
	__shared__ float4 collected_aniso[batch_slots];
	__shared__ float collected_values[(RenderKernel::kRenderValues > 0 ? RenderKernel::kRenderValues : 1)
		* batch_slots];
	const FragmentBatch batch = {collected_id, collected_conic, collected_pA3, collected_pB3,
		collected_bisectors, collected_a2, collected_b2, collected_aniso, collected_values};

	// The transmittance, the colour and the depth moment of this pixel.
	constexpr uint32_t CHANNELS = NUM_CHANNELS;
	float T = 1.0f;
	float C[CHANNELS] = { 0 };
	float D = 0.0f;

	// Iterate over batches until all done or range is complete.
	for (int i = 0; i < rounds; i++, toDo -= batch_slots)
	{
		// End if entire block votes that it is done rasterizing.
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-primitive data from global to shared memory; a thread loads at most one slot.
		int progress = i * batch_slots + block.thread_rank();
		if ((batch_slots == BLOCK_SIZE || (int)block.thread_rank() < batch_slots) && range.x + progress < range.y)
		{
			const uint32_t slot = block.thread_rank();
			const int coll_id = (int)point_list[range.x + progress];
			batch.id[slot] = coll_id;
			RenderKernel::stage_record(kernel_records, coll_id, batch.values + slot, batch_slots);
			if constexpr (MODE == RenderMode::EvalColorOnly)
				stageColorOnlyRecord(batch, slot, coll_id, aniso, a_image, b_image, bisectors, beta);
			else
				stageFullRecord(batch, slot, coll_id, conic_f, segment_points, source_segments,
					bisectors, a_image, b_image, aniso);
		}
		block.sync();

		// Iterate over the current batch.
		for (int j = 0; !done && j < min(batch_slots, toDo); j++)
		{
			const int ordinal = i * batch_slots + j;
			recordBucketPrefix<MODE>(block, bucket_color_transmittance, range, tile_id, ordinal, C, T);
			const int j_id = batch.id[j];
			const float4 conic = batch.conic[j];
			// The world endpoints of the depth; the colour-only render does not stage them.
			const float3 Aw = renders_aux(MODE) ? batch.pA3[j] : make_float3(0.0f, 0.0f, 0.0f);
			const float3 Bw = renders_aux(MODE) ? batch.pB3[j] : make_float3(0.0f, 0.0f, 0.0f);
			const float4 zAB = batch.bisectors[j];
			const RenderKernel kernel = RenderKernel::from_staged(batch.values + j, batch_slots);
			const float2 A2 = batch.a2[j];
			const float2 B2 = batch.b2[j];
			// Optical depth tau and foot t_bar; the pixel skips the primitive outside its extent level set.
			float tau, t_bar = 0.5f;
			if constexpr (MODE == RenderMode::EvalColorOnly) {
				const ScreenFragment<RenderKernel> fragment = evaluateColorOnlyFragment<MODE, COLOR>(kernel, conic,
					batch.aniso[j], zAB, A2, B2, pixel.pixf, beta);
				if (!fragment.keep)
					continue;
				tau = fragment.tau;
				t_bar = fragment.t_bar;
			} else {
				const ScreenFragment<RenderKernel> fragment = screenEvaluateFragment(kernel, conic, batch.aniso[j], zAB,
					B2.x - A2.x, B2.y - A2.y, pixel.pixf.x - A2.x, pixel.pixf.y - A2.y);
				if (!fragment.keep)
					continue;
				tau = fragment.tau;
				t_bar = fragment.t_bar;
			}
			const float depth_px = fragmentDepth<MODE>(Aw, Bw, viewmatrix, t_bar);
			// The density law alpha = 1 - exp(-tau), capped at 0.9999.
			const float alpha = fminf(screenAlphaFromTau(tau), 0.9999f);
			const float test_T = T * (1 - alpha);
			recordAcceptedBallot<MODE>(block, accepted_fragment_mask, range, ordinal, alpha);
			if (alpha < MIN_ALPHA_SKIP)
				continue;
			float blending_weight = alpha * T;
			if constexpr (renders_aux(MODE))
				D += depth_px * blending_weight;
			// The colour is per segment, or the blend of the two vertex colours at t_bar.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += fragmentColor<COLOR>(features, features_b, j_id, ch, t_bar) * alpha * T;
			T = test_T;
			// The primitive that crosses the transmittance cutoff composites before the pixel stops.
			if (test_T < 0.0001f)
				done = true;
		}
	}

	// All threads that treat a valid pixel write out their final rendering data.
	if (pixel.inside)
		writePixel<MODE>(pixel.pix_id, W, H, C, T, D, bg_color, foreground, final_T, out_color, out_aux);
}

template <class Kernel>
void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	uint32_t* accepted_fragment_mask,
	float4* bucket_color_transmittance,
	uint32_t* bucket_tile_index,
	float* foreground,
	int W, int H,
	const float2* b_image,
	const float* colors,
	const float* colors_b,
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
	const float* kernel_records)
{
	// One kernel for each render mode and colour law.
	const bool per_vertex = color_mode == ColorMode::PerVertex;
	auto kernel = per_vertex ? renderCUDA<Kernel, RenderMode::Training, ColorMode::PerVertex>
		: renderCUDA<Kernel, RenderMode::Training, ColorMode::PerSegment>;
	if (mode == RenderMode::EvalWithAux)
		kernel = per_vertex ? renderCUDA<Kernel, RenderMode::EvalWithAux, ColorMode::PerVertex>
			: renderCUDA<Kernel, RenderMode::EvalWithAux, ColorMode::PerSegment>;
	else if (mode == RenderMode::EvalColorOnly)
		kernel = per_vertex ? renderCUDA<Kernel, RenderMode::EvalColorOnly, ColorMode::PerVertex>
			: renderCUDA<Kernel, RenderMode::EvalColorOnly, ColorMode::PerSegment>;
	kernel << <grid, block >> > (ranges, point_list, accepted_fragment_mask,
		bucket_color_transmittance, bucket_tile_index, foreground, W, H, b_image, colors,
		colors_b, conic_f, a_image, final_T, bg_color, out_color, out_aux, bisectors,
		segment_points, viewmatrix, aniso, source_segments, beta, kernel_records);
}

template <class Kernel>
void FORWARD::preprocess(int P,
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
	TileOutline* outline)
{
	// One preprocess kernel; a kernel with compact support reads beta_extent, the others have the alpha cut alone.
	preprocessCUDA<Kernel> << <(P + 255) / 256, 256 >> > (
		P, segment_points, w_aa_px, amplitudes, viewmatrix, projmatrix, cam_pos, W, H, grid,
		uni, source_segments, radii, quad_image, b_image, depths, conic_f, a_image,
		rect_min, rect_max, tiles_touched, bisectors, aniso, mode, kernel_shape, kernel_records, outline,
		beta_extent);
}

// The extension holds the preprocess and the render of both kernels.
template decltype(FORWARD::preprocess<GaussianKernel>) FORWARD::preprocess<GaussianKernel>;
template decltype(FORWARD::preprocess<BetaTraining>) FORWARD::preprocess<BetaTraining>;
template decltype(FORWARD::render<GaussianKernel>) FORWARD::render<GaussianKernel>;
template decltype(FORWARD::render<BetaTraining>) FORWARD::render<BetaTraining>;
