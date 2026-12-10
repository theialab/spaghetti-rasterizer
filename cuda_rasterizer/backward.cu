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

#include "backward.h"
#include "auxiliary.h"
#include "kernels/gaussian.cuh"
#include "kernels/beta.cuh"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// Adjoints of one fragment with respect to c_f, c_3, g_A, g_B, A2, e, Q0 and lambda_int^2.
struct ScreenFragmentAdjoint
{
	float c_f00, c_f01, c_f11;
	float c_300, c_301, c_311;
	// dL/dg_A + dL/dg_B and dL/dg_B - dL/dg_A, which keep the depth cancellation exact.
	float ratio_sum, ratio_difference;
	float a2x, a2y;
	float ex, ey;
	float q0, lambda_int2;
	// dL/dgamma' and dL/dgamma of the kernel exponents; zero for the Gaussian kernel.
	float gamma_filtered, gamma;
};

// Reverse of K = c^-1 for a symmetric 2x2 whose 01 adjoints count both off-diagonal entries.
__forceinline__ __device__ void screenConicInverseAdjoint(
	const float c00, const float c01, const float c11, const float det,
	const float dL_dK00, const float dL_dK01, const float dL_dK11,
	float& dL_dc00, float& dL_dc01, float& dL_dc11)
{
	const float inv_det = 1.0f / det;
	const float dL_ddet = (-dL_dK00 * c11 + dL_dK01 * c01 - dL_dK11 * c00) * inv_det * inv_det;
	dL_dc00 = dL_dK11 * inv_det + dL_ddet * c11;
	dL_dc01 = -dL_dK01 * inv_det - 2.0f * dL_ddet * c01;
	dL_dc11 = dL_dK00 * inv_det + dL_ddet * c00;
}

// Reverse of screenEvaluateFragment for the adjoints dL_dtau and dL_dt_bar of one fragment.
template <class Kernel, ColorMode COLOR>
__forceinline__ __device__ ScreenFragmentAdjoint screenFragmentAdjoint(
	const Kernel& kernel, const ScreenFragment<Kernel>& fragment, const float4 cf, const float4 taper,
	const float4 zAB, const float ex, const float ey, const float dx, const float dy,
	const float dL_dtau, const float dL_dt_bar)
{
	ScreenFragmentAdjoint adjoint;
	// tau = rho_theta U(g) tau_geo with rho_theta U(g) = Q0 unit.value.
	const float dL_dtaugeo = dL_dtau * fragment.unfiltered;
	const float dL_damplitude = dL_dtau * fragment.tau_geo;
	adjoint.q0 = dL_damplitude * fragment.unit.value;
	float dL_dg_unfiltered;
	kernel.unfiltered_adjoint(fragment.unit, dL_damplitude, fragment.unfiltered, fragment.g, zAB.y,
		adjoint.lambda_int2, dL_dg_unfiltered);
	adjoint.gamma = kernel.unfiltered_exponent_adjoint(fragment.unit, dL_damplitude, fragment.unfiltered);
	float dL_dweighted = 0.0f;
	if constexpr (COLOR == ColorMode::PerVertex)
		dL_dweighted = fragment.t_bar_clamped ? 0.0f : dL_dt_bar;
	float dL_dK00 = 0.0f, dL_dK01 = 0.0f, dL_dK11 = 0.0f;
	float dL_ddx = 0.0f, dL_ddy = 0.0f;
	adjoint.ex = 0.0f;
	adjoint.ey = 0.0f;
	float dL_dh = 0.0f;
	float dL_ddet = 0.0f;
	if (fragment.point_limit) {
		// tau_geo = S(q^T K q, h, rho_edge) / sqrt(det c) and t_bar = 1/2 + the foot offset.
		float dL_dq2_chord, dL_dh_chord, dL_drho_edge;
		kernel.short_chord_adjoint(fragment.chord, fragment.rho_edge, dL_dtaugeo, fragment.inv_root_det,
			fragment.tau_geo, dL_dq2_chord, dL_dh_chord, dL_drho_edge);
		kernel.short_foot_offset_adjoint(fragment.chord, dL_dweighted, dL_dq2_chord, dL_dh_chord, dL_drho_edge);
		adjoint.gamma_filtered = kernel.short_exponent_adjoint(fragment.chord, dL_dtaugeo * fragment.inv_root_det,
			dL_dweighted);
		// The kernel read max(q2, 0).
		const float dL_dexponent = fragment.exponent_live ? dL_dq2_chord : 0.0f;
		dL_dh = fragment.h_live ? dL_dh_chord : 0.0f;
		if (fragment.det_live)
			dL_ddet = -0.5f * dL_dtaugeo * fragment.tau_geo / fragment.det;
		dL_dK00 = dL_dexponent * fragment.qx * fragment.qx + dL_drho_edge * ex * fragment.qx;
		dL_dK01 = dL_dexponent * 2.0f * fragment.qx * fragment.qy
			+ dL_drho_edge * (ex * fragment.qy + ey * fragment.qx);
		dL_dK11 = dL_dexponent * fragment.qy * fragment.qy + dL_drho_edge * ey * fragment.qy;
		const float dL_dqx = 2.0f * dL_dexponent * fragment.kdx + dL_drho_edge * fragment.kex;
		const float dL_dqy = 2.0f * dL_dexponent * fragment.kdy + dL_drho_edge * fragment.key;
		dL_ddx = dL_dqx;
		dL_ddy = dL_dqy;
		adjoint.ex = dL_drho_edge * fragment.kdx - 0.5f * dL_dqx;
		adjoint.ey = dL_drho_edge * fragment.kdy - 0.5f * dL_dqy;
	} else {
		float dL_dfoot = 0.0f, dL_dlambda = 0.0f;
		typename Kernel::ChordAdjoint chord_adjoint = {};
		if constexpr (COLOR == ColorMode::PerVertex) {
			// t_bar = clamp(foot + M / (lambda L), 0, 1).
			dL_dfoot = dL_dweighted;
			dL_dlambda = kernel.long_foot_offset_adjoint(fragment.chord, fragment.lambda, dL_dweighted,
				chord_adjoint);
		}
		// tau_geo = L(max(E, 0), u0, u1) / sqrt(h det).
		const float dL_dE_chord = kernel.long_integral_adjoint(fragment.chord, dL_dtaugeo,
			fragment.inv_root_h_adj, fragment.tau_geo, chord_adjoint);
		if (fragment.det_live)
			dL_ddet = -0.5f * dL_dtaugeo * fragment.tau_geo / fragment.det;
		const float dL_dexponent = fragment.exponent_live ? dL_dE_chord : 0.0f;
		// The kernel gives dL/du0 - dL/du1 in a form without cancellation.
		float dL_du0, dL_du1, dL_du_difference;
		kernel.long_axial_adjoint(fragment.chord, fragment.u0, fragment.u1, chord_adjoint,
			dL_du0, dL_du1, dL_du_difference);
		adjoint.gamma_filtered = kernel.long_exponent_adjoint(fragment.chord, chord_adjoint);
		dL_dlambda += dL_du0 * fragment.foot + dL_du1 * (1.0f - fragment.foot);
		dL_dfoot += fragment.lambda * dL_du_difference;
		dL_dh = fragment.h_live
			? dL_dlambda * 0.5f / fragment.lambda - 0.5f * dL_dtaugeo * fragment.tau_geo / fragment.h
			: 0.0f;
		if constexpr (Kernel::kPerpendicularExponent) {
			// E(t) = (d - t e)^T K (d - t e) is minimal at t = foot, so the adjoints hold foot fixed.
			const float dL_dr = dL_dfoot * fragment.inv_h;
			const float dL_dinv_h = dL_dfoot * fragment.r_metric;
			if (fragment.h_live)
				dL_dh -= dL_dinv_h * fragment.inv_h * fragment.inv_h;
			dL_dK00 = dL_dexponent * fragment.perp_x * fragment.perp_x + dL_dr * ex * dx;
			dL_dK01 = dL_dexponent * 2.0f * fragment.perp_x * fragment.perp_y + dL_dr * (ex * dy + ey * dx);
			dL_dK11 = dL_dexponent * fragment.perp_y * fragment.perp_y + dL_dr * ey * dy;
			dL_ddx = 2.0f * dL_dexponent * fragment.kperp_x + dL_dr * fragment.kex;
			dL_ddy = 2.0f * dL_dexponent * fragment.kperp_y + dL_dr * fragment.key;
			adjoint.ex = dL_dr * fragment.kdx - 2.0f * dL_dexponent * fragment.foot * fragment.kperp_x;
			adjoint.ey = dL_dr * fragment.kdy - 2.0f * dL_dexponent * fragment.foot * fragment.kperp_y;
		} else {
			// E = d^T K d - r^2 / h and foot = r / h.
			const float dL_dr = -2.0f * dL_dexponent * fragment.r_metric * fragment.inv_h
				+ dL_dfoot * fragment.inv_h;
			const float dL_dinv_h = -dL_dexponent * fragment.r_metric * fragment.r_metric
				+ dL_dfoot * fragment.r_metric;
			if (fragment.h_live)
				dL_dh -= dL_dinv_h * fragment.inv_h * fragment.inv_h;
			dL_dK00 = dL_dexponent * dx * dx + dL_dr * ex * dx;
			dL_dK01 = dL_dexponent * 2.0f * dx * dy + dL_dr * (ex * dy + ey * dx);
			dL_dK11 = dL_dexponent * dy * dy + dL_dr * ey * dy;
			dL_ddx = 2.0f * dL_dexponent * fragment.kdx + dL_dr * fragment.kex;
			dL_ddy = 2.0f * dL_dexponent * fragment.kdy + dL_dr * fragment.key;
			adjoint.ex = dL_dr * fragment.kdx;
			adjoint.ey = dL_dr * fragment.kdy;
		}
	}
	// h = e^T K e is common to both branches.
	dL_dK00 += dL_dh * ex * ex;
	dL_dK01 += dL_dh * 2.0f * ex * ey;
	dL_dK11 += dL_dh * ey * ey;
	adjoint.ex += 2.0f * dL_dh * fragment.kex;
	adjoint.ey += 2.0f * dL_dh * fragment.key;

	// K = c(t)^-1 and c(t) = c_f + (g^2 - 1) c_3.
	float dL_dc00 = 0.0f, dL_dc01 = 0.0f, dL_dc11 = 0.0f;
	if (fragment.det_live)
		screenConicInverseAdjoint(fragment.c00, fragment.c01, fragment.c11, fragment.det,
			dL_dK00, dL_dK01, dL_dK11, dL_dc00, dL_dc01, dL_dc11);
	// det = c00 c11 - c01^2, where c01 stands for both symmetric entries.
	dL_dc00 += dL_ddet * fragment.c11;
	dL_dc01 -= 2.0f * dL_ddet * fragment.c01;
	dL_dc11 += dL_ddet * fragment.c00;
	const float stretch = fragment.g * fragment.g - 1.0f;
	adjoint.c_f00 = dL_dc00;
	adjoint.c_f01 = dL_dc01;
	adjoint.c_f11 = dL_dc11;
	adjoint.c_300 = stretch * dL_dc00;
	adjoint.c_301 = stretch * dL_dc01;
	adjoint.c_311 = stretch * dL_dc11;
	const float dL_dstretch = dL_dc00 * taper.x + dL_dc01 * taper.y + dL_dc11 * taper.z;
	// dc/dg = 2 g c_3, and U(g) adds its own term.
	const float dL_dg = 2.0f * fragment.g * dL_dstretch + dL_dg_unfiltered;

	// g = (1 - t) ratio_a + t ratio_b.
	const float ratio_a = taper.w;
	const float ratio_b = fabsf(zAB.w);
	adjoint.ratio_sum = dL_dg;
	adjoint.ratio_difference = (2.0f * fragment.t_star - 1.0f) * dL_dg;
	if (!fragment.t_star_clamped) {
		// t = e^T adj(c_f) d / e^T adj(c_f) e, with the reciprocal packed in cf.w.
		const float dL_dt_star = (ratio_b - ratio_a) * dL_dg;
		const float inv_h_adj = cf.w;
		const float adj_dx = cf.z * dx - cf.y * dy;
		const float adj_dy = cf.x * dy - cf.y * dx;
		const float adj_ex = cf.z * ex - cf.y * ey;
		const float adj_ey = cf.x * ey - cf.y * ex;
		const float r_adj = ex * adj_dx + ey * adj_dy;
		const float dL_dr_adj = dL_dt_star * inv_h_adj;
		const float dL_dh_adj = -dL_dt_star * r_adj * inv_h_adj * inv_h_adj;
		adjoint.c_f00 += dL_dr_adj * ey * dy + dL_dh_adj * ey * ey;
		adjoint.c_f01 += -dL_dr_adj * (ex * dy + ey * dx) - 2.0f * dL_dh_adj * ex * ey;
		adjoint.c_f11 += dL_dr_adj * ex * dx + dL_dh_adj * ex * ex;
		dL_ddx += dL_dr_adj * adj_ex;
		dL_ddy += dL_dr_adj * adj_ey;
		adjoint.ex += dL_dr_adj * adj_dx + 2.0f * dL_dh_adj * adj_ex;
		adjoint.ey += dL_dr_adj * adj_dy + 2.0f * dL_dh_adj * adj_ey;
	}
	// d = pixel - A2.
	adjoint.a2x = -dL_ddx;
	adjoint.a2y = -dL_ddy;
	return adjoint;
}

// Local pixel of one bucket slot, with the warp layout of the forward block.
__device__ __forceinline__ uint2 bucketSlotLocalPixel(const uint32_t slot)
{
	if constexpr (BLOCK_X == 16 && BLOCK_Y == 16) {
		const uint32_t lane = slot & 31u;
		const uint32_t warp = slot >> 5;
		return {8u * (warp & 1u) + (lane & 7u), 4u * (warp >> 1) + (lane >> 3)};
	}
	return {slot % BLOCK_X, slot / BLOCK_X};
}

// Record and colours of the primitive of one bucket entry; an entry past the tile range keeps zeros.
struct BucketPrimitive
{
	uint32_t primitive;
	float4 cf, zAB, taper;
	float2 A2, B2;
	float cA[3], cB[3];
};

// Load the record and the colours of the primitive that one bucket thread owns.
template <ColorMode COLOR>
__device__ __forceinline__ BucketPrimitive loadBucketPrimitive(const bool valid_primitive,
	const uint32_t instance, const uint32_t* point_list, const float4* conic_f, const float4* bisectors,
	const float4* aniso, const float2* a_image, const float2* b_image, const float* colors,
	const float* colors_b)
{
	BucketPrimitive entry = {};
	if (valid_primitive) {
		entry.primitive = point_list[instance];
		entry.cf = conic_f[entry.primitive];
		entry.zAB = bisectors[entry.primitive];
		entry.taper = aniso[entry.primitive];
		entry.A2 = a_image[entry.primitive];
		entry.B2 = b_image[entry.primitive];
		for (int channel = 0; channel < 3; channel++) {
			entry.cA[channel] = colors[3 * entry.primitive + channel];
			if constexpr (COLOR == ColorMode::PerVertex)
				entry.cB[channel] = colors_b[3 * entry.primitive + channel];
		}
	}
	return entry;
}

// Stage the colour after the bucket, the pixel adjoints and the background term of the next 32 slots.
__device__ __forceinline__ void stageBucketPixels(const uint32_t lane, const int diagonal, const uint32_t x0,
	const uint32_t y0, const int W, const int H, const uint32_t n_pixels, const float4* bucket_state,
	const float* final_Ts, const float* foreground, const float* dL_dpixels, const float* dL_depths,
	const float* bg_color, float4* shared_after_transmittance, float4* shared_pixel_grad_aux,
	float* shared_background_common)
{
	const uint32_t slot = diagonal + lane;
	if (slot < BLOCK_SIZE) {
		const uint2 local_pix = bucketSlotLocalPixel(slot);
		const uint32_t px = x0 + local_pix.x;
		const uint32_t py = y0 + local_pix.y;
		const float4 state = bucket_state[slot];
		float3 after = {}, grad = {};
		float aux_common = 0.0f, bg_common = 0.0f;
		if (px < W && py < H) {
			const uint32_t pixel = py * W + px;
			const float final_T = final_Ts[pixel];
			after = {foreground[pixel] - state.x, foreground[n_pixels + pixel] - state.y,
				foreground[2 * n_pixels + pixel] - state.z};
			grad = {dL_dpixels[pixel], dL_dpixels[n_pixels + pixel],
				dL_dpixels[2 * n_pixels + pixel]};
			aux_common = final_T * dL_depths[ALPHA_OFFSET * n_pixels + pixel];
			bg_common = -final_T
				* (grad.x * bg_color[0] + grad.y * bg_color[1] + grad.z * bg_color[2]);
		}
		shared_after_transmittance[lane] = {after.x, after.y, after.z, state.w};
		shared_pixel_grad_aux[lane] = {grad.x, grad.y, grad.z, aux_common};
		shared_background_common[lane] = bg_common;
	}
}

// Pass the pixel state of each bucket thread one lane up the diagonal schedule.
__device__ __forceinline__ void shiftPixelState(float3& color_after, float& transmittance, float3& pixel_grad,
	float& alpha_aux_common, float& background_common)
{
	color_after.x = __shfl_up_sync(0xffffffffu, color_after.x, 1);
	color_after.y = __shfl_up_sync(0xffffffffu, color_after.y, 1);
	color_after.z = __shfl_up_sync(0xffffffffu, color_after.z, 1);
	transmittance = __shfl_up_sync(0xffffffffu, transmittance, 1);
	pixel_grad.x = __shfl_up_sync(0xffffffffu, pixel_grad.x, 1);
	pixel_grad.y = __shfl_up_sync(0xffffffffu, pixel_grad.y, 1);
	pixel_grad.z = __shfl_up_sync(0xffffffffu, pixel_grad.z, 1);
	alpha_aux_common = __shfl_up_sync(0xffffffffu, alpha_aux_common, 1);
	background_common = __shfl_up_sync(0xffffffffu, background_common, 1);
}

// Lane 0 takes the staged state of the pixel that enters the diagonal schedule.
__device__ __forceinline__ void loadPixelState(const int shared_index,
	const float4* shared_after_transmittance, const float4* shared_pixel_grad_aux,
	const float* shared_background_common, float3& color_after, float& transmittance, float3& pixel_grad,
	float& alpha_aux_common, float& background_common)
{
	const float4 after_state = shared_after_transmittance[shared_index];
	color_after = {after_state.x, after_state.y, after_state.z};
	transmittance = after_state.w;
	const float4 grad_state = shared_pixel_grad_aux[shared_index];
	pixel_grad = {grad_state.x, grad_state.y, grad_state.z};
	alpha_aux_common = grad_state.w;
	background_common = shared_background_common[shared_index];
}

// Replay one fragment: its alpha, the colour adjoints, the state behind it, dL/dtau and dL/dt_bar.
template <class Kernel, ColorMode COLOR>
__device__ __forceinline__ void replayFragment(const ScreenFragment<Kernel>& fragment, const float alpha_cap,
	const float* cA, const float* cB, const float3 pixel_grad, const float alpha_aux_common,
	const float background_common, float3& color_after, float& transmittance, float* color_a_grad,
	float* color_b_grad, float& dL_dtau, float& dL_dt_bar)
{
	const float alpha_raw = screenAlphaFromTau(fragment.tau);
	const bool alpha_capped = alpha_raw >= alpha_cap;
	const float alpha = fminf(alpha_raw, alpha_cap);
	const float one_minus_alpha = 1.0f - alpha;
	const float weight = transmittance * alpha;

	// Reverse of the front-to-back compositing.
	const float dcolor[3] = {weight * pixel_grad.x, weight * pixel_grad.y, weight * pixel_grad.z};
	float color[3];
	dL_dt_bar = 0.0f;
	if constexpr (COLOR == ColorMode::PerVertex) {
		const float t_bar = fragment.t_bar;
		for (int channel = 0; channel < 3; channel++) {
			color[channel] = (1.0f - t_bar) * cA[channel] + t_bar * cB[channel];
			color_a_grad[channel] += (1.0f - t_bar) * dcolor[channel];
			color_b_grad[channel] += t_bar * dcolor[channel];
		}
		dL_dt_bar = dcolor[0] * (cB[0] - cA[0]) + dcolor[1] * (cB[1] - cA[1])
			+ dcolor[2] * (cB[2] - cA[2]);
	} else {
		for (int channel = 0; channel < 3; channel++) {
			color[channel] = cA[channel];
			color_a_grad[channel] += dcolor[channel];
		}
	}

	color_after.x -= weight * color[0];
	color_after.y -= weight * color[1];
	color_after.z -= weight * color[2];
	// The cap keeps 1 - alpha >= 1e-4, so this division needs no epsilon.
	const float inv_one_minus = 1.0f / one_minus_alpha;
	float dL_dalpha = (transmittance * color[0] - color_after.x * inv_one_minus) * pixel_grad.x
		+ (transmittance * color[1] - color_after.y * inv_one_minus) * pixel_grad.y
		+ (transmittance * color[2] - color_after.z * inv_one_minus) * pixel_grad.z;
	dL_dalpha += alpha_aux_common * inv_one_minus;
	dL_dalpha += background_common * inv_one_minus;
	transmittance *= one_minus_alpha;

	// A capped alpha takes no gradient; d alpha / d tau = 1 - alpha.
	dL_dtau = alpha_capped ? 0.0f : dL_dalpha * (1.0f - alpha_raw);
}

// Add the screen adjoints of one fragment to the sums of its bucket thread, in the order of dL_dscreen.
__device__ __forceinline__ void addFragmentAdjoint(const ScreenFragmentAdjoint& fragment_adjoint,
	float* screen_grad)
{
	screen_grad[0] += fragment_adjoint.c_f00;
	screen_grad[1] += fragment_adjoint.c_f01;
	screen_grad[2] += fragment_adjoint.c_f11;
	screen_grad[3] += fragment_adjoint.c_300;
	screen_grad[4] += fragment_adjoint.c_301;
	screen_grad[5] += fragment_adjoint.c_311;
	screen_grad[6] += fragment_adjoint.a2x;
	screen_grad[7] += fragment_adjoint.a2y;
	screen_grad[8] += fragment_adjoint.ex;
	screen_grad[9] += fragment_adjoint.ey;
	screen_grad[10] += fragment_adjoint.q0;
	screen_grad[11] += fragment_adjoint.lambda_int2;
	screen_grad[12] += fragment_adjoint.ratio_sum;
	screen_grad[13] += fragment_adjoint.ratio_difference;
}

// Add the adjoints that one bucket thread summed for its primitive, with one atomic for each adjoint.
template <class Kernel, ColorMode COLOR>
__device__ __forceinline__ void addBucketAdjoints(const uint32_t primitive, const float* color_a_grad,
	const float* color_b_grad, const float* screen_grad, const float* shape_grad, float* dL_dcolors,
	float* dL_dcolors_b, float* dL_dscreen, float* dL_dshape_screen)
{
	for (int channel = 0; channel < 3; channel++) {
		atomicAdd(&dL_dcolors[3 * primitive + channel], color_a_grad[channel]);
		if constexpr (COLOR == ColorMode::PerVertex)
			atomicAdd(&dL_dcolors_b[3 * primitive + channel], color_b_grad[channel]);
	}
	for (int component = 0; component < UNI_SCREEN_ADJOINTS; component++)
		atomicAdd(&dL_dscreen[UNI_SCREEN_ADJOINTS * primitive + component], screen_grad[component]);
	if constexpr (Kernel::kShapeParams > 0) {
		for (int component = 0; component < UNI_SHAPE_ADJOINTS; component++)
			atomicAdd(&dL_dshape_screen[UNI_SHAPE_ADJOINTS * primitive + component], shape_grad[component]);
	}
}

// Backward of bucket b of a tile: thread l owns entry 32 b + l of the depth-sorted tile list.
template <class Kernel, ColorMode COLOR>
__global__ void __launch_bounds__(32)
primitiveBucketBackwardCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ accepted_fragment_mask,
	const float4* __restrict__ bucket_color_transmittance,
	const uint32_t* __restrict__ bucket_tile_index,
	const uint32_t bucket_count,
	int W, int H,
	const float* __restrict__ bg_color,
	const float4* __restrict__ conic_f,
	const float2* __restrict__ b_image,
	const float2* __restrict__ a_image,
	const float4* __restrict__ bisectors,
	const float4* __restrict__ aniso,
	const float* __restrict__ colors,
	const float* __restrict__ colors_b,
	const float* __restrict__ final_Ts,
	const float* __restrict__ foreground,
	const float* __restrict__ dL_dpixels,
	const float* __restrict__ dL_depths,
	float* __restrict__ dL_dcolors,
	float* __restrict__ dL_dcolors_b,
	float* __restrict__ dL_dscreen,
	const float* __restrict__ kernel_records,
	float* __restrict__ dL_dshape_screen)
{
	// The 32 threads pass the tile pixels in a diagonal schedule and add one atomic per adjoint.
	const uint32_t bucket = blockIdx.x;
	const uint32_t lane = threadIdx.x;
	if (bucket >= bucket_count)
		return;
	const uint32_t tile = bucket_tile_index[bucket];
	if (tile == 0xffffffffu)
		return;

	const uint32_t grid_width = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 range = ranges[tile];
	const uint32_t bucket_base = (range.x >> 5) + tile;
	if (bucket < bucket_base)
		return;
	const uint32_t local_bucket = bucket - bucket_base;
	const uint32_t local_entry = local_bucket * 32 + lane;
	const uint32_t instance = range.x + local_entry;
	const bool valid_primitive = instance < range.y;

	const BucketPrimitive entry = loadBucketPrimitive<COLOR>(valid_primitive, instance, point_list, conic_f,
		bisectors, aniso, a_image, b_image, colors, colors_b);

	const float ex = entry.B2.x - entry.A2.x;
	const float ey = entry.B2.y - entry.A2.y;
	// The kernel reads the values that each lane stages for its primitive.
	__shared__ float staged[(Kernel::kBackwardValues > 0 ? Kernel::kBackwardValues : 1) * 32];
	Kernel::stage_backward(valid_primitive, kernel_records, entry.primitive, staged + lane, 32);
	const Kernel kernel = Kernel::from_staged(staged + lane, 32);
	// The alpha cap of the forward render.
	const float alpha_cap = 0.9999f;
	float color_a_grad[3] = {}, color_b_grad[3] = {}, screen_grad[UNI_SCREEN_ADJOINTS] = {};
	// dL/dgamma' and dL/dgamma of the kernel exponents.
	float shape_grad[UNI_SHAPE_ADJOINTS] = {};

	const uint32_t tile_x = tile % grid_width;
	const uint32_t tile_y = tile / grid_width;
	const uint32_t x0 = tile_x * BLOCK_X;
	const uint32_t y0 = tile_y * BLOCK_Y;
	const uint32_t n_pixels = W * H;

	float3 color_after = {}, pixel_grad = {};
	float transmittance = 0.0f, alpha_aux_common = 0.0f, background_common = 0.0f;
	uint32_t mask_word = 0;

	__shared__ float4 shared_after_transmittance[32];
	__shared__ float4 shared_pixel_grad_aux[32];
	__shared__ float shared_background_common[32];
	const float4* bucket_state = bucket_color_transmittance + size_t(bucket) * BLOCK_SIZE;

	for (int diagonal = 0; diagonal < BLOCK_SIZE + 31; diagonal++) {
		if ((diagonal & 31) == 0) {
			stageBucketPixels(lane, diagonal, x0, y0, W, H, n_pixels, bucket_state, final_Ts, foreground,
				dL_dpixels, dL_depths, bg_color, shared_after_transmittance, shared_pixel_grad_aux,
				shared_background_common);
			__syncwarp();
		}

		if (diagonal > 0)
			shiftPixelState(color_after, transmittance, pixel_grad, alpha_aux_common, background_common);

		const int slot_index = diagonal - int(lane);
		const bool slot_valid = slot_index >= 0 && slot_index < BLOCK_SIZE;
		uint32_t px = 0;
		uint32_t py = 0;
		bool valid_pixel = false;
		if (slot_valid) {
			const uint2 local_pix = bucketSlotLocalPixel(uint32_t(slot_index));
			px = x0 + local_pix.x;
			py = y0 + local_pix.y;
			valid_pixel = px < W && py < H;
		}
		if (lane == 0 && slot_valid && valid_pixel)
			loadPixelState(diagonal & 31, shared_after_transmittance, shared_pixel_grad_aux,
				shared_background_common, color_after, transmittance, pixel_grad, alpha_aux_common,
				background_common);

		if (valid_primitive && slot_valid && ((slot_index & 31) == 0))
			mask_word = accepted_fragment_mask[size_t(instance) * NUM_WARPS + (slot_index >> 5)];
		const bool accepted = valid_primitive && valid_pixel && ((mask_word >> (slot_index & 31)) & 1u);
		if (!accepted)
			continue;

		// Recompute the fragment as the Training render evaluates it.
		const float dx = float(px) - entry.A2.x, dy = float(py) - entry.A2.y;
		const ScreenFragment<Kernel> fragment = screenEvaluateFragment(kernel, entry.cf, entry.taper, entry.zAB,
			ex, ey, dx, dy);
		if (!fragment.keep)
			continue;
		float dL_dtau, dL_dt_bar;
		replayFragment<Kernel, COLOR>(fragment, alpha_cap, entry.cA, entry.cB, pixel_grad, alpha_aux_common,
			background_common, color_after, transmittance, color_a_grad, color_b_grad, dL_dtau, dL_dt_bar);
		const ScreenFragmentAdjoint fragment_adjoint = screenFragmentAdjoint<Kernel, COLOR>(
			kernel, fragment, entry.cf, entry.taper, entry.zAB, ex, ey, dx, dy, dL_dtau, dL_dt_bar);
		addFragmentAdjoint(fragment_adjoint, screen_grad);
		shape_grad[0] += fragment_adjoint.gamma_filtered;
		shape_grad[1] += fragment_adjoint.gamma;
	}

	if (valid_primitive)
		addBucketAdjoints<Kernel, COLOR>(entry.primitive, color_a_grad, color_b_grad, screen_grad, shape_grad,
			dL_dcolors, dL_dcolors_b, dL_dscreen, dL_dshape_screen);
}

// Loads of one primitive and the Jacobian, the frame, the ray and the factors of K at its midpoint.
struct MidpointFrame
{
	int pt_offset;
	float3 Aw, Bw;
	const float* U;
	// The record of the kernel (Beta: gamma, with the sign bit of a clamp); zero for a kernel without a shape.
	float record, ex, ey, amplitude;
	float inv_z, inv_z2;
	float3 R0, R1, R2;
	// The Jacobian view point of the kernel, and the clamps of its x, y and of the ray.
	bool clamped_x, clamped_y, clamped_ray;
	float jacobian_x, jacobian_y;
	float3 jx, jy;
	ScreenKernelFrame frame;
	float inverse_ray_norm, inverse_point_norm;
	float3 ray;
	ScreenAmplitudeFactors factors;
};

// Load one primitive and recompute the Jacobian, the frame, the ray and the factors of K of the preprocess.
template <class Kernel>
__device__ __forceinline__ MidpointFrame midpointFrame(const int idx, const float2* b_image,
	const float2* a_image, const float* segment_points, const float* amplitudes, const float* viewmatrix,
	const glm::vec3* cam_pos, const float focal_x, const float focal_y, const float* uni, const float* kernel_records,
	const float jacobian_limit_x, const float jacobian_limit_y)
{
	const float2 A2 = a_image[idx];
	const float2 B2 = b_image[idx];
	// Primitive idx owns the two points A and B in segment_points.
	const int pt_offset = 6 * idx;
	const float3 Aw = {segment_points[pt_offset + 0], segment_points[pt_offset + 1],
		segment_points[pt_offset + 2]};
	const float3 Bw = {segment_points[pt_offset + 3], segment_points[pt_offset + 4],
		segment_points[pt_offset + 5]};
	const float* U = uni + UNI_CHANNELS * idx;
	const float3 camera = {cam_pos->x, cam_pos->y, cam_pos->z};
	float record = 0.0f;
	if constexpr (Kernel::kShapeParams > 0)
		record = kernel_records[idx];
	const float ex = B2.x - A2.x, ey = B2.y - A2.y;
	const float amplitude = amplitudes[idx];

	// Recompute the pinhole Jacobian (jx, jy) at the 3D midpoint, the frame, the ray and the factors of K.
	const float3 midpoint_world = {0.5f * (Aw.x + Bw.x), 0.5f * (Aw.y + Bw.y), 0.5f * (Aw.z + Bw.z)};
	const float3 midpoint_view = transformPoint4x3(midpoint_world, viewmatrix);
	const float inv_z = 1.0f / midpoint_view.z;
	const float inv_z2 = inv_z * inv_z;
	const float3 R0 = {viewmatrix[0], viewmatrix[4], viewmatrix[8]};
	const float3 R1 = {viewmatrix[1], viewmatrix[5], viewmatrix[9]};
	const float3 R2 = {viewmatrix[2], viewmatrix[6], viewmatrix[10]};
	// The view point (x, y, z) of the Jacobian; the kernel can clamp x / z and y / z to the limits.
	float jacobian_x, jacobian_y;
	const bool clamped_x = Kernel::jacobian_view(midpoint_view.x, midpoint_view.z, inv_z, jacobian_limit_x,
		jacobian_x);
	const bool clamped_y = Kernel::jacobian_view(midpoint_view.y, midpoint_view.z, inv_z, jacobian_limit_y,
		jacobian_y);
	const float3 jx = {focal_x * (R0.x * inv_z - jacobian_x * R2.x * inv_z2),
		focal_x * (R0.y * inv_z - jacobian_x * R2.y * inv_z2),
		focal_x * (R0.z * inv_z - jacobian_x * R2.z * inv_z2)};
	const float3 jy = {focal_y * (R1.x * inv_z - jacobian_y * R2.x * inv_z2),
		focal_y * (R1.y * inv_z - jacobian_y * R2.y * inv_z2),
		focal_y * (R1.z * inv_z - jacobian_y * R2.z * inv_z2)};
	const ScreenKernelFrame frame = screenKernelFrame(U, jx, jy);
	const float3 raw = {midpoint_world.x - camera.x, midpoint_world.y - camera.y,
		midpoint_world.z - camera.z};
	const float inverse_ray_norm = rsqrtf(dotFloat3(raw, raw));
	float3 ray = {raw.x * inverse_ray_norm, raw.y * inverse_ray_norm, raw.z * inverse_ray_norm};
	// A clamped view point takes the ray d = R^T v / |v| through the clamped view point v.
	const bool clamped_ray = clamped_x || clamped_y;
	float inverse_point_norm = 0.0f;
	if (clamped_ray) {
		const float3 point = {jacobian_x, jacobian_y, midpoint_view.z};
		inverse_point_norm = rsqrtf(dotFloat3(point, point));
		const float3 unit = {point.x * inverse_point_norm, point.y * inverse_point_norm,
			point.z * inverse_point_norm};
		ray = transformVec4x3Transpose(unit, viewmatrix);
	}
	const ScreenAmplitudeFactors factors = screenAmplitudeFactors(frame, jx, jy, ray, ex, ey);
	return {pt_offset, Aw, Bw, U, record, ex, ey, amplitude, inv_z, inv_z2, R0, R1, R2, clamped_x, clamped_y,
		clamped_ray, jacobian_x, jacobian_y, jx, jy, frame, inverse_ray_norm, inverse_point_norm, ray, factors};
}

// Adjoints of the constants of K of one primitive; dL_dkappa0_2 holds a value for SPAGHETTI_ETA >= 2 only.
struct KernelConstantAdjoint
{
	float dL_damplitude, dL_dA, log_normal, dL_dW, dL_dmetric, dL_dkappa0_2;
};

// Adjoints of Q0 = rho_theta A |n| and of lambda_int, or of kappa0 in its slot for SPAGHETTI_ETA >= 2.
__device__ __forceinline__ KernelConstantAdjoint kernelConstantAdjoint(const float* adj,
	const float amplitude, const ScreenAmplitudeFactors& factors)
{
#if SPAGHETTI_ETA >= SPAGHETTI_ETA_ARC_LENGTH
	// Q0 = rho_theta A |n|; adj[11] holds dL/d(kappa0^2), which adds no term to |n|, W or h.
	const float dL_dq0 = adj[10], dL_dkappa0_2 = adj[11];
	const float rho = fmaxf(amplitude, 0.0f);
	const float A = factors.transverse_product;
	const float N = factors.normal_norm;
	const float dL_damplitude = (amplitude > 0.0f) ? dL_dq0 * A * N : 0.0f;
	const float dL_dA = dL_dq0 * rho * N;
	const float log_normal = dL_dq0 * rho * A * N;
	const float dL_dW = 0.0f;
	const float dL_dmetric = 0.0f;
	return {dL_damplitude, dL_dA, log_normal, dL_dW, dL_dmetric, dL_dkappa0_2};
#else
	// Q0 = rho_theta A |n| and lambda_int^2 = h / (|n| W)^2, with rho_theta clamped at zero.
	const float dL_dq0 = adj[10], dL_dlambda_int2 = adj[11];
	const float rho = fmaxf(amplitude, 0.0f);
	const float A = factors.transverse_product;
	const float W = factors.ray_product;
	const float N = factors.normal_norm;
	const float inverse_nw = 1.0f / (N * W);
	const float lambda_int2 = factors.metric * inverse_nw * inverse_nw;
	const float dL_damplitude = (amplitude > 0.0f) ? dL_dq0 * A * N : 0.0f;
	const float dL_dA = dL_dq0 * rho * N;
	// |n| dL/d|n|: Q0 holds |n| and lambda_int^2 holds |n|^-2.
	const float log_normal = dL_dq0 * rho * A * N - 2.0f * dL_dlambda_int2 * lambda_int2;
	const float dL_dW = -2.0f * dL_dlambda_int2 * lambda_int2 / W;
	const float dL_dmetric = dL_dlambda_int2 * inverse_nw * inverse_nw;
	return {dL_damplitude, dL_dA, log_normal, dL_dW, dL_dmetric, 0.0f};
#endif
}

// Adjoints of c_3 = M M^T + s3d^2 J J^T, of |n|, A and W to e, J = [jx; jy], R, the scales s and the ray.
__device__ __forceinline__ void covarianceAdjoint(const float* adj, const float g00, const float g01,
	const float g11, const KernelConstantAdjoint& constant_adjoint, const MidpointFrame& mid, float& dL_dex,
	float& dL_dey, float3& dL_djx, float3& dL_djy, float (&dL_dR)[3][3], float (&dL_ds)[3], float3& dL_dray)
{
	const ScreenKernelFrame& frame = mid.frame;
	const ScreenAmplitudeFactors& factors = mid.factors;
	const float3 jx = mid.jx, jy = mid.jy, ray = mid.ray;
	const float ex = mid.ex, ey = mid.ey, N = factors.normal_norm;
	const float dL_dA = constant_adjoint.dL_dA, dL_dW = constant_adjoint.dL_dW;
	const float log_normal = constant_adjoint.log_normal, dL_dmetric = constant_adjoint.dL_dmetric;
	// h = sum_j w_j^2 with w = M^T e_perp, and each 01 adjoint counts both entries.
	float dL_dM[2][3];
	float edge_x = 0.0f, edge_y = 0.0f;
	for (int j = 0; j < 3; j++) {
		const float w = factors.edge_weight[j];
		// A zero w_j takes no gradient, also where the adjoint of h overflows as W vanishes.
		const float dL_dw = (w == 0.0f) ? 0.0f : 2.0f * dL_dmetric * w;
		dL_dM[0][j] = 2.0f * g00 * frame.M[0][j] + g01 * frame.M[1][j] - dL_dw * ey;
		dL_dM[1][j] = g01 * frame.M[0][j] + 2.0f * g11 * frame.M[1][j] + dL_dw * ex;
		edge_x += dL_dw * frame.M[1][j];
		edge_y -= dL_dw * frame.M[0][j];
	}
	dL_dex = adj[8] + edge_x;
	dL_dey = adj[9] + edge_y;

	// J enters s3d^2 J J^T, M = J R S and |n| = |jx x jy|.
	const float filter = frame.filter_variance;
	const float normal_weight = log_normal / (N * N);
	const float3 n = factors.normal;
	dL_djx = {
		filter * (2.0f * g00 * jx.x + g01 * jy.x) + normal_weight * (jy.y * n.z - jy.z * n.y),
		filter * (2.0f * g00 * jx.y + g01 * jy.y) + normal_weight * (jy.z * n.x - jy.x * n.z),
		filter * (2.0f * g00 * jx.z + g01 * jy.z) + normal_weight * (jy.x * n.y - jy.y * n.x)};
	dL_djy = {
		filter * (g01 * jx.x + 2.0f * g11 * jy.x) + normal_weight * (n.y * jx.z - n.z * jx.y),
		filter * (g01 * jx.y + 2.0f * g11 * jy.y) + normal_weight * (n.z * jx.x - n.x * jx.z),
		filter * (g01 * jx.z + 2.0f * g11 * jy.z) + normal_weight * (n.x * jx.y - n.y * jx.x)};
	for (int j = 0; j < 3; j++) {
		const float s = frame.s[j];
		dL_djx.x += dL_dM[0][j] * s * frame.R[0][j];
		dL_djx.y += dL_dM[0][j] * s * frame.R[1][j];
		dL_djx.z += dL_dM[0][j] * s * frame.R[2][j];
		dL_djy.x += dL_dM[1][j] * s * frame.R[0][j];
		dL_djy.y += dL_dM[1][j] * s * frame.R[1][j];
		dL_djy.z += dL_dM[1][j] * s * frame.R[2][j];
		dL_dR[0][j] = s * (dL_dM[0][j] * jx.x + dL_dM[1][j] * jy.x);
		dL_dR[1][j] = s * (dL_dM[0][j] * jx.y + dL_dM[1][j] * jy.y);
		dL_dR[2][j] = s * (dL_dM[0][j] * jx.z + dL_dM[1][j] * jy.z);
		dL_ds[j] = dL_dM[0][j] * frame.P[0][j] + dL_dM[1][j] * frame.P[1][j];
	}
	// A = s_0 (s_1 + s_2) / 2.
	dL_ds[0] += 0.5f * dL_dA * (frame.s[1] + frame.s[2]);
	dL_ds[1] += 0.5f * dL_dA * frame.s[0];
	dL_ds[2] += 0.5f * dL_dA * frame.s[0];
	// dW/dp_j = u_j pi_j and dW/ds_0 = u_1 p_1 s_2 + u_2 p_2 s_1, and so on for s_1 and s_2.
	const float* u = factors.ray_weight;
	const float* p = factors.ray_component;
	dL_ds[0] += dL_dW * (u[1] * p[1] * frame.s[2] + u[2] * p[2] * frame.s[1]);
	dL_ds[1] += dL_dW * (u[0] * p[0] * frame.s[2] + u[2] * p[2] * frame.s[0]);
	dL_ds[2] += dL_dW * (u[0] * p[0] * frame.s[1] + u[1] * p[1] * frame.s[0]);
	dL_dray = {0.0f, 0.0f, 0.0f};
	for (int j = 0; j < 3; j++) {
		const float dL_dp = dL_dW * u[j] * factors.other_product[j];
		dL_dR[0][j] += dL_dp * ray.x;
		dL_dR[1][j] += dL_dp * ray.y;
		dL_dR[2][j] += dL_dp * ray.z;
		dL_dray.x += dL_dp * frame.R[0][j];
		dL_dray.y += dL_dp * frame.R[1][j];
		dL_dray.z += dL_dp * frame.R[2][j];
	}
}

// d = (m - c) / |m - c| with m the segment midpoint and c the camera, or d = R^T v / |v| for a clamped view point v.
__device__ __forceinline__ float3 rayAdjoint(const float3 dL_dray, const MidpointFrame& mid,
	const float* viewmatrix)
{
	const float3 ray = mid.ray, R0 = mid.R0, R1 = mid.R1, R2 = mid.R2;
	const float inverse_ray_norm = mid.inverse_ray_norm, inverse_point_norm = mid.inverse_point_norm;
	const float jacobian_x = mid.jacobian_x, jacobian_y = mid.jacobian_y, inv_z = mid.inv_z;
	const bool clamped_x = mid.clamped_x, clamped_y = mid.clamped_y;
	const float radial = dotFloat3(dL_dray, ray);
	float3 dL_dmid_ray = {(dL_dray.x - radial * ray.x) * inverse_ray_norm,
		(dL_dray.y - radial * ray.y) * inverse_ray_norm, (dL_dray.z - radial * ray.z) * inverse_ray_norm};
	if (mid.clamped_ray) {
		// A clamped component of v is z times the limit, so it adds to the adjoint of z alone.
		const float3 tangent = {dL_dray.x - radial * ray.x, dL_dray.y - radial * ray.y,
			dL_dray.z - radial * ray.z};
		const float3 dL_dpoint = {dotFloat3(R0, tangent) * inverse_point_norm,
			dotFloat3(R1, tangent) * inverse_point_norm, dotFloat3(R2, tangent) * inverse_point_norm};
		const float3 dL_dview = {clamped_x ? 0.0f : dL_dpoint.x, clamped_y ? 0.0f : dL_dpoint.y,
			dL_dpoint.z + (clamped_x ? dL_dpoint.x * jacobian_x * inv_z : 0.0f)
				+ (clamped_y ? dL_dpoint.y * jacobian_y * inv_z : 0.0f)};
		dL_dmid_ray = transformVec4x3Transpose(dL_dview, viewmatrix);
	}
	return dL_dmid_ray;
}

// Adjoint of the unit quaternion of one primitive from the adjoint of its rotation.
__device__ __forceinline__ void quaternionAdjoint(const float* U, const float (&dL_dR)[3][3],
	float* dL_dquaternion)
{
	// R(q) of the unit quaternion (w, x, y, z).
	const float qw = U[0];
	const float qx = U[1];
	const float qy = U[2];
	const float qz = U[3];
	dL_dquaternion[0] = 2.0f * (-qz * dL_dR[0][1] + qy * dL_dR[0][2] + qz * dL_dR[1][0]
		- qx * dL_dR[1][2] - qy * dL_dR[2][0] + qx * dL_dR[2][1]);
	dL_dquaternion[1] = 2.0f * (qy * dL_dR[0][1] + qz * dL_dR[0][2] + qy * dL_dR[1][0]
		- 2.0f * qx * dL_dR[1][1] - qw * dL_dR[1][2] + qz * dL_dR[2][0]
		+ qw * dL_dR[2][1] - 2.0f * qx * dL_dR[2][2]);
	dL_dquaternion[2] = 2.0f * (-2.0f * qy * dL_dR[0][0] + qx * dL_dR[0][1] + qw * dL_dR[0][2]
		+ qx * dL_dR[1][0] + qz * dL_dR[1][2] - qw * dL_dR[2][0]
		+ qz * dL_dR[2][1] - 2.0f * qy * dL_dR[2][2]);
	dL_dquaternion[3] = 2.0f * (-2.0f * qz * dL_dR[0][0] - qw * dL_dR[0][1] + qx * dL_dR[0][2]
		+ qw * dL_dR[1][0] - 2.0f * qz * dL_dR[1][1] + qy * dL_dR[1][2]
		+ qx * dL_dR[2][0] + qy * dL_dR[2][1]);
}

// jx = f_x (R0 / z - x R2 / z^2) and jy = f_y (R1 / z - y R2 / z^2) at the Jacobian view point (x, y, z).
__device__ __forceinline__ float3 jacobianAdjoint(const float3 dL_djx, const float3 dL_djy,
	const MidpointFrame& mid, const float focal_x, const float focal_y, const float* viewmatrix)
{
	const float3 R0 = mid.R0, R1 = mid.R1, R2 = mid.R2;
	const float inv_z = mid.inv_z, inv_z2 = mid.inv_z2, jacobian_x = mid.jacobian_x, jacobian_y = mid.jacobian_y;
	const bool clamped_x = mid.clamped_x, clamped_y = mid.clamped_y;
	const float dL_dJx0 = dotFloat3(dL_djx, R0);
	const float dL_dJx2 = dotFloat3(dL_djx, R2);
	const float dL_dJy1 = dotFloat3(dL_djy, R1);
	const float dL_dJy2 = dotFloat3(dL_djy, R2);
	const float inv_z3 = inv_z2 * inv_z;
	// A clamped tx = z clamp(x / z) gives dJ02/dx = 0 and dJ02/dz = f_x tx / z^3.
	const float3 dL_dmid_view = {clamped_x ? 0.0f : -dL_dJx2 * focal_x * inv_z2,
		clamped_y ? 0.0f : -dL_dJy2 * focal_y * inv_z2,
		-dL_dJx0 * focal_x * inv_z2 + (clamped_x ? 1.0f : 2.0f) * dL_dJx2 * focal_x * jacobian_x * inv_z3
			- dL_dJy1 * focal_y * inv_z2 + (clamped_y ? 1.0f : 2.0f) * dL_dJy2 * focal_y * jacobian_y * inv_z3};
	return transformVec4x3Transpose(dL_dmid_view, viewmatrix);
}

// The preprocess projects each endpoint exactly, so each takes its own perspective derivative.
__device__ __forceinline__ void endpointProjectionAdjoint(const float* adj, const float dL_dex,
	const float dL_dey, const float3 Aw, const float3 Bw, const float focal_x, const float focal_y,
	const float* viewmatrix, float3& dL_dA_proj, float3& dL_dB_proj)
{
	const float3 A_view = transformPoint4x3(Aw, viewmatrix);
	const float3 B_view = transformPoint4x3(Bw, viewmatrix);
	// With ratio = z_c / z, the factor (za - zb) (za + zb) keeps the cancellation exact.
	const float za = A_view.z;
	const float zb = B_view.z;
	const float depth_numerator = 0.25f * (adj[12] * ((za - zb) * (za + zb)) + adj[13] * (za * za + zb * zb));
	const float dL_dz_a = depth_numerator / (za * za * zb);
	const float dL_dz_b = -depth_numerator / (za * zb * zb);

	// A2 = B2 - e, so dL/dB2 = dL/de and dL/dA2 = adj[6:8] - dL/de.
	const float dL_dA2x = adj[6] - dL_dex;
	const float dL_dA2y = adj[7] - dL_dey;
	// pix = focal p_view.xy / p_view.z + centre, at the view position of each endpoint.
	const float iza = 1.0f / A_view.z;
	const float izb = 1.0f / B_view.z;
	const float3 dL_dA_view = {dL_dA2x * focal_x * iza, dL_dA2y * focal_y * iza,
		-dL_dA2x * focal_x * A_view.x * iza * iza - dL_dA2y * focal_y * A_view.y * iza * iza + dL_dz_a};
	const float3 dL_dB_view = {dL_dex * focal_x * izb, dL_dey * focal_y * izb,
		-dL_dex * focal_x * B_view.x * izb * izb - dL_dey * focal_y * B_view.y * izb * izb + dL_dz_b};
	dL_dA_proj = transformVec4x3Transpose(dL_dA_view, viewmatrix);
	dL_dB_proj = transformVec4x3Transpose(dL_dB_view, viewmatrix);
}

// Add the adjoints of the shape, the quaternion, the scales, the amplitude and the two points of one primitive.
template <class Kernel>
__device__ __forceinline__ void writeParameterAdjoints(const int idx, const int pt_offset, const float dL_dshape,
	const float* dL_dquaternion, const float* dL_ds, const float dL_damplitude, const float3 dL_dmid_world,
	const float3 dL_dmid_ray, const float3 dL_dA_proj, const float3 dL_dB_proj, float* dL_dkernel_shape,
	float* dL_duni, float* dL_damplitudes, float* dL_dsegment_points)
{
	if constexpr (Kernel::kShapeParams > 0)
		dL_dkernel_shape[idx] += dL_dshape;
	// uni holds the quaternion in 0:4, the scales in 4:7 and the detached 3D filter in 7.
	for (int q = 0; q < 4; q++)
		dL_duni[UNI_CHANNELS * idx + q] += dL_dquaternion[q];
	for (int q = 0; q < 3; q++)
		dL_duni[UNI_CHANNELS * idx + 4 + q] += dL_ds[q];
	dL_damplitudes[idx] += dL_damplitude;
	dL_dsegment_points[pt_offset + 0] += 0.5f * (dL_dmid_world.x + dL_dmid_ray.x) + dL_dA_proj.x;
	dL_dsegment_points[pt_offset + 1] += 0.5f * (dL_dmid_world.y + dL_dmid_ray.y) + dL_dA_proj.y;
	dL_dsegment_points[pt_offset + 2] += 0.5f * (dL_dmid_world.z + dL_dmid_ray.z) + dL_dA_proj.z;
	dL_dsegment_points[pt_offset + 3] += 0.5f * (dL_dmid_world.x + dL_dmid_ray.x) + dL_dB_proj.x;
	dL_dsegment_points[pt_offset + 4] += 0.5f * (dL_dmid_world.y + dL_dmid_ray.y) + dL_dB_proj.y;
	dL_dsegment_points[pt_offset + 5] += 0.5f * (dL_dmid_world.z + dL_dmid_ray.z) + dL_dB_proj.z;
}

#if SPAGHETTI_ETA >= SPAGHETTI_ETA_ARC_LENGTH
// kappa0^2 = |u|^2 with u = (B - A) / s_0, so dB = -dA = 2 u / s_0 and ds_0 = -2 |u|^2 / s_0.
__device__ __forceinline__ void kappa0Adjoint(const int idx, const int pt_offset, const float3 Aw,
	const float3 Bw, const ScreenKernelFrame& frame, const float dL_dkappa0_2, float* dL_duni,
	float* dL_dsegment_points)
{
	const float inverse_s0 = 1.0f / frame.s[0];
	const float3 scaled_segment = {(Bw.x - Aw.x) * inverse_s0, (Bw.y - Aw.y) * inverse_s0,
		(Bw.z - Aw.z) * inverse_s0};
	const float segment_weight = 2.0f * dL_dkappa0_2 * inverse_s0;
	dL_duni[UNI_CHANNELS * idx + 4] -= segment_weight * dotFloat3(scaled_segment, scaled_segment);
	dL_dsegment_points[pt_offset + 0] -= segment_weight * scaled_segment.x;
	dL_dsegment_points[pt_offset + 1] -= segment_weight * scaled_segment.y;
	dL_dsegment_points[pt_offset + 2] -= segment_weight * scaled_segment.z;
	dL_dsegment_points[pt_offset + 3] += segment_weight * scaled_segment.x;
	dL_dsegment_points[pt_offset + 4] += segment_weight * scaled_segment.y;
	dL_dsegment_points[pt_offset + 5] += segment_weight * scaled_segment.z;
}
#endif

// Map the screen adjoints that the bucket backward summed for each primitive onto its parameters.
template <class Kernel>
__global__ void screenPostprocessCUDA(
	const int P,
	const float2* __restrict__ b_image,
	const float2* __restrict__ a_image,
	const float* __restrict__ segment_points,
	const float* __restrict__ amplitudes,
	const float* __restrict__ viewmatrix,
	const glm::vec3* __restrict__ cam_pos,
	const float focal_x, const float focal_y,
	const float* __restrict__ uni,
	const float* __restrict__ dL_dscreen,
	float* __restrict__ dL_damplitudes,
	float* __restrict__ dL_dsegment_points,
	float* __restrict__ dL_duni,
	const float* __restrict__ kernel_records,
	const float* __restrict__ dL_dshape_screen,
	float* __restrict__ dL_dkernel_shape,
	const float jacobian_limit_x, const float jacobian_limit_y)
{
	const int idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// The adjoints of c_f[3], c_3[3], A2[2], e[2], Q0, lambda_int^2, ratio_sum and ratio_difference.
	float adj[UNI_SCREEN_ADJOINTS];
	bool active = false;
	for (int q = 0; q < UNI_SCREEN_ADJOINTS; q++) {
		adj[q] = dL_dscreen[UNI_SCREEN_ADJOINTS * idx + q];
		active |= (adj[q] != 0.0f);
	}
	// The summed adjoints dL/dgamma' and dL/dgamma of the kernel exponents.
	float dL_dgamma_filtered = 0.0f, dL_dgamma = 0.0f;
	if constexpr (Kernel::kShapeParams > 0) {
		dL_dgamma_filtered = dL_dshape_screen[UNI_SHAPE_ADJOINTS * idx];
		dL_dgamma = dL_dshape_screen[UNI_SHAPE_ADJOINTS * idx + 1];
		active |= dL_dgamma_filtered != 0.0f || dL_dgamma != 0.0f;
	}
	if (!active)
		return;

	const MidpointFrame mid = midpointFrame<Kernel>(idx, b_image, a_image, segment_points, amplitudes, viewmatrix,
		cam_pos, focal_x, focal_y, uni, kernel_records, jacobian_limit_x, jacobian_limit_y);
	const KernelConstantAdjoint constant_adjoint = kernelConstantAdjoint(adj, mid.amplitude, mid.factors);

	// c_f = c_3 + B and taper = c_3, so both adjoints add to the adjoint g of c_3.
	const float g00 = adj[0] + adj[3];
	const float g01 = adj[1] + adj[4];
	const float g11 = adj[2] + adj[5];
	// dL/db of a kernel with a shape parameter.
	float dL_dshape = 0.0f;
	if constexpr (Kernel::kShapeParams > 0)
		dL_dshape = Kernel::shape_adjoint(mid.record, dL_dgamma, dL_dgamma_filtered);

	float dL_dex, dL_dey, dL_dR[3][3], dL_ds[3];
	float3 dL_djx, dL_djy, dL_dray;
	covarianceAdjoint(adj, g00, g01, g11, constant_adjoint, mid, dL_dex, dL_dey, dL_djx, dL_djy, dL_dR, dL_ds,
		dL_dray);
	const float3 dL_dmid_ray = rayAdjoint(dL_dray, mid, viewmatrix);
	float dL_dquaternion[4];
	quaternionAdjoint(mid.U, dL_dR, dL_dquaternion);
	const float3 dL_dmid_world = jacobianAdjoint(dL_djx, dL_djy, mid, focal_x, focal_y, viewmatrix);
	float3 dL_dA_proj, dL_dB_proj;
	endpointProjectionAdjoint(adj, dL_dex, dL_dey, mid.Aw, mid.Bw, focal_x, focal_y, viewmatrix, dL_dA_proj,
		dL_dB_proj);

	writeParameterAdjoints<Kernel>(idx, mid.pt_offset, dL_dshape, dL_dquaternion, dL_ds,
		constant_adjoint.dL_damplitude, dL_dmid_world, dL_dmid_ray, dL_dA_proj, dL_dB_proj, dL_dkernel_shape, dL_duni,
		dL_damplitudes, dL_dsegment_points);
#if SPAGHETTI_ETA >= SPAGHETTI_ETA_ARC_LENGTH
	kappa0Adjoint(idx, mid.pt_offset, mid.Aw, mid.Bw, mid.frame, constant_adjoint.dL_dkappa0_2, dL_duni,
		dL_dsegment_points);
#endif
}

template <class Kernel>
void BACKWARD::render(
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
	float* dL_dkernel_shape)
{
	// Limits of x / z and y / z of the Jacobian clamp of the kernel.
	const float jacobian_limit_x = Kernel::jacobian_limit(W, focal_x);
	const float jacobian_limit_y = Kernel::jacobian_limit(H, focal_y);
	// One bucket kernel for each colour law.
	auto bucket_kernel = primitiveBucketBackwardCUDA<Kernel, ColorMode::PerSegment>;
	if (color_mode == ColorMode::PerVertex)
		bucket_kernel = primitiveBucketBackwardCUDA<Kernel, ColorMode::PerVertex>;
	bucket_kernel<<<bucket_count, 32>>>(ranges, point_list, accepted_fragment_mask,
		bucket_color_transmittance, bucket_tile_index, bucket_count, W, H, bg_color, conic_f,
		b_image, a_image, bisectors, aniso, colors, colors_b, final_Ts, foreground, dL_dpixels,
		dL_depths, dL_dcolors, dL_dcolors_b, dL_dscreen, kernel_records, dL_dshape_screen);
	screenPostprocessCUDA<Kernel><<<(P + 255) / 256, 256>>>(P, b_image, a_image, segment_points, amplitudes,
		viewmatrix, cam_pos, focal_x, focal_y, uni, dL_dscreen, dL_damplitudes, dL_dsegment_points, dL_duni,
		kernel_records, dL_dshape_screen, dL_dkernel_shape, jacobian_limit_x, jacobian_limit_y);
}

// The extension holds the backward of both kernels.
template decltype(BACKWARD::render<GaussianKernel>) BACKWARD::render<GaussianKernel>;
template decltype(BACKWARD::render<BetaTraining>) BACKWARD::render<BetaTraining>;
