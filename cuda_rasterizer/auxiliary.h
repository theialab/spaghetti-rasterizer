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

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "kernels/gaussian.cuh"
#include "kernels/beta.cuh"

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define NUM_WARPS (BLOCK_SIZE/32)

// Channel offsets of the depth and the alpha in the auxiliary output image.
#define DEPTH_OFFSET 0
#define ALPHA_OFFSET 1

// Floats per pixel in the accumulator buffer: the final transmittance.
#define PIXEL_ACCUM_CHANNELS 1
// The compositor skips a fragment whose alpha is below this value.
#define MIN_ALPHA_SKIP 0.0f
// Optical depth -log(1 - 1/255) on the boundary of the extent level set.
#define EXTENT_CUT_TAU 3.929278140e-03f

__forceinline__ __device__ float dotFloat3(const float3& x, const float3& y)
{
	return x.x * y.x + x.y * y.y + x.z * y.z;
}

// Uncapped alpha of a fragment from its optical depth, alpha = 1 - exp(-tau).
__forceinline__ __device__ float screenAlphaFromTau(const float tau)
{
	return 1.0f - __expf(-tau);
}

// Floor of det c and of h = e^T K e; it only prevents a division by zero.
#define UNI_SCREEN_METRIC_FLOOR 1e-12f

// Value of one fragment and every intermediate that its adjoint reads.
template <class Kernel>
struct ScreenFragment
{
	// False outside the extent level set, and where the kernel rejects a floored det c.
	bool keep;
	bool point_limit;
	// Foot t_star of the pixel, and g, the inverse depth at t_star over that at the midpoint.
	float t_star, g;
	bool t_star_clamped;
	// Conic c(g) at the foot, with det c floored.
	float c00, c01, c11, det;
	bool det_live;
	// K d (K q in the point limit) and K e, with K = c^-1.
	float kdx, kdy, kex, key;
	float qx, qy;
	// d_perp = d - foot e and K d_perp of the long branch, for a kernel with the perpendicular exponent.
	float perp_x, perp_y, kperp_x, kperp_y;
	float h, lambda, inv_h;
	bool h_live;
	bool exponent_live;
	float r_metric, foot, rho_edge;
	float u0, u1;
	// Kernel record of the integral along the segment.
	typename Kernel::Chord chord;
	float tau_geo, t_bar;
	bool t_bar_clamped;
	// 1 / sqrt(det c) in the point limit and 1 / sqrt(h det c) in the long branch.
	float inv_root_det, inv_root_h_adj;
	// Unfiltered amplitude rho_theta U(g) = Q0 unit.value, with unit.value = g^2 / P(lambda_int / g).
	typename Kernel::Unfiltered unit;
	float unfiltered;
	float tau;
};

// Optical depth tau and foot t_bar of one fragment, with e = B2 - A2 and d = pixel - A2.
template <class Kernel>
__forceinline__ __device__ ScreenFragment<Kernel> screenEvaluateFragment(
	const Kernel& kernel, const float4 cf, const float4 taper, const float4 zAB,
	const float ex, const float ey, const float dx, const float dy)
{
	// cf = {c_f, 1 / e^T adj(c_f) e}, taper = {c_3, +-g_A}, zAB = {Q0, lambda_int, cutoff, g_B}.
	ScreenFragment<Kernel> fragment;
	fragment.keep = false;
	// The preprocess marks the point limit with the sign bit of taper.w.
	fragment.point_limit = signbit(taper.w);
	const float cutoff = zAB.z;
	// Foot t_star of the pixel on the segment, in the metric adj(c_f).
	if (fragment.point_limit) {
		// The point limit takes the segment centre, with no gradient through t_star.
		fragment.t_star = 0.5f;
		fragment.t_star_clamped = true;
	} else {
		const float adj_dx = cf.z * dx - cf.y * dy;
		const float adj_dy = cf.x * dy - cf.y * dx;
		const float station_raw = (ex * adj_dx + ey * adj_dy) * cf.w;
		fragment.t_star = fminf(fmaxf(station_raw, 0.0f), 1.0f);
		fragment.t_star_clamped = station_raw < 0.0f || station_raw > 1.0f;
	}
	const float ratio_a = fabsf(taper.w);
	const float ratio_b = fabsf(zAB.w);
	fragment.g = ratio_a + fragment.t_star * (ratio_b - ratio_a);
	// Conic c(g) = cf + (g^2 - 1) taper at the foot, and its inverse K.
	const float stretch = fragment.g * fragment.g - 1.0f;
	fragment.c00 = cf.x + stretch * taper.x;
	fragment.c01 = cf.y + stretch * taper.y;
	fragment.c11 = cf.z + stretch * taper.z;
	const float det_raw = fragment.c00 * fragment.c11 - fragment.c01 * fragment.c01;
	fragment.det_live = det_raw > UNI_SCREEN_METRIC_FLOOR;
	fragment.det = fragment.det_live ? det_raw : UNI_SCREEN_METRIC_FLOOR;
	const float inv_det = 1.0f / fragment.det;
	const float k00 = fragment.c11 * inv_det, k01 = -fragment.c01 * inv_det, k11 = fragment.c00 * inv_det;
	if (kernel.rejects_floored_det(fragment.det_live))
		return fragment;
	fragment.kex = k00 * ex + k01 * ey;
	fragment.key = k01 * ex + k11 * ey;
	const float h_raw = ex * fragment.kex + ey * fragment.key;
	if (fragment.point_limit) {
		fragment.h_live = h_raw > 0.0f;
		fragment.h = fragment.h_live ? h_raw : 0.0f;
		fragment.qx = dx - 0.5f * ex;
		fragment.qy = dy - 0.5f * ey;
		fragment.kdx = k00 * fragment.qx + k01 * fragment.qy;
		fragment.kdy = k01 * fragment.qx + k11 * fragment.qy;
		const float exponent = fragment.qx * fragment.kdx + fragment.qy * fragment.kdy;
		fragment.exponent_live = exponent > 0.0f;
		fragment.rho_edge = ex * fragment.kdx + ey * fragment.kdy;
		if (kernel.rejects_point(exponent, fragment.rho_edge, fragment.h, cutoff))
			return fragment;
		fragment.keep = true;
		kernel.prepare();
		fragment.unit = kernel.unfiltered(zAB.y, fragment.g);
		fragment.unfiltered = zAB.x * fragment.unit.value;
		// float32 can round q2 below zero, so the kernel reads max(q2, 0).
		fragment.chord = kernel.short_chord(fmaxf(exponent, 0.0f), fragment.h, fragment.rho_edge);
		fragment.inv_root_det = rsqrtf(fragment.det);
		fragment.tau_geo = kernel.short_integral(fragment.chord) * fragment.inv_root_det;
		const float weighted = 0.5f + kernel.short_foot_offset(fragment.chord, fragment.rho_edge);
		fragment.t_bar_clamped = weighted < 0.0f || weighted > 1.0f;
		fragment.t_bar = fminf(fmaxf(weighted, 0.0f), 1.0f);
	} else {
		fragment.h_live = h_raw > UNI_SCREEN_METRIC_FLOOR;
		fragment.h = fragment.h_live ? h_raw : UNI_SCREEN_METRIC_FLOOR;
		fragment.inv_h = 1.0f / fragment.h;
		fragment.lambda = sqrtf(fragment.h);
		fragment.kdx = k00 * dx + k01 * dy;
		fragment.kdy = k01 * dx + k11 * dy;
		fragment.r_metric = ex * fragment.kdx + ey * fragment.kdy;
		fragment.foot = fragment.r_metric * fragment.inv_h;
		float exponent;
		if constexpr (Kernel::kPerpendicularExponent) {
			// E = d_perp^T K d_perp avoids the float32 cancellation of d^T K d - r^2 / h.
			fragment.perp_x = dx - fragment.foot * ex;
			fragment.perp_y = dy - fragment.foot * ey;
			fragment.kperp_x = k00 * fragment.perp_x + k01 * fragment.perp_y;
			fragment.kperp_y = k01 * fragment.perp_x + k11 * fragment.perp_y;
			exponent = fragment.perp_x * fragment.kperp_x + fragment.perp_y * fragment.kperp_y;
		} else {
			exponent = dx * fragment.kdx + dy * fragment.kdy
				- fragment.r_metric * fragment.r_metric * fragment.inv_h;
		}
		fragment.exponent_live = exponent > 0.0f;
		fragment.u0 = fragment.lambda * fragment.foot;
		fragment.u1 = fragment.lambda * (1.0f - fragment.foot);
		// Reject a pixel more than k widths off the line or beyond either endpoint.
		const float k = sqrtf(cutoff);
		if (exponent > cutoff || fragment.u1 < -k || fragment.u0 < -k)
			return fragment;
		fragment.keep = true;
		kernel.prepare();
		fragment.unit = kernel.unfiltered(zAB.y, fragment.g);
		fragment.unfiltered = zAB.x * fragment.unit.value;
		// float32 can round E below zero, so the kernel reads max(E, 0).
		const float E = fmaxf(exponent, 0.0f);
		fragment.chord = kernel.long_chord(E, fragment.u0, fragment.u1);
		// t_bar = foot + M / (lambda L).
		const float weighted = fragment.foot
			+ kernel.long_foot_offset(fragment.chord, fragment.u0, fragment.u1, fragment.lambda);
		fragment.t_bar_clamped = weighted < 0.0f || weighted > 1.0f;
		fragment.t_bar = fminf(fmaxf(weighted, 0.0f), 1.0f);
		const float L = kernel.long_integral(fragment.chord, E);
		// h_adj = e^T adj(c) e = h det.
		fragment.inv_root_h_adj = rsqrtf(fragment.h * fragment.det);
		fragment.tau_geo = L * fragment.inv_root_h_adj;
	}
	fragment.tau = fragment.unfiltered * fragment.tau_geo;
	return fragment;
}

// Optical depth tau and foot t_bar of one fragment of the colour-only render, from the record that it stages.
template <RenderMode MODE, ColorMode COLOR, class Kernel>
__forceinline__ __device__ ScreenFragment<Kernel> evaluateColorOnlyFragment(
	const Kernel& kernel, const float4 conic, const float4 record, const float4 zAB,
	const float2 A2, const float2 B2, const float2 pixf, const float beta)
{
	// Fast axial integral from the colour-only record: conic, record and e = B2.
	ScreenFragment<Kernel> fragment;
	fragment.keep = false;
	fragment.t_bar = 0.5f;
	const float ex = B2.x, ey = B2.y, dx = pixf.x - A2.x, dy = pixf.y - A2.y;
	const float ratio_a = fabsf(record.w), ratio_b = fabsf(zAB.w);
	const float eta = conic.z, eps = conic.w, det3 = record.x, tr3 = record.y;
	float g, unfiltered, tau_geo;
	if (signbit(record.w)) {
		g = ratio_a + 0.5f * (ratio_b - ratio_a);
		const float G = g * g;
		const float det = fmaf(G, fmaf(G, det3, beta * tr3), beta * beta);
		const float qx = dx - 0.5f * ex, qy = dy - 0.5f * ey;
		// adj(c_3) q, with adj(c_3) in conic.xy and record.z.
		const float adj_qx = conic.x * qx + conic.y * qy, adj_qy = conic.y * qx + record.z * qy;
		const float exponent_adj = G * (qx * adj_qx + qy * adj_qy) + beta * (qx * qx + qy * qy);
		// h_adj = h det c and rho_adj = rho_edge det c.
		const float h_adj = fmaf(G, eta, beta * eps);
		const float rho_adj = G * (ex * adj_qx + ey * adj_qy) + beta * (ex * qx + ey * qy);
		if (kernel.rejects_point_adj(exponent_adj, rho_adj, h_adj, zAB.z, det))
			return fragment;
		kernel.prepare();
		unfiltered = zAB.x * kernel.unfiltered(zAB.y, g).value;
		const float inv_root_det = rsqrtf(det);
		const float inv_det = inv_root_det * inv_root_det;
		const float exponent = exponent_adj * inv_det;
		const float h = h_adj * inv_det;
		const float rho_edge = rho_adj * inv_det;
		// float32 can round q2 below zero, so the kernel reads max(q2, 0).
		const typename Kernel::Chord chord = kernel.short_chord(fmaxf(exponent, 0.0f), h, rho_edge);
		tau_geo = kernel.short_integral(chord) * inv_root_det;
		if constexpr (forms_foot(MODE, COLOR))
			fragment.t_bar = fminf(fmaxf(0.5f + kernel.short_foot_offset(chord, rho_edge), 0.0f), 1.0f);
	} else {
		// Foot t_star of the pixel in the metric adj(c_f) = adj(c_3) + beta I.
		const float a3d = conic.x * dx + conic.y * dy;
		const float beta_ed = beta * (ex * dx + ey * dy);
		const float t_star = fminf(fmaxf((a3d + beta_ed) * record.z, 0.0f), 1.0f);
		g = ratio_a + t_star * (ratio_b - ratio_a);
		const float G = g * g;
		// h_adj = e^T adj(c) e and rd = e^T adj(c) d, both linear in G = g^2.
		const float h_adj = fmaf(G, eta, beta * eps);
		const float rd = fmaf(G, a3d, beta_ed);
		const float det = fmaf(G, fmaf(G, det3, beta * tr3), beta * beta);
		// Transverse test E > cutoff, with E = (d ^ e)^2 / h_adj by the Lagrange identity.
		const float cross = dx * ey - dy * ex;
		const float cross2 = cross * cross;
		const float cutoff_h_adj = zAB.z * h_adj;
		if (cross2 > cutoff_h_adj)
			return fragment;
		// rd + rd_b = h_adj >= 0, so the smaller of the two decides both axial tests.
		const float rd_b = h_adj - rd;
		const float nearer = fminf(rd, rd_b);
		if (nearer < 0.0f && nearer * nearer > cutoff_h_adj * det)
			return fragment;
		kernel.prepare();
		unfiltered = zAB.x * kernel.unfiltered(zAB.y, g).value;
		// rs = rsqrt(h_adj) rsqrt(det) avoids the product h_adj det, which can overflow.
		const float inv_root_h_adj = rsqrtf(h_adj);
		const float rs = inv_root_h_adj * rsqrtf(det);
		const float inv_h_adj = inv_root_h_adj * inv_root_h_adj;
		const float exponent = cross2 * inv_h_adj;
		const float u0 = rd * rs, u1 = rd_b * rs;
		typename Kernel::Chord chord = kernel.long_chord_fast(exponent, u0, u1);
		// t_bar = foot + M / (lambda L), with foot = rd / h_adj and lambda = h_adj rs.
		if constexpr (forms_foot(MODE, COLOR)) {
			const float foot = rd * inv_h_adj;
			const float weighted = foot + kernel.long_foot_offset(chord, u0, u1, h_adj * rs);
			fragment.t_bar = fminf(fmaxf(weighted, 0.0f), 1.0f);
		}
		// E = (d ^ e)^2 / h_adj needs no clamp at zero.
		const float L = kernel.long_integral_fast(chord, exponent);
		// long_live is false where the fast integral is not positive or is NaN, as at h_adj = 0.
		tau_geo = kernel.long_live(chord) ? L * inv_root_h_adj : 0.0f;
	}
	fragment.keep = true;
	fragment.tau = unfiltered * tau_geo;
	return fragment;
}

__forceinline__ __device__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix)
{
	float4 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
		matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
		matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

// Flags of the tile outline: the rectangle alone, or the strip of the rectangle in place of an end quad.
#define TILE_OUTLINE_RECTANGLE 1
#define TILE_OUTLINE_STRIP_A 2
#define TILE_OUTLINE_STRIP_B 4

// Outline record of a segment: directions vf, va, vb, half widths wa, wb, end lengths ka, kb, margin m, flags.
struct TileOutline
{
	float2 vf, va, vb;
	float wa, wb, ka, kb, m;
	int flags;
};

// Corners of a trapezoid in cyclic order: the corners of one strip edge ascend along e, the others descend.
static __device__ __forceinline__ void tileOutlineTrapezoid(const float2 a, const float2 e, const float2 p0,
	const float2 p1, const float2 m0, const float2 m1, float2* c)
{
	const bool swap_p = (p0.x - a.x) * e.x + (p0.y - a.y) * e.y > (p1.x - a.x) * e.x + (p1.y - a.y) * e.y;
	const bool swap_m = (m0.x - a.x) * e.x + (m0.y - a.y) * e.y > (m1.x - a.x) * e.x + (m1.y - a.y) * e.y;
	c[0] = swap_p ? p1 : p0;
	c[1] = swap_p ? p0 : p1;
	c[2] = swap_m ? m0 : m1;
	c[3] = swap_m ? m1 : m0;
}

// Corners of the three convex quads of the outline: c[0..3] the middle quad, c[4..7] end A, c[8..11] end B.
static __device__ __forceinline__ void tileOutlineCorners(const float2 a, const float2 b, const float p_along,
	const TileOutline& o, float2* c)
{
	const float2 e = {b.x - a.x, b.y - a.y};
	const float len = hypotf(e.x, e.y);
	const float2 safe_dir = (len < 1e-4f) ? make_float2(1.0f, 0.0f) : e;
	const float safe_len = (len < 1e-4f) ? 1.0f : len;
	const float2 n = {-safe_dir.y / safe_len, safe_dir.x / safe_len};
	const float2 u = {safe_dir.x / safe_len, safe_dir.y / safe_len};
	const float2 a_m = {a.x - o.wa * o.vf.x, a.y - o.wa * o.vf.y};
	const float2 a_p = {a.x + o.wa * o.vf.x, a.y + o.wa * o.vf.y};
	const float2 b_m = {b.x - o.wb * o.vf.x, b.y - o.wb * o.vf.y};
	const float2 b_p = {b.x + o.wb * o.vf.x, b.y + o.wb * o.vf.y};
	c[0] = a_m;
	c[1] = b_m;
	c[2] = b_p;
	c[3] = a_p;
	float2 a_fp, a_fm, b_fp, b_fm;
	if (o.flags & TILE_OUTLINE_STRIP_A) {
		const float2 a0 = {a.x - p_along * u.x, a.y - p_along * u.y};
		a_fp = {a0.x + o.wa * n.x, a0.y + o.wa * n.y};
		a_fm = {a0.x - o.wa * n.x, a0.y - o.wa * n.y};
	} else {
		const float2 a0 = {a.x - o.ka * e.x, a.y - o.ka * e.y};
		a_fp = {a0.x + o.wa * o.va.x, a0.y + o.wa * o.va.y};
		a_fm = {a0.x - o.wa * o.va.x, a0.y - o.wa * o.va.y};
	}
	if (o.flags & TILE_OUTLINE_STRIP_B) {
		const float2 b0 = {b.x + p_along * u.x, b.y + p_along * u.y};
		b_fp = {b0.x + o.wb * n.x, b0.y + o.wb * n.y};
		b_fm = {b0.x - o.wb * n.x, b0.y - o.wb * n.y};
	} else {
		const float2 b0 = {b.x + o.kb * e.x, b.y + o.kb * e.y};
		b_fp = {b0.x + o.wb * o.vb.x, b0.y + o.wb * o.vb.y};
		b_fm = {b0.x - o.wb * o.vb.x, b0.y - o.wb * o.vb.y};
	}
	tileOutlineTrapezoid(a, e, a_p, a_fp, a_m, a_fm, c + 4);
	tileOutlineTrapezoid(a, e, b_p, b_fp, b_m, b_fm, c + 8);
}

// Tile x range [sx0, sx1) that the oriented rectangle of a segment covers at tile y index ty.
static __device__ __noinline__ bool tileXSpanOBB(
	const float2 a_img, const float2 b_img,
	const float p_perp, const float p_along,
	const int ty, const int W,
	const int tx0, const int tx1,
	int& sx0, int& sx1)
{
	// Not inlined, so the preprocess and the binning count the same tiles; the frame repeats the preprocess quad.
	float2 dir = { b_img.x - a_img.x, b_img.y - a_img.y };
	float centerline_len_px = hypotf(dir.x, dir.y);
	float2 safe_dir = (centerline_len_px < 1e-4f) ? make_float2(1.0f, 0.0f) : dir;
	float safe_len_px = (centerline_len_px < 1e-4f) ? 1.0f : centerline_len_px;
	float2 u_norm = { -safe_dir.y / safe_len_px, safe_dir.x / safe_len_px };
	float2 u_dir = { safe_dir.x / safe_len_px, safe_dir.y / safe_len_px };
	// Pad the rectangle by 0.02 px in its own frame, so float32 corner errors stay inside the span.
	const float BOUNDS_EPS = 0.02f;
	const float pp = p_perp + BOUNDS_EPS;
	const float pa = p_along + BOUNDS_EPS;
	float2 c[4];
	c[3] = { a_img.x + u_norm.x * pp - u_dir.x * pa,
	         a_img.y + u_norm.y * pp - u_dir.y * pa };
	c[0] = { a_img.x - u_norm.x * pp - u_dir.x * pa,
	         a_img.y - u_norm.y * pp - u_dir.y * pa };
	c[2] = { b_img.x + u_norm.x * pp + u_dir.x * pa,
	         b_img.y + u_norm.y * pp + u_dir.y * pa };
	c[1] = { b_img.x - u_norm.x * pp + u_dir.x * pa,
	         b_img.y - u_norm.y * pp + u_dir.y * pa };

	// Pixel-centre y range of tile ty.
	float ylo = (float)(ty * BLOCK_Y);
	float yhi = (float)(ty * BLOCK_Y + (BLOCK_Y - 1));

	// x range of the quad in the y range: corners inside it and edge crossings with its bounds.
	float xlo = 3.4e38f, xhi = -3.4e38f;
	for (int i = 0; i < 4; i++) {
		const float2 p0 = c[i];
		const float2 p1 = c[(i + 1) & 3];
		if (p0.y >= ylo && p0.y <= yhi) {
			xlo = fminf(xlo, p0.x);
			xhi = fmaxf(xhi, p0.x);
		}
		const float dy = p1.y - p0.y;
		if (dy != 0.0f) {
			float t = (ylo - p0.y) / dy;
			if (t > 0.0f && t < 1.0f) {
				float x = p0.x + t * (p1.x - p0.x);
				xlo = fminf(xlo, x);
				xhi = fmaxf(xhi, x);
			}
			t = (yhi - p0.y) / dy;
			if (t > 0.0f && t < 1.0f) {
				float x = p0.x + t * (p1.x - p0.x);
				xlo = fminf(xlo, x);
				xhi = fmaxf(xhi, x);
			}
		}
	}
	if (!(xhi >= xlo))
		return false;
	float xlo_s = fminf(fmaxf(xlo, 0.0f), (float)(W - 1));
	float xhi_s = fminf(fmaxf(xhi, 0.0f), (float)(W - 1));
	sx0 = max(tx0, (int)floorf(xlo_s / BLOCK_X));
	sx1 = min(tx1, (int)floorf(xhi_s / BLOCK_X) + 1);
	return sx1 > sx0;
}

// Tile x range [sx0, sx1) of a segment at tile y index ty: the span of tileXSpanOBB, cut to the outline.
static __device__ __noinline__ bool tileXSpanOutline(const float2 a_img, const float2 b_img, const float p_perp,
	const float p_along, const TileOutline* outline, const int ty, const int W, const int tx0, const int tx1,
	int& sx0, int& sx1)
{
	// Not inlined, so the preprocess and duplicateWithKeys count the same tiles.
	if (!tileXSpanOBB(a_img, b_img, p_perp, p_along, ty, W, tx0, tx1, sx0, sx1))
		return false;
	const TileOutline o = *outline;
	if (o.flags & TILE_OUTLINE_RECTANGLE)
		return true;
	// x range of the three quads in tile row ty, grown by the margin m; the clamp of t keeps edge crossings.
	float2 q[12];
	tileOutlineCorners(a_img, b_img, p_along, o, q);
	const float band_lo = (float)(ty * BLOCK_Y) - o.m;
	const float band_hi = (float)(ty * BLOCK_Y + (BLOCK_Y - 1)) + o.m;
	float olo = 3.4e38f, ohi = -3.4e38f;
	for (int quad = 0; quad < 3; quad++) {
		for (int i = 0; i < 4; i++) {
			const float2 p0 = q[4 * quad + i];
			const float2 p1 = q[4 * quad + ((i + 1) & 3)];
			if (p0.y >= band_lo && p0.y <= band_hi) {
				olo = fminf(olo, p0.x);
				ohi = fmaxf(ohi, p0.x);
			}
			if (fmaxf(p0.y, p1.y) < band_lo || fminf(p0.y, p1.y) > band_hi)
				continue;
			const float dy = p1.y - p0.y;
			if (dy != 0.0f) {
				const float ta = fminf(fmaxf((band_lo - p0.y) / dy, 0.0f), 1.0f);
				const float tb = fminf(fmaxf((band_hi - p0.y) / dy, 0.0f), 1.0f);
				const float xa = p0.x + ta * (p1.x - p0.x);
				const float xb = p0.x + tb * (p1.x - p0.x);
				olo = fminf(olo, fminf(xa, xb));
				ohi = fmaxf(ohi, fmaxf(xa, xb));
			} else {
				olo = fminf(olo, fminf(p0.x, p1.x));
				ohi = fmaxf(ohi, fmaxf(p0.x, p1.x));
			}
		}
	}
	if (!(ohi >= olo))
		return false;
	const float olo_s = fminf(fmaxf(olo - o.m, 0.0f), (float)(W - 1));
	const float ohi_s = fminf(fmaxf(ohi + o.m, 0.0f), (float)(W - 1));
	sx0 = max(sx0, (int)floorf(olo_s / BLOCK_X));
	sx1 = min(sx1, (int)floorf(ohi_s / BLOCK_X) + 1);
	return sx1 > sx0;
}

// Tile x range [sx0, sx1) of a segment at tile y index ty, from the tile outline or the oriented rectangle.
template <class Kernel, class Index>
__forceinline__ __device__ bool tileXSpan(const float2 a_img, const float2 b_img, const float p_perp,
	const float p_along, const TileOutline* outline, const Index idx, const int ty, const int W, const int tx0,
	const int tx1, int& sx0, int& sx1)
{
	if constexpr (Kernel::kTileOutline)
		return tileXSpanOutline(a_img, b_img, p_perp, p_along, outline + idx, ty, W, tx0, tx1, sx0, sx1);
	else
		return tileXSpanOBB(a_img, b_img, p_perp, p_along, ty, W, tx0, tx1, sx0, sx1);
}

// Kernel frame R, scales s and projection M = J R S of one primitive.
struct ScreenKernelFrame
{
	// Column 0 of R is the kernel axis along the segment.
	float R[3][3];
	float s[3];
	float filter_variance;
	// P[a][j] = j_a . r_j and M[a][j] = P[a][j] s_j for a = x, y.
	float P[2][3];
	float M[2][3];
	// c_int = M M^T.
	float c_int00, c_int01, c_int11;
};

__forceinline__ __device__ ScreenKernelFrame screenKernelFrame(
	const float* U, const float3 jx, const float3 jy)
{
	ScreenKernelFrame frame;
	const float w = U[0];
	const float x = U[1];
	const float y = U[2];
	const float z = U[3];
	// Rotation matrix of the unit quaternion (w, x, y, z).
	frame.R[0][0] = 1.0f - 2.0f * (y * y + z * z);
	frame.R[0][1] = 2.0f * (x * y - w * z);
	frame.R[0][2] = 2.0f * (x * z + w * y);
	frame.R[1][0] = 2.0f * (x * y + w * z);
	frame.R[1][1] = 1.0f - 2.0f * (x * x + z * z);
	frame.R[1][2] = 2.0f * (y * z - w * x);
	frame.R[2][0] = 2.0f * (x * z - w * y);
	frame.R[2][1] = 2.0f * (y * z + w * x);
	frame.R[2][2] = 1.0f - 2.0f * (x * x + y * y);
	frame.s[0] = U[4];
	frame.s[1] = U[5];
	frame.s[2] = U[6];
	frame.filter_variance = U[7];
	frame.c_int00 = 0.0f;
	frame.c_int01 = 0.0f;
	frame.c_int11 = 0.0f;
	for (int j = 0; j < 3; j++) {
		frame.P[0][j] = jx.x * frame.R[0][j] + jx.y * frame.R[1][j] + jx.z * frame.R[2][j];
		frame.P[1][j] = jy.x * frame.R[0][j] + jy.y * frame.R[1][j] + jy.z * frame.R[2][j];
		frame.M[0][j] = frame.P[0][j] * frame.s[j];
		frame.M[1][j] = frame.P[1][j] * frame.s[j];
		frame.c_int00 += frame.M[0][j] * frame.M[0][j];
		frame.c_int01 += frame.M[0][j] * frame.M[1][j];
		frame.c_int11 += frame.M[1][j] * frame.M[1][j];
	}
	return frame;
}

// The terms of K that do not depend on g, for one primitive.
struct ScreenAmplitudeFactors
{
	float transverse_product;
	// p_j = r_j . ray, pi_j = prod_{i != j} s_i, W = sqrt(sum_j (p_j pi_j)^2), u_j = p_j pi_j / W.
	float ray_component[3];
	float other_product[3];
	float ray_weight[3];
	float ray_product;
	float3 normal;
	float normal_norm;
	bool positive_scales;
	// w = M^T e_perp and h = |w|^2 = e^T adj(c_int) e.
	float edge_weight[3];
	float metric;
	bool exact;
};

__forceinline__ __device__ ScreenAmplitudeFactors screenAmplitudeFactors(
	const ScreenKernelFrame& frame, const float3 jx, const float3 jy,
	const float3 ray, const float ex, const float ey)
{
	ScreenAmplitudeFactors factors;
	const float s0 = frame.s[0];
	const float s1 = frame.s[1];
	const float s2 = frame.s[2];
	factors.transverse_product = 0.5f * s0 * (s1 + s2);
	factors.other_product[0] = s1 * s2;
	factors.other_product[1] = s0 * s2;
	factors.other_product[2] = s0 * s1;
	// W = m sqrt(sum_j (p_j pi_j / m)^2) with m = max_j |p_j pi_j|, so no square underflows.
	float term[3];
	float largest = 0.0f;
	for (int j = 0; j < 3; j++) {
		factors.ray_component[j] = ray.x * frame.R[0][j] + ray.y * frame.R[1][j] + ray.z * frame.R[2][j];
		term[j] = factors.ray_component[j] * factors.other_product[j];
		largest = fmaxf(largest, fabsf(term[j]));
	}
	const float inverse_largest = largest > 0.0f ? 1.0f / largest : 0.0f;
	float sum = 0.0f;
	for (int j = 0; j < 3; j++) {
		const float scaled = term[j] * inverse_largest;
		sum += scaled * scaled;
	}
	const float root = sqrtf(sum);
	factors.ray_product = largest * root;
	const float inverse_root = root > 0.0f ? 1.0f / root : 0.0f;
	for (int j = 0; j < 3; j++)
		factors.ray_weight[j] = term[j] * inverse_largest * inverse_root;
	factors.normal = {jx.y * jy.z - jx.z * jy.y, jx.z * jy.x - jx.x * jy.z, jx.x * jy.y - jx.y * jy.x};
	factors.normal_norm = sqrtf(dotFloat3(factors.normal, factors.normal));
	factors.positive_scales = s0 > 0.0f && s1 > 0.0f && s2 > 0.0f;
	factors.metric = 0.0f;
	for (int j = 0; j < 3; j++) {
		factors.edge_weight[j] = -ey * frame.M[0][j] + ex * frame.M[1][j];
		factors.metric += factors.edge_weight[j] * factors.edge_weight[j];
	}
	factors.exact = ex == 0.0f && ey == 0.0f;
	return factors;
}

// Amplitude factor K = U V of the Mip-Splatting filters at ratio g, for the preprocess extent.
template <class Kernel>
__forceinline__ __device__ float screenStationAmplitude(
	const Kernel& kernel, const ScreenAmplitudeFactors& factors, const float lambda_int,
	const float g, const float4 cf, const float4 taper, const float ex, const float ey)
{
	// U = A |n| g^2 / eta of the kernel; lambda_int holds kappa0 for SPAGHETTI_ETA >= 2.
	const float unfiltered = kernel.station_unfiltered(factors.transverse_product, factors.normal_norm,
		factors.ray_product, factors.metric, factors.exact, lambda_int, g);
	// V = P(lambda_f) / sqrt(det c) of the conic c(g), with h_f = e^T adj(c) e and lambda_f^2 = h_f / det.
	const float stretch = g * g - 1.0f;
	const float c00 = cf.x + stretch * taper.x;
	const float c01 = cf.y + stretch * taper.y;
	const float c11 = cf.z + stretch * taper.z;
	const float det = c00 * c11 - c01 * c01;
	const float h_raw = ex * (c11 * ex - c01 * ey) + ey * (c00 * ey - c01 * ex);
	const float h_f = h_raw > 0.0f ? h_raw : 0.0f;
	return unfiltered * kernel.station_filtered(h_f, det, sqrtf(h_f / det));
}

#endif
