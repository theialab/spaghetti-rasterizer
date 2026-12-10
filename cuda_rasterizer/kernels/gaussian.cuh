#pragma once

#include <math.h>
#include "../config.h"

// Preprocess cull threshold on the peak optical depth, -log(1 - 1/1024).
#define MIN_TAU_CULL 0.0009770396478266127f

// Tanh-cubic fit erf(x) ~= tanh(c (x + a x^3)) with c = 2 / sqrt(pi) and a = UNI_FAST_AXIAL_A.
__device__ const float UNI_FAST_AXIAL_2C = 2.2567583f;  // 4 / sqrt(pi)
__device__ const float UNI_FAST_AXIAL_A = 0.08945f;

// Gaussian screen kernel with radial profile k(q2) = exp(-q2) and no shape parameter.
struct GaussianKernel
{
	// No shape parameter, so no staged values; the support is not compact.
	static constexpr int kShapeParams = 0;
	static constexpr int kRenderValues = 0;
	static constexpr int kBackwardValues = 0;
	static constexpr bool kCompactSupport = false;
	// The colour-only render bins with the oriented rectangle and stages one primitive per thread.
	static constexpr bool kTileOutline = false;
	static constexpr int kColorOnlyBatch = BLOCK_X * BLOCK_Y;
	// The long-segment exponent is E = d^T K d - r^2 / h.
	static constexpr bool kPerpendicularExponent = false;
	// The colour-only render reads the fit of this kernel.
	using ColorOnly = GaussianKernel;

	// The kernel reads no staged values.
	__forceinline__ __device__ static GaussianKernel from_staged(const float* values, const int stride)
	{
		return {};
	}

	// No shape to stage; the record is zero.
	__forceinline__ __device__ static float stage_primitive(
		const float* kernel_shape, const int primitive, float* values)
	{
		return 0.0f;
	}

	// No shape, so the render stages no values.
	__forceinline__ __device__ static void stage_record(
		const float* records, const int primitive, float* values, const int stride)
	{
	}

	// No shape, so the backward stages no values.
	__forceinline__ __device__ static void stage_backward(
		const bool valid, const float* records, const uint32_t primitive, float* values, const int stride)
	{
	}

	// The kernel keeps no state for a fragment.
	__forceinline__ __device__ void prepare() const
	{
	}

	// No cull by the midpoint depth; the frustum cull of the centerline acts instead.
	__forceinline__ __device__ bool culls_depth(const float depth) const
	{
		return false;
	}

	// The five frustum planes cull the centerline (Liang-Barsky); true for a cull of the primitive.
	__forceinline__ __device__ bool culls_centerline(const float4 pA_hom, const float4 d_hom) const
	{
		const float cnum[5] = {pA_hom.w - UNI_CLIP_W_MIN, pA_hom.x + pA_hom.w, pA_hom.w - pA_hom.x,
			pA_hom.y + pA_hom.w, pA_hom.w - pA_hom.y};
		const float cden[5] = {d_hom.w, d_hom.x + d_hom.w, d_hom.w - d_hom.x, d_hom.y + d_hom.w,
			d_hom.w - d_hom.y};
		float cull_t0 = 0.0f, cull_t1 = 1.0f;
		for (int k = 0; k < 5; k++) {
			if (cden[k] == 0.0f) {
				if (cnum[k] < 0.0f)
					return true;
				continue;
			}
			const float tk = -cnum[k] / cden[k];
			if (cden[k] > 0.0f) cull_t0 = fmaxf(cull_t0, tk); else cull_t1 = fminf(cull_t1, tk);
		}
		return cull_t0 > cull_t1;
	}

	// No zero-mass cull; the peak cull removes a primitive of zero mass.
	__forceinline__ __device__ bool culls_zero_mass(const bool exact, const float metric) const
	{
		return false;
	}

	// The peak cull: true for a peak optical depth below MIN_TAU_CULL.
	__forceinline__ __device__ bool culls_peak(const float peak) const
	{
		return peak < MIN_TAU_CULL;
	}

	// No off-image cull; the frustum cull of the centerline acts instead.
	__forceinline__ __device__ bool culls_off_image(const float min_x, const float max_x, const float min_y,
		const float max_y, const float eps, const int W, const int H) const
	{
		return false;
	}

	// A clipped centerline that meets the image needs at most one image diagonal of padding.
	__forceinline__ __device__ float pad_cap(const float diag, const float2 center_img, const int W,
		const int H) const
	{
		return diag;
	}

	// The level set q2 where peak k(q2) >= cut, the alpha cut; the floor keeps a degenerate one positive.
	__forceinline__ __device__ float extent_cutoff(const float peak, const float cut) const
	{
		return fmaxf(cutoff_q2(peak, cut), 1e-6f);
	}

	// The Jacobian reads the primitive center without a clamp; returns false.
	__forceinline__ __device__ bool jacobian_point(const float4 center_hom, const float safe_center_w,
		float2& point) const
	{
		point = {center_hom.x, center_hom.y};
		return false;
	}

	// The Jacobian of the backward reads the view coordinate x of the midpoint without a clamp; returns false.
	__forceinline__ __device__ static bool jacobian_view(const float x, const float z, const float inv_z,
		const float limit, float& jacobian)
	{
		jacobian = x;
		return false;
	}

	// The Jacobian has no clamp, so its limit takes no part.
	__host__ static float jacobian_limit(const int size, const float focal)
	{
		return 0.0f;
	}

	// The product s3d^2 (J J^T)_ab of c_3; the compiler can fuse it with the sum.
	__forceinline__ __device__ float filter_product(const float filter_variance, const float jj) const
	{
		return filter_variance * jj;
	}

	// The kernel keeps a fragment with a floored det c.
	__forceinline__ __device__ bool rejects_floored_det(const bool det_live) const
	{
		return false;
	}

	// Reject a point-limit fragment where q2 at the segment centre is above cutoff; rho_edge and h take no part.
	__forceinline__ __device__ bool rejects_point(const float q2, const float rho_edge, const float h,
		const float cutoff) const
	{
		return q2 > cutoff;
	}

	// The test of rejects_point times det c, with q2_adj = q2 det c; rho_adj and h_adj take no part.
	__forceinline__ __device__ bool rejects_point_adj(const float q2_adj, const float rho_adj,
		const float h_adj, const float cutoff, const float det) const
	{
		return q2_adj > cutoff * det;
	}

	// Threshold on lambda below which the short-segment series forms apply.
	__forceinline__ __device__ float point_lambda() const
	{
		return 0.1f;
	}

	// erf~(lambda / 2) and the slope d erf~ / dx at x = lambda / 2.
	struct ErfFit
	{
		float value;
		float slope;
	};

#if SPAGHETTI_ETA == SPAGHETTI_ETA_PEAK_INTEGRAL
	// U(g) per unit Q0, g^2 / P(lambda_u) with axial peak P, and the terms of its adjoint.
	struct Unfiltered
	{
		bool series;
		float lambda_u;
		// Series: D = P(lambda_u) = 1 - lambda_u^2 / 12 and kappa = lambda_u^2 / (12 D).
		float D, kappa;
		// Long form: erf~(lambda_u / 2), its slope, and omega = d ln erf~ / d ln lambda_u.
		ErfFit fit;
		float omega;
		float value;
	};

	// Unfiltered record at station g: series form below point_lambda, else the tanh-cubic fit.
	__forceinline__ __device__ Unfiltered unfiltered(
		const float lambda_int, const float g) const
	{
		const float SQRT_PI_SCREEN = 1.7724538509055159f;
		Unfiltered record;
		record.lambda_u = lambda_int / g;
		// lambda_u < 0.1, without the division.
		record.series = lambda_int < point_lambda() * g;
		record.D = 1.0f;
		record.kappa = 0.0f;
		record.fit.value = 1.0f;
		record.fit.slope = 0.0f;
		record.omega = 0.0f;
		if (record.series) {
			// D g^2 = g^2 - lambda_int^2 / 12, so g^2 / D = g^4 / (D g^2).
			const float g2 = g * g;
			const float twelfth = lambda_int * lambda_int / 12.0f;
			const float Dg2 = g2 - twelfth;
			record.value = g2 * g2 / Dg2;
			record.D = Dg2 / g2;
			record.kappa = twelfth / Dg2;
		} else if (record.lambda_u < erf_fit_saturation()) {
			const float x = 0.5f * record.lambda_u;
			const float cubic = fmaf(UNI_FAST_AXIAL_A, x * x, 1.0f);
			const float t = __expf(-UNI_FAST_AXIAL_2C * x * cubic);
			record.value = lambda_int * g * (1.0f + t)
			             / (SQRT_PI_SCREEN * (1.0f - t));
			// erf~(x) = 2 s - 1 = (1 - t) / (1 + t), and ds/dx = 2c (1 + 3 a x^2) s (1 - s).
			const float s = 1.0f / (1.0f + t);
			record.fit.value = 2.0f * s - 1.0f;
			record.fit.slope = 2.0f * UNI_FAST_AXIAL_2C * s * (1.0f - s)
			                 * fmaf(3.0f * UNI_FAST_AXIAL_A, x * x, 1.0f);
			record.omega = record.lambda_u * record.fit.slope
			             / (2.0f * record.fit.value);
		} else {
			// erf~ is one in float32 at and above the saturation.
			record.value = lambda_int * g / SQRT_PI_SCREEN;
		}
		return record;
	}

	// Adjoint of amplitude = Q0 g^2 / P(lambda_int / g); writes dL/d(lambda_int^2) and dL/dg.
	__forceinline__ __device__ void unfiltered_adjoint(
		const Unfiltered& record, const float dL_damplitude,
		const float amplitude, const float g, const float lambda_int,
		float& dL_dlambda_int2, float& dL_dg) const
	{
		if (record.series) {
			// Series: amplitude = Q0 g^2 / D with D = 1 - lambda_int^2 / (12 g^2).
			dL_dlambda_int2 = dL_damplitude * amplitude
			    / (12.0f * record.D * g * g);
			dL_dg = dL_damplitude * amplitude
			    * (2.0f - 2.0f * record.kappa) / g;
		} else {
			// amplitude = Q0 lambda_int g / (sqrt(pi) erf~), with lambda_int >= 0.1 g > 0 here.
			dL_dlambda_int2 = dL_damplitude * amplitude
			    * (1.0f - record.omega) / (2.0f * lambda_int * lambda_int);
			dL_dg = dL_damplitude * amplitude
			    * (1.0f + record.omega) / g;
		}
	}
#else
	// U(g) per unit Q0, g^2 / eta(kappa0) of the build, and slope = d ln U / d(kappa0^2).
	struct Unfiltered
	{
		float value;
		float slope;
	};

	// U = g2 / eta(kappa0) of the build and its slope; the unit mass reads no length.
	__forceinline__ __device__ Unfiltered eta_variant(const float kappa0, const float g2) const
	{
		Unfiltered record;
#if SPAGHETTI_ETA == SPAGHETTI_ETA_UNIT_MASS
		record.value = g2;
		record.slope = 0.0f;
#elif SPAGHETTI_ETA == SPAGHETTI_ETA_ARC_LENGTH
		// eta = sqrt(pi) / kappa0, so a segment with A = B has zero density.
		const float SQRT_PI_SCREEN = 1.7724538509055159f;
		record.value = g2 * kappa0 / SQRT_PI_SCREEN;
		record.slope = kappa0 > 0.0f ? 0.5f / (kappa0 * kappa0) : 0.0f;
#else
		// eta = P(kappa0): series below point_lambda, the tanh-cubic fit below the saturation.
		const float SQRT_PI_SCREEN = 1.7724538509055159f;
		if (kappa0 < point_lambda()) {
			const float D = 1.0f - kappa0 * kappa0 / 12.0f;
			record.value = g2 / D;
			record.slope = 1.0f / (12.0f * D);
		} else if (kappa0 < erf_fit_saturation()) {
			const float x = 0.5f * kappa0;
			const float cubic = fmaf(UNI_FAST_AXIAL_A, x * x, 1.0f);
			const float t = __expf(-UNI_FAST_AXIAL_2C * x * cubic);
			record.value = g2 * kappa0 * (1.0f + t)
			             / (SQRT_PI_SCREEN * (1.0f - t));
			// omega = d ln erf~ / d ln kappa0, with erf~ = 2 s - 1.
			const float s = 1.0f / (1.0f + t);
			const float fit_slope = 2.0f * UNI_FAST_AXIAL_2C * s * (1.0f - s)
			                      * fmaf(3.0f * UNI_FAST_AXIAL_A, x * x, 1.0f);
			const float omega = kappa0 * fit_slope / (2.0f * (2.0f * s - 1.0f));
			record.slope = (1.0f - omega) / (2.0f * kappa0 * kappa0);
		} else {
			// erf~ is one in float32 at and above the saturation.
			record.value = g2 * kappa0 / SQRT_PI_SCREEN;
			record.slope = 0.5f / (kappa0 * kappa0);
		}
#endif
		return record;
	}

	// U(g) = g^2 / eta(kappa0) at station g; kappa0 does not taper with g.
	__forceinline__ __device__ Unfiltered unfiltered(
		const float kappa0, const float g) const
	{
		return eta_variant(kappa0, g * g);
	}

	// Adjoint of amplitude = Q0 g^2 / eta(kappa0); writes dL/d(kappa0^2) and dL/dg.
	__forceinline__ __device__ void unfiltered_adjoint(
		const Unfiltered& record, const float dL_damplitude,
		const float amplitude, const float g, const float kappa0,
		float& dL_dkappa0_2, float& dL_dg) const
	{
		dL_dkappa0_2 = dL_damplitude * amplitude * record.slope;
		dL_dg = 2.0f * dL_damplitude * amplitude / g;
	}
#endif

	// The Gaussian exponent is fixed, so its adjoint is zero.
	__forceinline__ __device__ float unfiltered_exponent_adjoint(
		const Unfiltered& record, const float dL_damplitude,
		const float amplitude) const
	{
		return 0.0f;
	}

	// U = A |n| g^2 / eta at the station g of the preprocess; length is lambda_int, or kappa0 for SPAGHETTI_ETA >= 2.
	__forceinline__ __device__ float station_unfiltered(
		const float A, const float N, const float W, const float metric,
		const bool exact, const float length, const float g) const
	{
#if SPAGHETTI_ETA >= SPAGHETTI_ETA_ARC_LENGTH
		// U = A |n| g^2 / eta(kappa0) reads no W and no metric, so no primitive has zero mass.
		return A * N * unfiltered(length, g).value;
#else
		// U = 0 for zero mass.
		float unfiltered_value = 0.0f;
		if (exact || metric > 0.0f) {
#if SPAGHETTI_ETA == SPAGHETTI_ETA_UNIT_MASS
			// U = A |n| g^2 reads no per-view argument.
			unfiltered_value = A * g * g * N;
#else
			// U = A |n| g^2 / P(lambda) with lambda = sqrt(h) / (g |n| W).
			const float root_metric = sqrtf(metric);
			const float lambda = root_metric / (g * N * W);
			const float SQRT_PI_SCREEN = 1.7724538509055159f;
			if (lambda < point_lambda()) {
				const float lambda2 = lambda * lambda;
				const float D = 1.0f - lambda2 / 12.0f;
				unfiltered_value = A * g * g * N / D;
			} else {
				const ErfFit fit = erf_fit_half(lambda);
				unfiltered_value = A * g * root_metric / (SQRT_PI_SCREEN * W * fit.value);
			}
#endif
		}
		return unfiltered_value;
#endif
	}

	// V = P(lambda) / sqrt(det c) of a station conic c, with lambda^2 = h_adj / det c.
	__forceinline__ __device__ float station_filtered(
		const float h_adj, const float det, const float lambda) const
	{
		const float SQRT_PI_SCREEN = 1.7724538509055159f;
		if (lambda < point_lambda()) {
			const float P = 1.0f - h_adj / (12.0f * det);
			return P * rsqrtf(det);
		}
		const ErfFit fit = erf_fit_half(lambda);
		return SQRT_PI_SCREEN * fit.value * rsqrtf(h_adj);
	}

	// State of one segment integral; the short and long forms set different fields.
	struct Chord
	{
		// exp(-q2) on a short segment, exp(-E) on a long segment.
		float exp_term;
		// Short segment: S = exp(-q2) shape, with shape = 1 - h/12 + rho^2/6.
		float shape = 0.0f;
		// Long segment: Bp = erf(u0) + erf(u1) or its fit; Bp_raw is the fit before the guard.
		float Bp_raw;
		float Bp = 0.0f;
		float Bp_safe = 1e-12f;
		bool Bp_live = false;
		bool Bp_safe_live = false;
		// Foot terms: gu = exp(-u^2) at both ends, their difference N, and the offset.
		float gu0, gu1, gu_difference, offset;
	};

	// Adjoints of the axial terms N and Bp of one long segment.
	struct ChordAdjoint
	{
		float N;
		float Bp;
	};

	// Second-order short-segment integral S = exp(-q2) (1 - h/12 + rho^2/6) for q2 >= 0.
	__forceinline__ __device__ Chord short_chord(
		const float q2, const float h, const float rho) const
	{
		Chord chord;
		const float peak = 1.0f - h / 12.0f;
		chord.shape = peak + rho * rho / 6.0f;
		chord.exp_term = __expf(-q2);
		return chord;
	}

	__forceinline__ __device__ float short_integral(const Chord& chord) const
	{
		return chord.exp_term * chord.shape;
	}

	// Short-segment foot offset t_bar - 1/2 to first order, rho / 6 for the Gaussian.
	__forceinline__ __device__ float short_foot_offset(const Chord& chord, const float rho) const
	{
		return rho / 6.0f;
	}

	// Adjoint of tau_geo = S(q2, h, rho) scale; writes dL/dq2, dL/dh and dL/drho.
	__forceinline__ __device__ void short_chord_adjoint(
		const Chord& chord, const float rho, const float dL_dtau_geo,
		const float scale, const float tau_geo,
		float& dL_dq2, float& dL_dh, float& dL_drho) const
	{
		dL_dq2 = -dL_dtau_geo * tau_geo;
		dL_drho = dL_dtau_geo * chord.exp_term * rho * scale / 3.0f;
		dL_dh = -dL_dtau_geo * chord.exp_term * scale / 12.0f;
	}

	// Adjoint of the offset rho / 6; adds dL_doffset / 6 to dL_drho.
	__forceinline__ __device__ void short_foot_offset_adjoint(
		const Chord& chord, const float dL_doffset,
		float& dL_dq2, float& dL_dh, float& dL_drho) const
	{
		dL_drho += dL_doffset / 6.0f;
	}

	// The Gaussian exponent is fixed, so its adjoint is zero.
	__forceinline__ __device__ float short_exponent_adjoint(
		const Chord& chord, const float dL_dS, const float dL_doffset) const
	{
		return 0.0f;
	}

	// Exact Bp = erf(u0) + erf(u1) of a long segment, zero where not positive; E takes no part.
	__forceinline__ __device__ Chord long_chord(
		const float E, const float u0, const float u1) const
	{
		Chord chord;
		const float Bp_raw = erf_interval(-u0, u1);
		chord.Bp_live = Bp_raw > 0.0f;
		chord.Bp = chord.Bp_live ? Bp_raw : 0.0f;
		return chord;
	}

	// Fit Bp of the colour-only render; Bp_raw keeps the value before the guard; E takes no part.
	__forceinline__ __device__ Chord long_chord_fast(
		const float E, const float u0, const float u1) const
	{
		Chord chord;
		const float s0 = fast_axial_sigmoid(u0);
		const float s1 = fast_axial_sigmoid(u1);
		chord.Bp_raw = 2.0f * (s0 + s1 - 1.0f);
		chord.Bp_live = chord.Bp_raw > 0.0f;
		chord.Bp = chord.Bp_live ? chord.Bp_raw : 0.0f;
		return chord;
	}

	// Foot offset M / (lambda L) = N / (sqrt(pi) lambda Bp), with N = exp(-u0^2) - exp(-u1^2).
	__forceinline__ __device__ float long_foot_offset(
		Chord& chord, const float u0, const float u1, const float lambda) const
	{
		const float SQRT_PI_SCREEN = 1.7724538509055159f;
		// Bp_safe floors Bp at 1e-12 so that the offset stays finite.
		chord.Bp_safe_live = chord.Bp >= 1e-12f;
		chord.Bp_safe = fmaxf(chord.Bp, 1e-12f);
		chord.gu0 = __expf(-u0 * u0);
		chord.gu1 = __expf(-u1 * u1);
		chord.gu_difference = chord.gu0 - chord.gu1;
		chord.offset = chord.gu_difference
		    / (SQRT_PI_SCREEN * lambda * chord.Bp_safe);
		return chord.offset;
	}

	// L(E, u0, u1) = exp(-E) (sqrt(pi) / 2) Bp of the exact Bp; the caller gives E >= 0.
	__forceinline__ __device__ float long_integral(
		Chord& chord, const float E) const
	{
		const float HALF_SQRT_PI_SCREEN = 0.88622692545275801f;
		chord.exp_term = __expf(-E);
		return chord.exp_term * chord.Bp * HALF_SQRT_PI_SCREEN;
	}

	// L of the fit Bp before the guard; the caller uses zero where long_live is false.
	__forceinline__ __device__ float long_integral_fast(
		Chord& chord, const float E) const
	{
		const float HALF_SQRT_PI_SCREEN = 0.88622692545275801f;
		chord.exp_term = __expf(-E);
		return chord.exp_term * chord.Bp_raw * HALF_SQRT_PI_SCREEN;
	}

	// True where L > 0; false also where the fit gives NaN.
	__forceinline__ __device__ bool long_live(const Chord& chord) const
	{
		return chord.Bp_live;
	}

	// Adjoint of the foot offset into N and Bp; adjoint is zero on entry; returns dL/dlambda.
	__forceinline__ __device__ float long_foot_offset_adjoint(
		const Chord& chord, const float lambda, const float dL_doffset,
		ChordAdjoint& adjoint) const
	{
		const float SQRT_PI_SCREEN = 1.7724538509055159f;
		adjoint.N = dL_doffset / (SQRT_PI_SCREEN * lambda * chord.Bp_safe);
		const float dL_dlambda = -dL_doffset * chord.offset / lambda;
		if (chord.Bp_safe_live && chord.Bp_live)
			adjoint.Bp -= dL_doffset * chord.offset / chord.Bp_safe;
		return dL_dlambda;
	}

	// Adjoint of tau_geo = L scale; adds the Bp adjoint and returns dL/dE.
	__forceinline__ __device__ float long_integral_adjoint(
		const Chord& chord, const float dL_dtau_geo, const float scale,
		const float tau_geo, ChordAdjoint& adjoint) const
	{
		const float HALF_SQRT_PI_SCREEN = 0.88622692545275801f;
		if (chord.Bp_live)
			adjoint.Bp += dL_dtau_geo * chord.exp_term * HALF_SQRT_PI_SCREEN
			    * scale;
		return -dL_dtau_geo * tau_geo;
	}

	// Adjoints of u0, u1 and their difference from the N and Bp adjoints.
	__forceinline__ __device__ void long_axial_adjoint(
		const Chord& chord, const float u0, const float u1,
		const ChordAdjoint& adjoint,
		float& dL_du0, float& dL_du1, float& dL_ddifference) const
	{
		const float TWO_INV_SQRT_PI_SCREEN = 1.1283791670955126f;
		dL_du0 = adjoint.Bp * TWO_INV_SQRT_PI_SCREEN * chord.gu0
		       - 2.0f * adjoint.N * u0 * chord.gu0;
		dL_du1 = adjoint.Bp * TWO_INV_SQRT_PI_SCREEN * chord.gu1
		       + 2.0f * adjoint.N * u1 * chord.gu1;
		dL_ddifference = adjoint.Bp * TWO_INV_SQRT_PI_SCREEN
		        * chord.gu_difference
		    - 2.0f * adjoint.N * (u0 * chord.gu0 + u1 * chord.gu1);
	}

	// The Gaussian exponent is fixed, so its adjoint is zero.
	__forceinline__ __device__ float long_exponent_adjoint(
		const Chord& chord, const ChordAdjoint& adjoint) const
	{
		return 0.0f;
	}

	// Level q2 = ln(peak / cut) where peak exp(-q2) falls to cut; cut must be positive.
	__forceinline__ __device__ float cutoff_q2(float peak, float cut) const
	{
		return logf(fmaxf(peak, cut) / cut);
	}

private:
	// At and above this lambda, erf~(lambda / 2) is one in float32.
	__forceinline__ __device__ float erf_fit_saturation() const
	{
		return 12.0f;
	}

	// erf(x1) - erf(x0) for x1 > x0; same-sign tails use erfc to avoid cancellation.
	__forceinline__ __device__ float erf_interval(
		const float x0, const float x1) const
	{
		if (x0 >= 0.0f)
			return erfcf(x0) - erfcf(x1);
		if (x1 <= 0.0f)
			return erfcf(-x1) - erfcf(-x0);
		return erff(x1) - erff(x0);
	}

	// Sigmoid s(u) of the fit; it needs no clamp, because __expf saturates to inf or 0.
	__forceinline__ __device__ float fast_axial_sigmoid(const float u) const
	{
		const float z = u * fmaf(UNI_FAST_AXIAL_A, u * u, 1.0f);
		return 1.0f / (1.0f + __expf(-UNI_FAST_AXIAL_2C * z));
	}

	// erf~(lambda / 2) and its slope.
	__forceinline__ __device__ ErfFit erf_fit_half(const float lambda) const
	{
		ErfFit fit;
		if (!(lambda < erf_fit_saturation())) {
			fit.value = 1.0f;
			fit.slope = 0.0f;
			return fit;
		}
		const float x = 0.5f * lambda;
		const float s = fast_axial_sigmoid(x);
		// erf~(x) = 2 s(x) - 1, and ds/dx = 2c (1 + 3 a x^2) s (1 - s).
		fit.value = 2.0f * s - 1.0f;
		fit.slope = 2.0f * UNI_FAST_AXIAL_2C * s * (1.0f - s)
		          * fmaf(3.0f * UNI_FAST_AXIAL_A, x * x, 1.0f);
		return fit;
	}
};
