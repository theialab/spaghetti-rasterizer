#pragma once

#include <math.h>
#include "../config.h"

// Floor of the divisors and bases in the derivative formulas of the kernel.
#define BETA_GRADIENT_FLOOR 1.0e-4f
// Floor of the foot divisor: below it the foot offset and its derivatives are zero.
#define BETA_FOOT_FLOOR 1.0e-30f
// At and below this |v|, an end point of the fit uses the odd series of F.
#define BETA_SERIES_LIMIT 0.1f
#define BETA_FLT_MIN 1.17549435e-38f
#define BETA_LN2 0.693147181f
#define BETA_SQRT2 1.41421356f
#define BETA_INV_SQRT2 0.707106781f
// Range of the exponent gamma, which is also the range of the fit.
#define BETA_GAMMA_MIN 0.2f
#define BETA_GAMMA_MAX 12.5f
// Near plane: the preprocess culls a segment whose midpoint view depth is below this value.
#define BETA_NEAR_PLANE 0.01f
// Jacobian clamp: the Jacobian reads NDC x / w and y / w clamped to [-1.3, 1.3].
#define BETA_JACOBIAN_LIMIT 1.3f

// The device forms of log2, exp2 and 1 / sqrt that the kernel uses.
__device__ __forceinline__ float betaLog2(const float x)
{
	return __log2f(x);
}

__device__ __forceinline__ float betaExp2(const float x)
{
	return exp2f(x);
}

__device__ __forceinline__ float betaRsqrt(const float x)
{
	return rsqrtf(x);
}

// Fit tiers of F_gamma(v) = int_0^v (1 - t^2)^gamma dt; the EvalColorOnly render reads Eval.
enum class BetaFit { Training, Eval };

// Fit coefficients in float32, with z = BETA_FIT_Z_SCALE / sqrt(gamma + 1) + BETA_FIT_Z_OFF.
#define BETA_FIT_Z_SCALE -3.1215594f
#define BETA_FIT_Z_OFF 1.8495809f
// Table line k - 1 holds the Chebyshev coefficients of d_k; column j multiplies T_j(z).
#define BETA_FIT_TRAINING_POLYNOMIAL { \
	-1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, \
	0.86907756f, -0.08104082f, 0.012049758f, -0.00021792683f, 2.1956479e-05f, -1.45608055e-05f, -2.4834957e-05f, \
	-0.70016533f, 0.17784852f, -0.029768402f, 0.0013841696f, -0.0002165212f, 0.00020030937f, 0.000181285f, \
	0.538863f, -0.25318372f, 0.051725097f, -0.0043851244f, 0.00028628978f, -0.0007355512f, -0.0004591238f, \
	-0.39315897f, 0.28637674f, -0.07442167f, 0.010118952f, -3.2378295e-05f, 0.0011633757f, 0.000537747f, \
	0.25465247f, -0.25353765f, 0.08320036f, -0.016473958f, 0.00047484812f, -0.00091163174f, -0.00032065576f, \
	-0.12885943f, 0.15803069f, -0.06287364f, 0.016344883f, -0.0015109606f, 0.00043000313f, 0.00010007449f, \
	0.04232212f, -0.059212293f, 0.027284678f, -0.008595316f, 0.0013526595f, -0.00018219583f, -1.2701726e-05f, \
	-0.006454065f, 0.00980119f, -0.005036595f, 0.0018203161f, -0.0003864131f, 5.108729e-05f, -1.2723773e-06f}
// Chebyshev series of G = F(1) sqrt(gamma + 1), of 1 / G and of (gamma + 1) d ln F(1) / d gamma.
#define BETA_FIT_TRAINING_PEAK { \
	0.9317711f, -0.04327248f, 0.0059742252f, 8.372514e-06f, -1.3490912e-05f, 1.0639736e-06f, 1.9153707e-07f}
#define BETA_FIT_TRAINING_INVERSE_PEAK { \
	1.0743952f, 0.049604684f, -0.0057441797f, -0.0003010808f, 2.6747155e-05f, 7.308961e-07f, -3.6029135e-07f}
#define BETA_FIT_TRAINING_LOG_DERIVATIVE { \
	-0.5482568f, 0.044303734f, -0.004965764f, -0.00037956616f, 4.4368087e-05f, 2.0616567e-06f, -9.4613836e-07f}
#define BETA_FIT_EVAL_POLYNOMIAL { \
	-1.0f, 0.0f, 0.0f, 0.0f, \
	0.8639625f, -0.080043316f, 0.011840287f, -0.00032925335f, \
	-0.65780294f, 0.16117837f, -0.025375213f, 0.0017560583f, \
	0.40191287f, -0.1712049f, 0.028378023f, -0.0027375722f, \
	-0.16230038f, 0.09921428f, -0.017412446f, 0.0016617817f, \
	0.030476268f, -0.023956835f, 0.004615334f, -0.00040338145f}
#define BETA_FIT_EVAL_PEAK { \
	0.9317711f, -0.04327248f, 0.0059742285f, 8.387385e-06f, -1.3679006e-05f}
#define BETA_FIT_EVAL_INVERSE_PEAK { \
	1.0743953f, 0.049604684f, -0.005744186f, -0.00030108364f, 2.7100898e-05f}
#define BETA_FIT_EVAL_LOG_DERIVATIVE { \
	-0.5482568f, 0.044303734f, -0.004965785f, -0.00037953505f, 4.529251e-05f}

// The fit coefficients as __constant__ arrays.
[[maybe_unused]] static __constant__ const float kBetaFitTrainingPolynomial[] =
	BETA_FIT_TRAINING_POLYNOMIAL;
[[maybe_unused]] static __constant__ const float kBetaFitTrainingPeak[] =
	BETA_FIT_TRAINING_PEAK;
[[maybe_unused]] static __constant__ const float kBetaFitTrainingInversePeak[] =
	BETA_FIT_TRAINING_INVERSE_PEAK;
[[maybe_unused]] static __constant__ const float kBetaFitTrainingLogDerivative[] =
	BETA_FIT_TRAINING_LOG_DERIVATIVE;
[[maybe_unused]] static __constant__ const float kBetaFitEvalPolynomial[] =
	BETA_FIT_EVAL_POLYNOMIAL;
[[maybe_unused]] static __constant__ const float kBetaFitEvalPeak[] =
	BETA_FIT_EVAL_PEAK;
[[maybe_unused]] static __constant__ const float kBetaFitEvalInversePeak[] =
	BETA_FIT_EVAL_INVERSE_PEAK;
[[maybe_unused]] static __constant__ const float kBetaFitEvalLogDerivative[] =
	BETA_FIT_EVAL_LOG_DERIVATIVE;

// The sizes of one tier and its four tables.
template <BetaFit FIT>
struct BetaFitTables
{
	// N_p, the number of polynomial terms d_1 .. d_N_p.
	static constexpr int TERMS = FIT == BetaFit::Training ? 9 : 6;
	// N_z, the Chebyshev degree of each d_k.
	static constexpr int DEGREE = FIT == BetaFit::Training ? 6 : 3;
	// The Chebyshev degree of the series of F(1), 1 / F(1) and LF.
	static constexpr int AUX_DEGREE = FIT == BetaFit::Training ? 6 : 4;

	__device__ __forceinline__ static const float* polynomial()
	{
		if constexpr (FIT == BetaFit::Training)
			return kBetaFitTrainingPolynomial;
		else
			return kBetaFitEvalPolynomial;
	}

	__device__ __forceinline__ static const float* peak()
	{
		if constexpr (FIT == BetaFit::Training)
			return kBetaFitTrainingPeak;
		else
			return kBetaFitEvalPeak;
	}

	__device__ __forceinline__ static const float* inverse_peak()
	{
		if constexpr (FIT == BetaFit::Training)
			return kBetaFitTrainingInversePeak;
		else
			return kBetaFitEvalInversePeak;
	}

	__device__ __forceinline__ static const float* log_derivative()
	{
		if constexpr (FIT == BetaFit::Training)
			return kBetaFitTrainingLogDerivative;
		else
			return kBetaFitEvalLogDerivative;
	}
};

// Exponent of a fragment: gamma of the unfiltered kernel or gamma' of the filtered kernel.
enum class BetaExponent { Kernel, Filtered };

// Staged values: Render holds the exponents and fit sets; Backward adds their gamma slopes.
enum class BetaStage { Render, Backward };

// Branches of the axial peak P: series for lambda < 0.1, fit up to sqrt 2, and tail above.
enum class BetaPeakBranch { Series, Fit, Tail };

// Coefficients y_n of the odd series F(v) = v sum_n y_n v^(2n) and their slopes dy_n / dgamma.
struct BetaSeries
{
	float y[5];
	float slope[5];
};

// y_n = y_{n-1} (n - 1 - gamma) kappa_n with kappa_n = (2n - 1) / (n (2n + 1)).
__device__ __forceinline__ BetaSeries betaSeries(const float gamma)
{
	BetaSeries series;
	const float r2 = fmaf(gamma, -0.3f, 0.3f);
	const float r3 = fmaf(gamma, -5.0f / 21.0f, 10.0f / 21.0f);
	const float r4 = fmaf(gamma, -7.0f / 36.0f, 21.0f / 36.0f);
	series.y[0] = 1.0f;
	series.y[1] = gamma * (-1.0f / 3.0f);
	series.y[2] = series.y[1] * r2;
	series.y[3] = series.y[2] * r3;
	series.y[4] = series.y[3] * r4;
	series.slope[0] = 0.0f;
	series.slope[1] = -1.0f / 3.0f;
	series.slope[2] = fmaf(series.slope[1], r2, -(0.3f * series.y[1]));
	series.slope[3] = fmaf(series.slope[2], r3,
	                       -((5.0f / 21.0f) * series.y[2]));
	series.slope[4] = fmaf(series.slope[3], r4,
	                       -((7.0f / 36.0f) * series.y[3]));
	return series;
}

// Fit set p_0 = F(1), p_k = d_k F(1)^(1-k) at stride; Backward also writes the gamma slopes.
template <BetaFit FIT, BetaStage STAGE>
__device__ __forceinline__ void betaFitSet(
	const float gamma, float* p, float* slope, const int stride)
{
	using Tables = BetaFitTables<FIT>;
	constexpr int TERMS = Tables::TERMS;
	constexpr int DEGREE = Tables::DEGREE;
	constexpr int AUX_DEGREE = Tables::AUX_DEGREE;
	constexpr int TOP = DEGREE > AUX_DEGREE ? DEGREE : AUX_DEGREE;
	const float* a = Tables::polynomial();
	const float gp1 = gamma + 1.0f;
	const float r = betaRsqrt(gp1);
	const float z = fmaf(r, BETA_FIT_Z_SCALE, BETA_FIT_Z_OFF);
	const float z2 = z + z;
	float T[TOP + 1];
	T[0] = 1.0f;
	T[1] = z;
#pragma unroll
	for (int j = 2; j <= TOP; j++)
		T[j] = fmaf(z2, T[j - 1], -T[j - 2]);
	float d[TERMS];
#pragma unroll
	for (int k = 0; k < TERMS; k++) {
		float acc = a[k * (DEGREE + 1)];
#pragma unroll
		for (int j = 1; j <= DEGREE; j++)
			acc = fmaf(a[k * (DEGREE + 1) + j], T[j], acc);
		d[k] = acc;
	}
	const float* peak = Tables::peak();
	const float* inverse_peak = Tables::inverse_peak();
	float G = peak[0];
	float G_inverse = inverse_peak[0];
#pragma unroll
	for (int j = 1; j <= AUX_DEGREE; j++) {
		G = fmaf(peak[j], T[j], G);
		G_inverse = fmaf(inverse_peak[j], T[j], G_inverse);
	}
	const float F1 = r * G;
	const float inverse_F1 = (gp1 * r) * G_inverse;
	p[0] = F1;
	p[stride] = d[0];
	// power = F(1)^-k for the term k + 1.
	float power = inverse_F1;
#pragma unroll
	for (int k = 1; k < TERMS; k++) {
		p[(k + 1) * stride] = d[k] * power;
		power *= inverse_F1;
	}
	if constexpr (STAGE == BetaStage::Backward) {
		const float* log_derivative = Tables::log_derivative();
		float L_hat = log_derivative[0];
#pragma unroll
		for (int j = 1; j <= AUX_DEGREE; j++)
			L_hat = fmaf(log_derivative[j], T[j], L_hat);
		const float r2 = r * r;
		const float LF = r2 * L_hat;
		const float z_slope = (r2 * r) * (-0.5f * BETA_FIT_Z_SCALE);
		// T_j' = j U_{j-1}: U_0 = 1, U_1 = 2 z, U_j = 2 z U_{j-1} - U_{j-2}.
		float U[DEGREE];
		U[0] = 1.0f;
		U[1] = z2;
#pragma unroll
		for (int j = 2; j < DEGREE; j++)
			U[j] = fmaf(z2, U[j - 1], -U[j - 2]);
		float d_slope[TERMS];
#pragma unroll
		for (int k = 0; k < TERMS; k++) {
			float acc = a[k * (DEGREE + 1) + 1];
#pragma unroll
			for (int j = 2; j <= DEGREE; j++)
				acc = fmaf(float(j) * a[k * (DEGREE + 1) + j], U[j - 1], acc);
			d_slope[k] = acc * z_slope;
		}
		slope[0] = F1 * LF;
		slope[stride] = d_slope[0];
		power = inverse_F1;
#pragma unroll
		for (int k = 1; k < TERMS; k++) {
			slope[(k + 1) * stride] =
			    fmaf(-(float(k) * LF), d[k], d_slope[k]) * power;
			power *= inverse_F1;
		}
	}
}

// D = F(v_hi) - F(v_lo) from F and Fc = F(1) - F at |v_lo| and |v_hi|, with F odd.
__device__ __forceinline__ float betaInterval(
	const float lo_value, const float lo_complement, const bool lo_series,
	const float hi_value, const float hi_complement, const bool hi_series,
	const bool positive, const bool negative)
{
	// A same-sign window uses the series only if both ends do, so no difference mixes two forms.
	const bool both_series = lo_series && hi_series;
	const float f_hi = positive ? hi_value : lo_value;
	const float f_lo = positive ? lo_value : hi_value;
	const float small = f_hi - f_lo;
	const float tail_positive = lo_complement - hi_complement;
	const float tail = positive ? tail_positive : -tail_positive;
	const float cross = hi_value + lo_value;
	return (positive || negative) ? (both_series ? small : tail) : cross;
}

// Exponent gamma = 4 e^b of one primitive, clamped to the range of the fit.
struct BetaShape
{
	float gamma;
	// The clamp of 4 e^b acts, so b takes no gradient.
	bool clamped;
};

__device__ __forceinline__ BetaShape betaShape(const float b)
{
	BetaShape shape;
	// 4 e^b = 4 exp2(b log2(e)).
	const float gamma_raw = 4.0f * betaExp2(b * 1.44269504f);
	shape.clamped = !(gamma_raw >= BETA_GAMMA_MIN && gamma_raw <= BETA_GAMMA_MAX);
	shape.gamma = fminf(fmaxf(gamma_raw, BETA_GAMMA_MIN), BETA_GAMMA_MAX);
	return shape;
}

// dL/db of one primitive from dL/dgamma, with d gamma / db = gamma where no clamp acts.
__device__ __forceinline__ float betaShapeAdjoint(
	const BetaShape& shape, const float dL_dgamma)
{
	return shape.clamped ? 0.0f : dL_dgamma * shape.gamma;
}

// Beta kernel k(q2) = (1 - 2 q2)_+^gamma of Deformable Beta Splatting, with gamma per primitive.
template <BetaFit FIT>
struct BetaKernel
{
	static constexpr int TERMS = BetaFitTables<FIT>::TERMS;
	// One coefficient set: p_0 .. p_N_p.
	static constexpr int SET = TERMS + 1;
	// The slots of the staged values; gamma' = gamma, so each slot of gamma' is the slot of gamma.
	static constexpr int GAMMA = 0;
	static constexpr int GAMMA_FILTERED = GAMMA;
	static constexpr int SET_KERNEL = 1;
	static constexpr int SET_FILTERED = SET_KERNEL;
	static constexpr int SLOPE_KERNEL = 1 + SET;
	static constexpr int SLOPE_FILTERED = SLOPE_KERNEL;
	static constexpr int kRenderValues = 1 + SET;
	static constexpr int kBackwardValues = 1 + 2 * SET;
	// One shape parameter b for each primitive, and compact support.
	static constexpr int kShapeParams = 1;
	static constexpr bool kCompactSupport = true;
	// The colour-only render bins with the tile outline and stages 64 primitives per round: more blocks fit on one SM.
	static constexpr bool kTileOutline = true;
	static constexpr int kColorOnlyBatch = 64;
	// The long-segment exponent is E = d_perp^T K d_perp, without the float32 cancellation of d^T K d - r^2 / h.
	static constexpr bool kPerpendicularExponent = true;
	// The colour-only render reads the eval tier of the fit.
	using ColorOnly = BetaKernel<BetaFit::Eval>;

	// The staged values of this primitive, stride floats apart.
	const float* staged = nullptr;
	int stride = 0;
	// betaSeries(gamma); prepare() fills it before the first end point, end-point slope or peak of a fragment.
	mutable BetaSeries series = {};
	// The extent of each primitive; the preprocess sets it from the host value beta_extent.
	BetaExtent extent = BetaExtent::Support;

	__device__ __forceinline__ float value(const int slot) const
	{
		return staged[slot * stride];
	}

	__device__ __forceinline__ void prepare() const
	{
		series = betaSeries(gamma());
	}

	__device__ __forceinline__ float gamma() const
	{
		return value(GAMMA);
	}

	__device__ __forceinline__ float gamma_filtered() const
	{
		return value(GAMMA_FILTERED);
	}

	__device__ __forceinline__ float exponent(
		const BetaExponent which) const
	{
		return which == BetaExponent::Filtered ? gamma_filtered() : gamma();
	}

	__device__ __forceinline__ static int set_slot(
		const BetaExponent which)
	{
		return which == BetaExponent::Filtered ? SET_FILTERED : SET_KERNEL;
	}

	__device__ __forceinline__ static int slope_slot(
		const BetaExponent which)
	{
		return which == BetaExponent::Filtered ? SLOPE_FILTERED : SLOPE_KERNEL;
	}

	// Writes gamma and its fit set (Backward: also the slopes) to values[slot * stride].
	template <BetaStage STAGE>
	__device__ __forceinline__ static void stage(
		const float gamma_value, float* values, const int stride_values)
	{
		values[GAMMA * stride_values] = gamma_value;
		betaFitSet<FIT, STAGE>(
		    gamma_value, values + SET_KERNEL * stride_values,
		    values + SLOPE_KERNEL * stride_values, stride_values);
	}

	// The kernel of the staged values at values, stride floats apart.
	__device__ __forceinline__ static BetaKernel from_staged(const float* values, const int stride_values)
	{
		return {values, stride_values};
	}

	// Stage gamma of the shape b and its fit set in values; return gamma, with the sign bit of a clamp.
	__device__ __forceinline__ static float stage_primitive(
		const float* kernel_shape, const int primitive, float* values)
	{
		const BetaShape beta_shape = betaShape(kernel_shape[primitive]);
		stage<BetaStage::Render>(beta_shape.gamma, values, 1);
		return copysignf(beta_shape.gamma, beta_shape.clamped ? -1.0f : 1.0f);
	}

	// Stage gamma of the record of one primitive and its fit set in values for the render.
	__device__ __forceinline__ static void stage_record(
		const float* records, const int primitive, float* values, const int stride_values)
	{
		// The record holds +-gamma.
		stage<BetaStage::Render>(fabsf(records[primitive]), values, stride_values);
	}

	// Stage gamma, its fit set and their slopes for the backward; an entry past the tile range stages gamma = 1.
	__device__ __forceinline__ static void stage_backward(
		const bool valid, const float* records, const uint32_t primitive, float* values, const int stride_values)
	{
		const float gamma_value = valid ? fabsf(records[primitive]) : 1.0f;
		stage<BetaStage::Backward>(gamma_value, values, stride_values);
	}

	// dL/db sums the adjoints of gamma and gamma'; the sign bit of the record marks a clamp.
	__device__ __forceinline__ static float shape_adjoint(
		const float record, const float dL_dgamma, const float dL_dgamma_filtered)
	{
		BetaShape beta_shape;
		beta_shape.gamma = fabsf(record);
		beta_shape.clamped = signbit(record);
		return betaShapeAdjoint(beta_shape, dL_dgamma + dL_dgamma_filtered);
	}

	// Near plane: cull a primitive whose midpoint view depth is below BETA_NEAR_PLANE.
	__device__ __forceinline__ bool culls_depth(const float depth) const
	{
		return depth < BETA_NEAR_PLANE;
	}

	// The off-image cull replaces the side planes; cull a centerline with constant w below w = UNI_CLIP_W_MIN.
	__device__ __forceinline__ bool culls_centerline(const float4 pA_hom, const float4 d_hom) const
	{
		return d_hom.w == 0.0f && pA_hom.w - UNI_CLIP_W_MIN < 0.0f;
	}

	// A Beta primitive has no peak cull, so this check culls a primitive of zero mass.
	__device__ __forceinline__ bool culls_zero_mass(const bool exact, const float metric) const
	{
		return !(exact || metric > 0.0f);
	}

	// A Beta primitive has no peak cull.
	__device__ __forceinline__ bool culls_peak(const float peak) const
	{
		return false;
	}

	// The off-image cull of a Beta primitive: the quad box, grown by eps, misses the image.
	__device__ __forceinline__ bool culls_off_image(const float min_x, const float max_x, const float min_y,
		const float max_y, const float eps, const int W, const int H) const
	{
		return max_x + eps < 0.0f || min_x - eps > (float)(W - 1) || max_y + eps < 0.0f
			|| min_y - eps > (float)(H - 1);
	}

	// A Beta centerline can miss the image, so the pad cap adds |center_img - image center| to diag.
	__device__ __forceinline__ float pad_cap(const float diag, const float2 center_img, const int W,
		const int H) const
	{
		return diag + hypotf(center_img.x - 0.5f * (float)(W - 1), center_img.y - 0.5f * (float)(H - 1));
	}

	// The extent is the level set q2 < cutoff_q2: the support of k, or the alpha cut where peak k(q2) = cut.
	__device__ __forceinline__ float extent_cutoff(const float peak, const float cut) const
	{
		float cutoff_q2 = 0.5f;
		if (extent == BetaExtent::AlphaCut) {
			// peak (1 - 2 q2)^gamma' = cut at the cut; the floor 1e-6 keeps a degenerate level set.
			const float ratio = cut / fmaxf(peak, cut);
			cutoff_q2 = fmaxf(0.5f * (1.0f - betaExp2(betaLog2(ratio) / gamma_filtered())), 1e-6f);
		}
		return cutoff_q2;
	}

	// The Jacobian reads the midpoint with NDC x / w, y / w clamped to BETA_JACOBIAN_LIMIT; true for a clamp.
	__device__ __forceinline__ bool jacobian_point(const float4 center_hom, const float safe_center_w,
		float2& point) const
	{
		const float limit = BETA_JACOBIAN_LIMIT * safe_center_w;
		point = {fminf(fmaxf(center_hom.x, -limit), limit), fminf(fmaxf(center_hom.y, -limit), limit)};
		return point.x != center_hom.x || point.y != center_hom.y;
	}

	// The backward Jacobian reads z clamp(x / z, +-limit) for the view coordinate x; true for a clamp.
	__device__ __forceinline__ static bool jacobian_view(const float x, const float z, const float inv_z,
		const float limit, float& jacobian)
	{
		const float ratio = x * inv_z;
		jacobian = z * fminf(limit, fmaxf(-limit, ratio));
		return !(ratio <= limit && ratio >= -limit);
	}

	// Limit of x / z of the Jacobian clamp, BETA_JACOBIAN_LIMIT tan_fov, for an image size and a focal length.
	__host__ static float jacobian_limit(const int size, const float focal)
	{
		return BETA_JACOBIAN_LIMIT * 0.5f * size / focal;
	}

	// The product s3d^2 (J J^T)_ab of c_3 rounds before the sum, with no fused multiply-add.
	__device__ __forceinline__ float filter_product(const float filter_variance, const float jj) const
	{
		return __fmul_rn(filter_variance, jj);
	}

	// Reject a fragment whose det cancels to the floor, where K = adj(c) / floor can overflow.
	__device__ __forceinline__ bool rejects_floored_det(const bool det_live) const
	{
		return !det_live;
	}

	// Reject when the minimum of q2 - 2 t rho_edge + t^2 h over |t| <= 1/2 is above cutoff.
	__device__ __forceinline__ bool rejects_point(const float q2, const float rho_edge, const float h,
		const float cutoff) const
	{
		const float rho_abs = fabsf(rho_edge);
		const float min_q2 = rho_abs < 0.5f * h ? q2 - rho_edge * rho_edge / h
			: q2 - rho_abs + 0.25f * h;
		return min_q2 > cutoff;
	}

	// rejects_point without a division: q2_adj, rho_adj and h_adj are q2, rho_edge and h times det c.
	__device__ __forceinline__ bool rejects_point_adj(const float q2_adj, const float rho_adj,
		const float h_adj, const float cutoff, const float det) const
	{
		const float rho_adj_abs = fabsf(rho_adj);
		return 2.0f * rho_adj_abs < h_adj ? (q2_adj - cutoff * det) * h_adj > rho_adj * rho_adj
			: q2_adj - rho_adj_abs + 0.25f * h_adj > cutoff * det;
	}

	// Threshold on lambda below which the short-segment forms apply.
	__device__ __forceinline__ float point_lambda() const
	{
		return 0.1f;
	}

	// F(v) and Fc(v) = Psi(v) Poly(v) at |v| in [0, 1], with Psi(v) = (1 - v^2)^(gamma + 1).
	struct Endpoint
	{
		float v;
		// log2(omega), Psi and Poly.
		float lw, psi, poly;
		float complement;
		// sum_n y_n v^(2n), so that F = v series_sum at and below the series limit.
		float series_sum;
		float value;
		bool series;
	};

	__device__ __forceinline__ Endpoint endpoint(
		const BetaExponent which, const float v) const
	{
		const int set = set_slot(which);
		const float gamma_value = exponent(which);
		Endpoint end;
		end.v = v;
		// The FLT_MIN floor of omega keeps Psi ln(omega) = 0, not NaN, at |v| = 1.
		const float omega = fmaxf(fmaf(-v, v, 1.0f), BETA_FLT_MIN);
		end.lw = betaLog2(omega);
		end.psi = betaExp2((gamma_value + 1.0f) * end.lw);
		float acc = value(set + TERMS);
#pragma unroll
		for (int k = TERMS - 1; k >= 0; k--)
			acc = fmaf(acc, v, value(set + k));
		end.poly = acc;
		end.complement = end.psi * end.poly;
		const float u = v * v;
		float sum = series.y[4];
#pragma unroll
		for (int n = 3; n >= 0; n--)
			sum = fmaf(sum, u, series.y[n]);
		end.series_sum = sum;
		end.series = v <= BETA_SERIES_LIMIT;
		// The training tier forms F(1) - Psi Poly with one fmaf, so the compiler cannot round Psi Poly first.
		if constexpr (FIT == BetaFit::Training)
			end.value = end.series ? sum * v : fmaf(-end.psi, end.poly, value(set));
		else
			end.value = end.series ? sum * v : value(set) - end.complement;
		return end;
	}

	// dFc / dgamma and dF / dgamma at one end point.
	struct EndpointSlope
	{
		float complement;
		float value;
	};

	__device__ __forceinline__ EndpointSlope endpoint_slope(
		const BetaExponent which, const Endpoint& end) const
	{
		const int slope_set = slope_slot(which);
		const float v = end.v;
		float acc = value(slope_set + TERMS);
#pragma unroll
		for (int k = TERMS - 1; k >= 0; k--)
			acc = fmaf(acc, v, value(slope_set + k));
		EndpointSlope slope;
		const float ln_omega = end.lw * BETA_LN2;
		slope.complement = end.psi * fmaf(ln_omega, end.poly, acc);
		const float u = v * v;
		float sum = series.slope[4];
#pragma unroll
		for (int n = 3; n >= 1; n--)
			sum = fmaf(sum, u, series.slope[n]);
		slope.value = end.series ? (sum * u) * v
		                         : value(slope_set) - slope.complement;
		return slope;
	}

	// Axial peak P(lambda) = L(0, lambda / 2, lambda / 2) / lambda of one exponent.
	struct Peak
	{
		BetaPeakBranch branch;
		float lambda;
		// Series: base = 1 - 0.3 lambda^2 and power = base^gamma.
		float base, power;
		// Fit: the end point at v = lambda / sqrt 2.
		Endpoint end;
		float P;
	};

	__device__ __forceinline__ Peak axial_peak(
		const BetaExponent which, const float lambda) const
	{
		Peak peak;
		peak.lambda = lambda;
		peak.base = 1.0f;
		peak.power = 1.0f;
		const float gamma_value = exponent(which);
		if (lambda < point_lambda()) {
			// The 3-point Gauss-Legendre rule of short_chord at q2 = rho = 0.
			peak.branch = BetaPeakBranch::Series;
			peak.base = fmaf(-0.3f * lambda, lambda, 1.0f);
			peak.power = betaExp2(gamma_value * betaLog2(peak.base));
			peak.P = fmaf(5.0f / 9.0f, peak.power, 4.0f / 9.0f);
		} else if (lambda <= BETA_SQRT2) {
			peak.branch = BetaPeakBranch::Fit;
			const float v = lambda * BETA_INV_SQRT2;
			peak.end = endpoint(which, v);
			peak.P = peak.end.value / v;
		} else {
			peak.branch = BetaPeakBranch::Tail;
			peak.P = BETA_SQRT2 * value(set_slot(which)) / lambda;
		}
		return peak;
	}

	// d ln P / d ln lambda and d ln P / d gamma of one peak.
	struct PeakSlope
	{
		float log_lambda;
		float log_gamma;
	};

	__device__ __forceinline__ PeakSlope axial_peak_slope(
		const BetaExponent which, const Peak& peak) const
	{
		PeakSlope slope;
		const float gamma_value = exponent(which);
		if (peak.branch == BetaPeakBranch::Series) {
			const float lambda2 = peak.lambda * peak.lambda;
			const float power_down = betaExp2(
			    (gamma_value - 1.0f) * betaLog2(peak.base));
			slope.log_lambda = -(1.0f / 3.0f) * gamma_value * lambda2
			                 * power_down / peak.P;
			slope.log_gamma = (5.0f / 9.0f) * peak.power
			                * (betaLog2(peak.base) * BETA_LN2) / peak.P;
		} else if (peak.branch == BetaPeakBranch::Fit) {
			const float edge = peak.end.v < 1.0f
			    ? betaExp2(gamma_value * peak.end.lw) : 0.0f;
			slope.log_lambda = edge / peak.P - 1.0f;
			const EndpointSlope end_slope = endpoint_slope(which, peak.end);
			slope.log_gamma = end_slope.value / peak.end.value;
		} else {
			const int set = set_slot(which);
			slope.log_lambda = -1.0f;
			slope.log_gamma = value(slope_slot(which)) / value(set);
		}
		return slope;
	}

#if SPAGHETTI_ETA == SPAGHETTI_ETA_PEAK_INTEGRAL
	// U(g) per unit Q0, g^2 / P(lambda_int / g) with the axial peak P of gamma.
	struct Unfiltered
	{
		Peak peak;
		float value;
	};

	__device__ __forceinline__ Unfiltered unfiltered(
		const float lambda_int, const float g) const
	{
		Unfiltered record;
		record.peak = axial_peak(BetaExponent::Kernel, lambda_int / g);
		record.value = g * g / record.peak.P;
		return record;
	}

	// Adjoint of amplitude = Q0 g^2 / P(lambda_int / g); writes dL/d(lambda_int^2) and dL/dg.
	__device__ __forceinline__ void unfiltered_adjoint(
		const Unfiltered& record, const float dL_damplitude,
		const float amplitude, const float g, const float lambda_int,
		float& dL_dlambda_int2, float& dL_dg) const
	{
		const PeakSlope slope = axial_peak_slope(
		    BetaExponent::Kernel, record.peak);
		if (record.peak.branch == BetaPeakBranch::Series) {
			// The series form has no division by lambda_int^2, so it is finite at lambda_int = 0.
			const float gamma_value = gamma();
			const float power_down = betaExp2(
			    (gamma_value - 1.0f) * betaLog2(record.peak.base));
			dL_dlambda_int2 = dL_damplitude * amplitude * gamma_value
			    * power_down / (6.0f * record.peak.P * g * g);
		} else {
			dL_dlambda_int2 = -dL_damplitude * amplitude * slope.log_lambda
			    / (2.0f * lambda_int * lambda_int);
		}
		dL_dg = dL_damplitude * amplitude * (2.0f + slope.log_lambda) / g;
	}

	// Exponent adjoint of U: d amplitude / d gamma = -amplitude d ln P / d gamma.
	__device__ __forceinline__ float unfiltered_exponent_adjoint(
		const Unfiltered& record, const float dL_damplitude,
		const float amplitude) const
	{
		const PeakSlope slope = axial_peak_slope(
		    BetaExponent::Kernel, record.peak);
		return -dL_damplitude * amplitude * slope.log_gamma;
	}
#else
	// U(g) per unit Q0, g^2 / eta(kappa0) of the build, with the peak record of eta.
	struct Unfiltered
	{
		Peak peak;
		float value;
	};

	// eta(kappa0) of the build as a peak record: 1, c_beta / kappa0 = sqrt 2 F(1) / kappa0, or P(kappa0).
	__device__ __forceinline__ Peak eta_variant(const float kappa0) const
	{
#if SPAGHETTI_ETA == SPAGHETTI_ETA_3D_DENSITY_PEAK
		return axial_peak(BetaExponent::Kernel, kappa0);
#else
		// The unit mass and the arc length use the tail record, at every kappa0.
		Peak peak;
		peak.branch = BetaPeakBranch::Tail;
		peak.lambda = kappa0;
		peak.base = 1.0f;
		peak.power = 1.0f;
#if SPAGHETTI_ETA == SPAGHETTI_ETA_UNIT_MASS
		peak.P = 1.0f;
#else
		peak.P = BETA_SQRT2 * value(SET_KERNEL) / kappa0;
#endif
		return peak;
#endif
	}

	// d ln eta / d ln kappa0 and d ln eta / d gamma of eta_variant; eta = 1 has none.
	__device__ __forceinline__ PeakSlope eta_variant_slope(const Peak& peak) const
	{
#if SPAGHETTI_ETA == SPAGHETTI_ETA_UNIT_MASS
		return PeakSlope{0.0f, 0.0f};
#else
		return axial_peak_slope(BetaExponent::Kernel, peak);
#endif
	}

	// U(g) = g^2 / eta(kappa0) at station g; kappa0 does not taper with g.
	__device__ __forceinline__ Unfiltered unfiltered(
		const float kappa0, const float g) const
	{
		Unfiltered record;
		record.peak = eta_variant(kappa0);
		record.value = g * g / record.peak.P;
		return record;
	}

	// Adjoint of amplitude = Q0 g^2 / eta(kappa0); writes dL/d(kappa0^2) and dL/dg.
	__device__ __forceinline__ void unfiltered_adjoint(
		const Unfiltered& record, const float dL_damplitude,
		const float amplitude, const float g, const float kappa0,
		float& dL_dkappa0_2, float& dL_dg) const
	{
		if (record.peak.branch == BetaPeakBranch::Series) {
			// The series form has no division by kappa0^2, so it is finite at kappa0 = 0.
			const float gamma_value = gamma();
			const float power_down = betaExp2(
			    (gamma_value - 1.0f) * betaLog2(record.peak.base));
			dL_dkappa0_2 = dL_damplitude * amplitude * gamma_value
			    * power_down / (6.0f * record.peak.P);
		} else {
			// A segment with A = B has zero density under the arc length and takes no gradient here.
			const PeakSlope slope = eta_variant_slope(record.peak);
			dL_dkappa0_2 = kappa0 > 0.0f ? -dL_damplitude * amplitude * slope.log_lambda
			    / (2.0f * kappa0 * kappa0) : 0.0f;
		}
		dL_dg = 2.0f * dL_damplitude * amplitude / g;
	}

	// Exponent adjoint of U: d amplitude / d gamma = -amplitude d ln eta / d gamma.
	__device__ __forceinline__ float unfiltered_exponent_adjoint(
		const Unfiltered& record, const float dL_damplitude,
		const float amplitude) const
	{
		const PeakSlope slope = eta_variant_slope(record.peak);
		return -dL_damplitude * amplitude * slope.log_gamma;
	}
#endif

	// U = A |n| g^2 / P(lambda) of gamma at the station g, lambda = sqrt(h) / (g |n| W); U = 0 for zero mass.
	__device__ __forceinline__ float station_unfiltered(
		const float A, const float N, const float W, const float metric,
		const bool exact, const float length, const float g) const
	{
		float unfiltered_value = 0.0f;
		if (exact || metric > 0.0f) {
#if SPAGHETTI_ETA != SPAGHETTI_ETA_PEAK_INTEGRAL
			// U = A |n| g^2 / eta of the build at the packed length; the unit mass reads no length.
			unfiltered_value = A * N * unfiltered(length, g).value;
#else
			const float root_metric = sqrtf(metric);
			const Peak peak = axial_peak(BetaExponent::Kernel, root_metric / (g * N * W));
			if (peak.branch == BetaPeakBranch::Series)
				unfiltered_value = A * g * g * N / peak.P;
			else
				unfiltered_value = A * g * root_metric / (BETA_SQRT2 * W
					* (peak.branch == BetaPeakBranch::Fit ? peak.end.value : value(SET_KERNEL)));
#endif
		}
		return unfiltered_value;
	}

	// V = P(lambda_f) / sqrt(det c) of gamma' for a station conic c, with lambda_f^2 = e^T adj(c) e / det c.
	__device__ __forceinline__ float station_filtered(
		const float h_f, const float det, const float lambda_f) const
	{
		if (lambda_f < point_lambda()) {
			const float power = betaExp2(gamma_filtered() * betaLog2(fmaf(-0.3f, h_f / det, 1.0f)));
			return fmaf(5.0f / 9.0f, power, 4.0f / 9.0f) * betaRsqrt(det);
		}
		const Peak peak = axial_peak(BetaExponent::Filtered, lambda_f);
		return BETA_SQRT2 * (peak.branch == BetaPeakBranch::Fit ? peak.end.value : value(SET_FILTERED))
			* betaRsqrt(h_f);
	}

	// State of one segment integral of gamma': long-segment fields, then short-segment fields.
	struct Chord
	{
		// Fields of the long segment.
		float u0, u1, lambda;
		float a, log2_a, c, inverse_c;
		float v_lo, v_hi;
		Endpoint lo, hi;
		bool positive, negative;
		float D_raw, D;
		// a^gamma' and L = c a^gamma' D.
		float a_power, L;
		// a > 0 and D_raw > 0: L > 0.
		bool live;
		float offset;
		// Fields of the short segment.
		float q2, h, rho;
		// Support [t_lo, t_hi] in [-1/2, 1/2]; lo_root and hi_root mark an end at a root.
		float t_lo, t_hi, half, mid;
		bool lo_root, hi_root, support;
		// sqrt(max(Dsc, f h / 2)), the root scale of the derivatives.
		float root_scale;
		// The nodes t_i, the bases 1 - 2 Q(t_i) and k_i = base_i^gamma'.
		float t[3], base[3], k[3];
		// sum_i w_i k_i, sum_i w_i t_i k_i and S = half sum_i w_i k_i.
		float weight_sum, moment_sum, S;
		float short_offset;
	};

	// Adjoints of L and of the foot offset of one long segment.
	struct ChordAdjoint
	{
		float L;
		float offset;
	};

	// 3-point Gauss-Legendre S over the part of [-1/2, 1/2] where 1 - 2 Q(t) > 0; q2, h >= 0.
	__device__ __forceinline__ Chord short_chord(
		const float q2, const float h, const float rho) const
	{
		Chord chord;
		chord.q2 = q2;
		chord.h = h;
		chord.rho = rho;
		// The support ends are the roots of h t^2 - 2 rho t + (q2 - 1/2) = 0.
		const float dsc = fmaf(rho, rho, h * (0.5f - q2));
		const float root = sqrtf(fmaxf(dsc, 0.0f));
		const float R = rho + copysignf(root, rho);
		// The roots, with -1 and 1 for "no root on this side".
		float r_lo = -1.0f;
		float r_hi = 1.0f;
		bool support = dsc >= 0.0f;
		if (R == 0.0f) {
			support = support && q2 < 0.5f;
		} else {
			const float t_b = (q2 - 0.5f) / R;
			if (h > 0.0f) {
				const float t_a = R / h;
				r_lo = fminf(t_a, t_b);
				r_hi = fmaxf(t_a, t_b);
			} else if (rho > 0.0f) {
				r_lo = t_b;
			} else {
				r_hi = t_b;
			}
		}
		// Root guard: a root end with a zero root scale gets an empty interval, so no support.
		const float root_scale2 = fmaxf(dsc, 0.5f * BETA_GRADIENT_FLOOR * h);
		if (!(root_scale2 > 0.0f) && (r_lo > -0.5f || r_hi < 0.5f)) {
			r_lo = 0.5f;
			r_hi = -0.5f;
		}
		chord.lo_root = r_lo > -0.5f;
		chord.hi_root = r_hi < 0.5f;
		chord.t_lo = fmaxf(r_lo, -0.5f);
		chord.t_hi = fminf(r_hi, 0.5f);
		chord.root_scale = sqrtf(root_scale2);
		chord.support = support && chord.t_hi > chord.t_lo;
		chord.half = chord.support ? 0.5f * (chord.t_hi - chord.t_lo) : 0.0f;
		chord.mid = 0.5f * (chord.t_hi + chord.t_lo);
		const float node = 0.774596669f;  // sqrt(3/5)
		const float gamma_value = gamma_filtered();
#pragma unroll
		for (int i = 0; i < 3; i++) {
			chord.t[i] = fmaf(chord.half, float(i - 1) * node, chord.mid);
			const float Q = fmaf(chord.t[i], fmaf(chord.t[i], h, -2.0f * rho),
			                     q2);
			chord.base[i] = fmaf(-2.0f, Q, 1.0f);
			chord.k[i] = (chord.support && chord.base[i] > 0.0f)
			    ? betaExp2(gamma_value * betaLog2(chord.base[i])) : 0.0f;
		}
		const float side = 5.0f / 9.0f;
		const float middle = 8.0f / 9.0f;
		chord.weight_sum = fmaf(side, chord.k[0] + chord.k[2],
		                        middle * chord.k[1]);
		chord.moment_sum = fmaf(side,
		    fmaf(chord.t[0], chord.k[0], chord.t[2] * chord.k[2]),
		    middle * chord.t[1] * chord.k[1]);
		chord.S = chord.half * chord.weight_sum;
		// The foot guard: below the floor the offset is 0.
		chord.short_offset = chord.weight_sum >= BETA_FOOT_FLOOR
		    ? chord.moment_sum / chord.weight_sum : 0.0f;
		return chord;
	}

	__device__ __forceinline__ float short_integral(
		const Chord& chord) const
	{
		return chord.S;
	}

	// Foot offset t_bar - 1/2 = sum_i w_i t_i k_i / sum_i w_i k_i, from the kernel values of S; rho takes no part.
	__device__ __forceinline__ float short_foot_offset(const Chord& chord, const float rho) const
	{
		return chord.short_offset;
	}

	// Derivatives of S and of the foot offset of the discrete rule in q2, h, rho and gamma'.
	struct ShortSlope
	{
		float S[3];
		float offset[3];
		float S_gamma;
		float offset_gamma;
	};

	__device__ __forceinline__ ShortSlope short_slope(
		const Chord& chord) const
	{
		ShortSlope slope;
#pragma unroll
		for (int x = 0; x < 3; x++) {
			slope.S[x] = 0.0f;
			slope.offset[x] = 0.0f;
		}
		slope.S_gamma = 0.0f;
		slope.offset_gamma = 0.0f;
		if (!chord.support)
			return slope;
		const float gamma_value = gamma_filtered();
		const float node = 0.774596669f;
		const float weight[3] = {5.0f / 9.0f, 8.0f / 9.0f, 5.0f / 9.0f};
		float kprime[3], log_base[3];
#pragma unroll
		for (int i = 0; i < 3; i++) {
			const float floored = fmaxf(chord.base[i], BETA_GRADIENT_FLOOR);
			kprime[i] = -2.0f * gamma_value
			    * betaExp2((gamma_value - 1.0f) * betaLog2(floored));
			log_base[i] = chord.k[i] > 0.0f
			    ? betaLog2(chord.base[i]) * BETA_LN2 : 0.0f;
		}
		// The foot guard of short_chord: below the floor the offset and its slopes are 0.
		const bool weighted = chord.weight_sum >= BETA_FOOT_FLOOR;
		const float inverse_sum = weighted ? 1.0f / chord.weight_sum : 0.0f;
		const float o = chord.short_offset;
		// With support, a zero root scale has no root end, so no root term reads inverse_scale.
		const float inverse_scale = chord.root_scale > 0.0f
		    ? 0.5f / chord.root_scale : 0.0f;
#pragma unroll
		for (int x = 0; x < 3; x++) {
			// Q_x(t) of the variable x = q2, h, rho.
			const float t_lo = chord.t_lo;
			const float t_hi = chord.t_hi;
			const float q_lo = x == 0 ? 1.0f
			    : (x == 1 ? t_lo * t_lo : -2.0f * t_lo);
			const float q_hi = x == 0 ? 1.0f
			    : (x == 1 ? t_hi * t_hi : -2.0f * t_hi);
			const float d_lo = chord.lo_root ? q_lo * inverse_scale : 0.0f;
			const float d_hi = chord.hi_root ? -q_hi * inverse_scale : 0.0f;
			const float d_half = 0.5f * (d_hi - d_lo);
			const float d_mid = 0.5f * (d_hi + d_lo);
			float sum_dk = 0.0f;
			float sum_offset = 0.0f;
#pragma unroll
			for (int i = 0; i < 3; i++) {
				const float t = chord.t[i];
				const float dt = fmaf(float(i - 1) * node, d_half, d_mid);
				const float q_x = x == 0 ? 1.0f
				    : (x == 1 ? t * t : -2.0f * t);
				const float q_t = 2.0f * fmaf(t, chord.h, -chord.rho);
				const float dk = kprime[i] * fmaf(q_t, dt, q_x);
				sum_dk = fmaf(weight[i], dk, sum_dk);
				sum_offset = fmaf(weight[i],
				    fmaf(t - o, dk, chord.k[i] * dt), sum_offset);
			}
			slope.S[x] = fmaf(d_half, chord.weight_sum, chord.half * sum_dk);
			slope.offset[x] = sum_offset * inverse_sum;
		}
		float sum_gamma = 0.0f;
		float sum_offset_gamma = 0.0f;
#pragma unroll
		for (int i = 0; i < 3; i++) {
			const float term = weight[i] * chord.k[i] * log_base[i];
			sum_gamma += term;
			sum_offset_gamma = fmaf(chord.t[i] - o, term, sum_offset_gamma);
		}
		slope.S_gamma = chord.half * sum_gamma;
		slope.offset_gamma = sum_offset_gamma * inverse_sum;
		return slope;
	}

	// Adjoint of tau_geo = S(q2, h, rho) scale; writes the adjoints of q2, h and rho; rho and tau_geo take no part.
	__device__ __forceinline__ void short_chord_adjoint(
		const Chord& chord, const float rho, const float dL_dtau_geo, const float scale,
		const float tau_geo, float& dL_dq2, float& dL_dh, float& dL_drho) const
	{
		const ShortSlope slope = short_slope(chord);
		const float dL_dS = dL_dtau_geo * scale;
		dL_dq2 = dL_dS * slope.S[0];
		dL_dh = dL_dS * slope.S[1];
		dL_drho = dL_dS * slope.S[2];
	}

	// Adjoint of the short-segment foot offset; adds the adjoints of q2, h and rho.
	__device__ __forceinline__ void short_foot_offset_adjoint(
		const Chord& chord, const float dL_doffset,
		float& dL_dq2, float& dL_dh, float& dL_drho) const
	{
		const ShortSlope slope = short_slope(chord);
		dL_dq2 = fmaf(dL_doffset, slope.offset[0], dL_dq2);
		dL_dh = fmaf(dL_doffset, slope.offset[1], dL_dh);
		dL_drho = fmaf(dL_doffset, slope.offset[2], dL_drho);
	}

	// dL/dgamma' of a short segment from the adjoints dL_dS and dL_doffset.
	__device__ __forceinline__ float short_exponent_adjoint(
		const Chord& chord, const float dL_dS, const float dL_doffset) const
	{
		const ShortSlope slope = short_slope(chord);
		return fmaf(dL_dS, slope.S_gamma, dL_doffset * slope.offset_gamma);
	}

	// Record of L = c a^gamma' D with a = 1 - 2E, c = sqrt(a / 2) and D = F(v_hi) - F(v_lo).
	__device__ __forceinline__ Chord long_record(
		const float E, const float u0, const float u1) const
	{
		Chord chord;
		chord.u0 = u0;
		chord.u1 = u1;
		chord.lambda = u0 + u1;
		chord.offset = 0.0f;
		chord.a = fmaf(-2.0f, E, 1.0f);
		const bool positive_a = chord.a > 0.0f;
		const float a_safe = positive_a ? chord.a : 1.0f;
		chord.log2_a = betaLog2(a_safe);
		chord.inverse_c = betaRsqrt(0.5f * a_safe);
		chord.c = 0.5f * a_safe * chord.inverse_c;
		chord.v_lo = fminf(fmaxf(-u0 * chord.inverse_c, -1.0f), 1.0f);
		chord.v_hi = fminf(fmaxf(u1 * chord.inverse_c, -1.0f), 1.0f);
		chord.lo = endpoint(BetaExponent::Filtered, fabsf(chord.v_lo));
		chord.hi = endpoint(BetaExponent::Filtered, fabsf(chord.v_hi));
		chord.positive = chord.v_lo >= 0.0f;
		chord.negative = chord.v_hi <= 0.0f;
		chord.D_raw = betaInterval(
		    chord.lo.value, chord.lo.complement, chord.lo.series,
		    chord.hi.value, chord.hi.complement, chord.hi.series,
		    chord.positive, chord.negative);
		chord.live = positive_a && chord.D_raw > 0.0f;
		chord.D = chord.live ? chord.D_raw : 0.0f;
		chord.a_power = betaExp2(gamma_filtered() * chord.log2_a);
		chord.L = 0.0f;
		return chord;
	}

	// Long-segment record of the training tier.
	__device__ __forceinline__ Chord long_chord(
		const float E, const float u0, const float u1) const
	{
		static_assert(FIT == BetaFit::Training,
		              "the exact long chord reads the training tier");
		return long_record(E, u0, u1);
	}

	// Long-segment record of the eval tier for the colour-only render.
	__device__ __forceinline__ Chord long_chord_fast(
		const float E, const float u0, const float u1) const
	{
		static_assert(FIT == BetaFit::Eval,
		              "the fast long chord reads the eval tier");
		return long_record(E, u0, u1);
	}

	// Foot offset M / (lambda L) = c (Psi(v_lo) - Psi(v_hi)) / (2 (gamma' + 1) lambda D); the chord holds u0 and u1.
	__device__ __forceinline__ float long_foot_offset(
		Chord& chord, const float u0, const float u1, const float lambda) const
	{
		chord.lambda = lambda;
		const bool foot_live = long_foot_live(chord);
		const float D_safe = foot_live ? chord.D : 1.0f;
		const float delta = chord.lo.psi - chord.hi.psi;
		chord.offset = foot_live
		    ? chord.c * delta
		      / (2.0f * (gamma_filtered() + 1.0f) * lambda * D_safe)
		    : 0.0f;
		return chord.offset;
	}

	// L(E, u0, u1) of the training tier, zero where the guard holds; the chord holds E.
	__device__ __forceinline__ float long_integral(Chord& chord, const float E) const
	{
		chord.L = chord.live ? chord.c * chord.a_power * chord.D : 0.0f;
		return chord.L;
	}

	// L of the eval tier before the guard; the caller uses zero where long_live is false; the chord holds E.
	__device__ __forceinline__ float long_integral_fast(Chord& chord, const float E) const
	{
		chord.L = chord.c * chord.a_power * chord.D_raw;
		return chord.L;
	}

	// True where L > 0; false also where the window or a is NaN.
	__device__ __forceinline__ bool long_live(const Chord& chord) const
	{
		return chord.live;
	}

	// Foot guard: the foot offset and its slopes need L > 0 and lambda c D >= BETA_FOOT_FLOOR.
	__device__ __forceinline__ bool long_foot_live(
		const Chord& chord) const
	{
		return chord.live
		    && chord.lambda * (chord.c * chord.D) >= BETA_FOOT_FLOOR;
	}

	// Partials of L and of the foot offset of one long segment in u0, u1 and E.
	struct LongSlope
	{
		float k0, k1;
		float L_E;
		float offset_u0, offset_u1, offset_E;
	};

	__device__ __forceinline__ LongSlope long_slope(
		const Chord& chord) const
	{
		LongSlope slope;
		slope.k0 = 0.0f;
		slope.k1 = 0.0f;
		slope.L_E = 0.0f;
		slope.offset_u0 = 0.0f;
		slope.offset_u1 = 0.0f;
		slope.offset_E = 0.0f;
		if (!chord.live)
			return slope;
		const float gamma_value = gamma_filtered();
		const float khat0 = chord.lo.v < 1.0f
		    ? betaExp2(gamma_value * chord.lo.lw) : 0.0f;
		const float khat1 = chord.hi.v < 1.0f
		    ? betaExp2(gamma_value * chord.hi.lw) : 0.0f;
		slope.k0 = chord.a_power * khat0;
		slope.k1 = chord.a_power * khat1;
		const float a_floor = fmaxf(chord.a, BETA_GRADIENT_FLOOR);
		const float order = 2.0f * gamma_value + 1.0f;
		const float u0 = chord.u0;
		const float u1 = chord.u1;
		const float L = chord.c * chord.a_power * chord.D;
		slope.L_E = (fmaf(u0, slope.k0, u1 * slope.k1) - order * L) / a_floor;
		const float L_reduced = chord.c * chord.D;
		const float lambda = chord.lambda;
		const float o_lambda = chord.offset * lambda;
		// Foot guard (long_foot_live): below the floor the inverse and the offset partials are 0.
		const float foot_divisor = lambda * L_reduced;
		const float inverse = foot_divisor >= BETA_FOOT_FLOOR
		    ? 1.0f / foot_divisor : 0.0f;
		slope.offset_u0 = -khat0 * (u0 + o_lambda) * inverse;
		slope.offset_u1 = khat1 * (u1 - o_lambda) * inverse;
		slope.offset_E = (-0.5f * (khat0 - khat1)
		    - o_lambda * (fmaf(u0, khat0, u1 * khat1) - order * L_reduced)
		      / a_floor) * inverse;
		return slope;
	}

	// Adjoint of the foot offset; adjoint is zero on entry; returns dL/dlambda.
	__device__ __forceinline__ float long_foot_offset_adjoint(
		const Chord& chord, const float lambda, const float dL_doffset,
		ChordAdjoint& adjoint) const
	{
		adjoint.offset = long_foot_live(chord) ? dL_doffset : 0.0f;
		return -adjoint.offset * chord.offset / lambda;
	}

	// Adjoint of tau_geo = L scale; adds the L adjoint and returns dL/dE of L and the offset; tau_geo takes no part.
	__device__ __forceinline__ float long_integral_adjoint(
		const Chord& chord, const float dL_dtau_geo, const float scale,
		const float tau_geo, ChordAdjoint& adjoint) const
	{
		if (chord.live)
			adjoint.L += dL_dtau_geo * scale;
		const LongSlope slope = long_slope(chord);
		return fmaf(adjoint.L, slope.L_E, adjoint.offset * slope.offset_E);
	}

	// Adjoints of u0, u1 and their difference from the L and offset adjoints.
	__device__ __forceinline__ void long_axial_adjoint(
		const Chord& chord, const float u0, const float u1,
		const ChordAdjoint& adjoint,
		float& dL_du0, float& dL_du1, float& dL_ddifference) const
	{
		const LongSlope slope = long_slope(chord);
		dL_du0 = fmaf(adjoint.L, slope.k0, adjoint.offset * slope.offset_u0);
		dL_du1 = fmaf(adjoint.L, slope.k1, adjoint.offset * slope.offset_u1);
		dL_ddifference = fmaf(adjoint.L, slope.k0 - slope.k1,
		    adjoint.offset * (slope.offset_u0 - slope.offset_u1));
	}

	// dL/dgamma' of one long segment from the L and offset adjoints.
	__device__ __forceinline__ float long_exponent_adjoint(
		const Chord& chord, const ChordAdjoint& adjoint) const
	{
		if (!chord.live)
			return 0.0f;
		const EndpointSlope lo = endpoint_slope(BetaExponent::Filtered, chord.lo);
		const EndpointSlope hi = endpoint_slope(BetaExponent::Filtered, chord.hi);
		const float D_gamma = betaInterval(
		    lo.value, lo.complement, chord.lo.series,
		    hi.value, hi.complement, chord.hi.series,
		    chord.positive, chord.negative);
		const float gamma_value = gamma_filtered();
		const float L = chord.c * chord.a_power * chord.D;
		const float L_gamma = fmaf(chord.log2_a * BETA_LN2, L,
		                           chord.c * chord.a_power * D_gamma);
		const float o = chord.offset;
		const float inverse_order = 1.0f / (gamma_value + 1.0f);
		const float psi_log = fmaf(chord.lo.psi, chord.lo.lw,
		                           -(chord.hi.psi * chord.hi.lw)) * BETA_LN2;
		// The foot guard: below the floor the two divisions read D = 1 and the selection gives 0.
		const bool foot_live = long_foot_live(chord);
		const float D_safe = foot_live ? chord.D : 1.0f;
		const float offset_gamma = foot_live
		    ? -o * inverse_order
		      + chord.a * psi_log * inverse_order
		        / (4.0f * chord.lambda * chord.c * D_safe)
		      - o * D_gamma / D_safe
		    : 0.0f;
		return fmaf(adjoint.L, L_gamma, adjoint.offset * offset_gamma);
	}
};

// The kernel of the preprocess, the Training and EvalWithAux renders and the backward.
using BetaTraining = BetaKernel<BetaFit::Training>;
// The kernel of the EvalColorOnly render.
using BetaEval = BetaKernel<BetaFit::Eval>;
