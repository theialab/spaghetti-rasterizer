#pragma once

// Render mode of one launch; EvalColorOnly takes the fast axial integral of the kernel.
enum class RenderMode { EvalColorOnly, EvalWithAux, Training };

// The launch writes the depth and the alpha channels.
constexpr bool renders_aux(const RenderMode mode)
{
	return mode != RenderMode::EvalColorOnly;
}

// The launch writes the records of the bucket backward.
constexpr bool records_buckets(const RenderMode mode)
{
	return mode == RenderMode::Training;
}

// PerVertex blends the two vertex colours at the foot t_bar; values match the Python ColorMode.
enum class ColorMode { PerSegment = 0, PerVertex = 1 };

// The render forms the foot t_bar for the per-vertex colour blend and the auxiliary depth.
constexpr bool forms_foot(const RenderMode mode, const ColorMode color)
{
	return color == ColorMode::PerVertex || renders_aux(mode);
}

// Extent of a primitive: the kernel support q2 < 1/2, or the alpha cut at 1/255; values match the Python BetaExtent.
enum class BetaExtent { Support = 0, AlphaCut = 1 };

// Screen kernel of one render, GaussianKernel or BetaKernel; values match the Python Kernel.
enum class KernelType { Gaussian = 0, Beta = 1 };
