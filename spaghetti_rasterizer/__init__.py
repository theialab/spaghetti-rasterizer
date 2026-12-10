#
# The original code is under the following copyright:
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE_GS.md file.
#
# For inquiries contact george.drettakis@inria.fr
#
# The modifications of the code are under the following copyright:
# Copyright 2026 The Spaghetti Splatting Authors
# theialab research group, https://theialab.ca/
# All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact George Shramko, george_shramko@sfu.ca
#


import enum
from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C


# Colour law: PER_SEGMENT reads one colour; PER_VERTEX blends the two vertex colours at t_bar.
class ColorMode(enum.IntEnum):
    PER_SEGMENT = 0
    PER_VERTEX = 1


# Screen kernel of the segments: GAUSSIAN reads no shape; BETA reads the shape parameter b of each segment.
class Kernel(enum.IntEnum):
    GAUSSIAN = 0
    BETA = 1


# Extent of a Beta segment: SUPPORT is the kernel support q2 < 1/2; ALPHA_CUT ends where alpha falls below 1/255.
class BetaExtent(enum.IntEnum):
    SUPPORT = 0
    ALPHA_CUT = 1


# Return SPAGHETTI_ETA of the build: 0 peak integral, 1 unit mass, 2 arc length, 3 3D density peak.
def spaghetti_eta() -> int:
    return int(_C.spaghetti_eta())


# Return (uni, amplitude) of the eval route, [N, 8] and [N, 1].
def fused_point_reference_payload(
        vertices, quaternion, log_scales, filter_variance, opacity_logit,
        peak_alpha):
    if torch.is_grad_enabled():
        raise RuntimeError(
            "fused_point_reference_payload requires torch.no_grad()")
    return _C.fused_point_reference_payload(
        vertices, quaternion, log_scales, filter_variance, opacity_logit,
        float(peak_alpha))


# Return the conservative mask [N] of the segments whose bounding sphere can meet the image.
def fused_point_reference_visibility(
        control_points, log_scales, projection, support_scale,
        width, height, pixel_pad=2.0):
    if torch.is_grad_enabled():
        raise RuntimeError(
            "fused_point_reference_visibility requires torch.no_grad()")
    return _C.fused_point_reference_visibility(
        control_points, log_scales, projection, float(support_scale),
        int(width), int(height), float(pixel_pad))


def _check_visible_svoronoi_tensor(name, tensor, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.requires_grad:
        # The route has no backward, so a gradient tensor would leave the graph silently.
        raise ValueError(f"{name} must not require grad")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on device {device}")


def _check_visible_svoronoi_inputs(points, source_segments, sites, site_colors, log_tau):
    if not points.is_cuda:
        raise ValueError("points must be a CUDA tensor")
    if points.requires_grad:
        raise ValueError("points must not require grad")
    device = points.device
    _check_visible_svoronoi_tensor("source_segments", source_segments, torch.int64, device)
    _check_visible_svoronoi_tensor(
        "svoronoi_sites", sites, torch.float32, device)
    _check_visible_svoronoi_tensor(
        "svoronoi_colors", site_colors, torch.float32, device)
    _check_visible_svoronoi_tensor(
        "svoronoi_log_tau", log_tau, torch.float32, device)

    # An empty source_segments tensor selects the training route in the binding.
    if source_segments.dim() != 1 or source_segments.shape[0] == 0:
        raise ValueError("source_segments must have shape [P] with P > 0")
    if sites.dim() != 3 or tuple(sites.shape[1:]) != (8, 3):
        raise ValueError("svoronoi_sites must have shape [V, 8, 3]")
    if site_colors.shape != sites.shape:
        raise ValueError("svoronoi_colors must have shape [V, 8, 3]")
    if log_tau.dim() != 2 or tuple(log_tau.shape) != (sites.shape[0], 8):
        raise ValueError("svoronoi_log_tau must have shape [V, 8]")
    if sites.shape[0] == 0:
        raise ValueError("svoronoi_sites must contain an entry when P is nonzero")


# Return the shape tensor of the binding: b of each segment for the Beta kernel, an empty tensor for the Gaussian.
def _kernel_shape(kernel, kernel_shape, points):
    if kernel == Kernel.GAUSSIAN:
        if kernel_shape is not None:
            raise ValueError("the Gaussian kernel takes no kernel_shape")
        return torch.empty(0, dtype=torch.float32, device=points.device)
    if kernel_shape is None or kernel_shape.numel() == 0:
        raise ValueError(
            "kernel_shape must hold the shape parameter b of each segment "
            "of the Beta kernel")
    return kernel_shape.reshape(-1)


class _RasterizeSegments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, uni, amplitudes, colors, colors_b, bg,
                raster_settings, record_buckets, kernel_shape):
        # An empty source_segments tensor selects the training route, which reads no SV8 table.
        source_segments = torch.empty(0, dtype=torch.int64, device=points.device)
        no_table = torch.empty(0, dtype=torch.float32, device=points.device)
        color_mode = (ColorMode.PER_SEGMENT if colors_b is None
                      else ColorMode.PER_VERTEX)
        colors_b = no_table if colors_b is None else colors_b
        shape = _kernel_shape(raster_settings.kernel, kernel_shape, points)
        (num_rendered, color, aux, radii, geom_buffer, binning_buffer,
         image_buffer) = _C.rasterize_segments(
            bg, points, uni, amplitudes, colors, colors_b,
            source_segments, no_table, no_table, no_table, int(color_mode),
            raster_settings.viewmatrix, raster_settings.projmatrix,
            raster_settings.campos, raster_settings.image_height,
            raster_settings.image_width, float(raster_settings.w_aa_px),
            int(raster_settings.kernel), int(raster_settings.beta_extent),
            raster_settings.render_aux, record_buckets, shape)

        # Keep relevant tensors for backward.
        ctx.bg = bg
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.color_mode = color_mode
        ctx.kernel_shape_size = None if kernel_shape is None else kernel_shape.shape
        ctx.save_for_backward(
            points, uni, amplitudes, colors, colors_b,
            geom_buffer, binning_buffer, image_buffer, shape)
        ctx.mark_non_differentiable(radii)
        return color, aux, radii

    @staticmethod
    def backward(ctx, grad_color, grad_aux, _grad_radii):
        (points, uni, amplitudes, colors, colors_b, geom_buffer,
         binning_buffer, image_buffer, shape) = ctx.saved_tensors
        raster_settings = ctx.raster_settings
        # grad_shape is dL/db of the Beta kernel; it is empty for the Gaussian kernel.
        (grad_points, grad_uni, grad_amplitudes,
         grad_colors, grad_colors_b,
         grad_shape) = _C.rasterize_segments_backward(
            ctx.bg, points, uni, amplitudes, colors, colors_b,
            int(ctx.color_mode), raster_settings.viewmatrix,
            raster_settings.campos,
            raster_settings.tanfovx, raster_settings.tanfovy,
            grad_color, grad_aux, ctx.num_rendered,
            geom_buffer, binning_buffer, image_buffer,
            int(raster_settings.kernel), shape)

        grad_amplitudes.nan_to_num_(nan=0.0)
        per_vertex = ctx.color_mode == ColorMode.PER_VERTEX
        grad_kernel_shape = (None if ctx.kernel_shape_size is None
                             else grad_shape.reshape(ctx.kernel_shape_size))

        return (
            grad_points.flatten(0),
            grad_uni,
            grad_amplitudes,
            grad_colors,
            grad_colors_b if per_vertex else None,
            None,  # bg (a constant)
            None,  # raster_settings
            None,  # record_buckets (a schedule choice, not an input)
            grad_kernel_shape,
        )


class SpaghettiRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx : float
    tanfovy : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    campos : torch.Tensor
    kernel : Kernel # screen kernel of the segments
    w_aa_px : float = 0.05 # pixel filter B = w_aa_px^2 I in pixel space (1/e width, px)
    render_aux: bool = True # false selects the no-grad RGB-only CUDA specialization
    beta_extent: BetaExtent = BetaExtent.SUPPORT # extent rule of each Beta segment; a Gaussian ends at the alpha cut


class SpaghettiRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    # Rasterize every segment and return (color, aux, radii); kernel_shape holds b of each Beta segment.
    def forward(self, points, uni, amplitudes, colors, bg, colors_b=None,
                kernel_shape=None):
        raster_settings = self.raster_settings
        # Function.forward runs with grad mode off, so the grad mode is read here.
        record_buckets = torch.is_grad_enabled()
        if record_buckets and not raster_settings.render_aux:
            raise RuntimeError(
                "render_aux=False is only supported under torch.no_grad()")
        return _RasterizeSegments.apply(
            points, uni, amplitudes, colors, colors_b, bg, raster_settings,
            record_buckets, kernel_shape)

    # Eval route: rasterize the segments in source_segments with raw SV8 attributes.
    def forward_visible_svoronoi(
            self, points, uni, amplitudes, bg, *, source_segments,
            sites, site_colors, log_tau, midpoint, kernel_shape=None):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "forward_visible_svoronoi requires torch.no_grad()")
        _check_visible_svoronoi_inputs(
            points, source_segments, sites, site_colors, log_tau)

        raster_settings = self.raster_settings
        # The SV8 evaluator writes the colours, and the route records no bucket state.
        no_colors = torch.empty(0, dtype=torch.float32, device=points.device)
        record_buckets = False
        # midpoint: one table entry per segment; else source segment r owns entries 2 r and 2 r + 1.
        color_mode = (ColorMode.PER_SEGMENT if midpoint
                      else ColorMode.PER_VERTEX)
        (_num_rendered, color, aux, radii, _geom_buffer, _binning_buffer,
         _image_buffer) = _C.rasterize_segments(
            bg, points, uni, amplitudes, no_colors, no_colors,
            source_segments, sites, site_colors, log_tau, int(color_mode),
            raster_settings.viewmatrix, raster_settings.projmatrix,
            raster_settings.campos, raster_settings.image_height,
            raster_settings.image_width, float(raster_settings.w_aa_px),
            int(raster_settings.kernel), int(raster_settings.beta_extent),
            raster_settings.render_aux, record_buckets,
            _kernel_shape(raster_settings.kernel, kernel_shape, points))
        return color, aux, radii
