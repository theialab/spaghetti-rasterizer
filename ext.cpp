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

#include <torch/extension.h>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/svoronoi_eval.h"
#include "cuda_rasterizer/symmetric_congruence.h"
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_segments", &RasterizeSegmentsCUDA);
  m.def("rasterize_segments_backward", &RasterizeSegmentsBackwardCUDA);
  m.def("compute_relocation", &ComputeRelocationCUDA);
  m.def("svoronoi_reference_eval_forward",
        &evalSVoronoiReferenceForwardCUDA);
  m.def("svoronoi_reference_eval_backward",
        &evalSVoronoiReferenceBackwardCUDA);
  m.def("fused_point_reference_payload",
        &fusedPointReferencePayloadCUDA);
  m.def("fused_point_reference_visibility",
        &fusedPointReferenceVisibilityCUDA);
  // Build value of SPAGHETTI_ETA (config.h).
  m.def("spaghetti_eta", [] { return static_cast<int64_t>(SPAGHETTI_ETA); });
}
