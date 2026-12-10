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

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // RGB
#ifndef BLOCK_X
#define BLOCK_X 16
#endif
#ifndef BLOCK_Y
#define BLOCK_Y 16
#endif

// uni holds quaternion (w, x, y, z) [0:4], 1/e scales [4:7] and 3D filter variance [7].
#define UNI_CHANNELS 8

// dL_dscreen holds c_f[3], c_3[3], A2[2], e[2], Q0, lambda_int^2, ratio_sum, ratio_difference.
// For SPAGHETTI_ETA >= 2, the slot of lambda_int^2 holds kappa0^2.
#define UNI_SCREEN_ADJOINTS 14

// dL_dshape_screen holds dL/dgamma' and dL/dgamma of each primitive of a kernel with a shape parameter.
#define UNI_SHAPE_ADJOINTS 2

// The positive-depth plane of the centerline clip, w = UNI_CLIP_W_MIN.
#define UNI_CLIP_W_MIN 1e-3f

// SPAGHETTI_ETA (setup.py) selects eta of both kernels: eta(kappa) of the screen kernel, 1, c / kappa0
// (c = sqrt(pi) or c_beta) or eta(kappa0), with kappa0 = |B - A| / s_0 of the unclipped 3D segment.
#define SPAGHETTI_ETA_PEAK_INTEGRAL 0
#define SPAGHETTI_ETA_UNIT_MASS 1
#define SPAGHETTI_ETA_ARC_LENGTH 2
#define SPAGHETTI_ETA_3D_DENSITY_PEAK 3
#ifndef SPAGHETTI_ETA
#define SPAGHETTI_ETA SPAGHETTI_ETA_PEAK_INTEGRAL
#endif

#include "render_mode.h"

#endif
