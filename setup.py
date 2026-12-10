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

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension, CUDA_HOME
import os
os.path.dirname(os.path.abspath(__file__))


def positive_int_env(name):
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return parsed


nvcc_args = [
    "-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/"),
    "--use_fast_math",
]
cxx_args = []
if os.environ.get("SPAGHETTI_LINEINFO") == "1":
    nvcc_args.append("-lineinfo")
for env_name, macro_name in (
    ("SPAGHETTI_BLOCK_X", "BLOCK_X"),
    ("SPAGHETTI_BLOCK_Y", "BLOCK_Y"),
):
    value = positive_int_env(env_name)
    if value is not None:
        nvcc_args.append(f"-D{macro_name}={value}")

max_registers = positive_int_env("SPAGHETTI_MAX_REGISTERS")
if max_registers is not None:
    nvcc_args.append(f"--maxrregcount={max_registers}")

# SPAGHETTI_ETA selects eta of both kernels (config.h); ext.cpp also reads it.
eta = os.environ.get("SPAGHETTI_ETA")
if eta is not None:
    if eta not in ("0", "1", "2", "3"):
        raise ValueError(f"SPAGHETTI_ETA must be 0, 1, 2 or 3, got {eta!r}")
    nvcc_args.append(f"-DSPAGHETTI_ETA={eta}")
    cxx_args.append(f"-DSPAGHETTI_ETA={eta}")

# Add the CUDA folders under targets/<arch>, where conda-forge CUDA 12 on Linux keeps its headers and libraries
include_dirs = []
library_dirs = []
for target in ("targets/x86_64-linux", "targets/sbsa-linux"):
    if CUDA_HOME and os.path.exists(os.path.join(CUDA_HOME, target, "include", "cuda_runtime.h")):
        include_dirs.append(os.path.join(CUDA_HOME, target, "include"))
        library_dirs.append(os.path.join(CUDA_HOME, target, "lib"))

setup(
    name="spaghetti_rasterizer",
    packages=['spaghetti_rasterizer'],
    ext_modules=[
        CUDAExtension(
            name="spaghetti_rasterizer._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "cuda_rasterizer/svoronoi_eval.cu",
            "cuda_rasterizer/symmetric_congruence.cu",
            "cuda_rasterizer/utils.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            extra_compile_args={"nvcc": nvcc_args, "cxx": cxx_args})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
