<div align="center">

# 🍝 Spaghetti Splatting Rasterizer

**CUDA rasterizer of Spaghetti Splatting · Gaussian and Beta kernel**

[![arXiv](https://img.shields.io/badge/arXiv-2611.12716-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.12716)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg?logo=githubpages&logoColor=white)](https://spaghetti-splatting.github.io/)
[![Gaussian kernel](https://img.shields.io/badge/Code-Gaussian%20kernel-1F6F4A.svg?logo=github&logoColor=white)](https://github.com/theialab/spaghetti-splatting)
[![Beta kernel](https://img.shields.io/badge/Code-Beta%20kernel-6E40C9.svg?logo=github&logoColor=white)](https://github.com/theialab/spaghetti-splatting-beta)

</div>

This repository holds the differentiable CUDA rasterizer of **Spaghetti Splatting**.
It renders polylines of line segments, each convolved with a Gaussian or a Beta kernel, and it computes the gradients of the rendered image.

The [Gaussian kernel](https://github.com/theialab/spaghetti-splatting) and the [Beta kernel](https://github.com/theialab/spaghetti-splatting-beta) repositories use this repository as the git submodule `submodules/spaghetti-rasterizer`.
Install it through one of these repositories.

## 🔧 Installation

In the environment of the Gaussian or the Beta repository, build and install the Python package `spaghetti_rasterizer`:

```bash
pip install --no-build-isolation .
```

## 🙏 Acknowledgements

The rasterizer started from the code of [Triangle Splatting](https://github.com/trianglesplatting/triangle-splatting).
The rasterizer comes from [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting).
The rasterizer uses [GLM](https://github.com/g-truc/glm).
We thank the authors of these projects for their code.

## 📖 Citation

```bibtex
@article{shramko2026spaghetti,
  title={Spaghetti Splatting: Differentiating Curvilinear Dirac Masses via Convolution},
  author={Shramko, George and Govindarajan, Shrisudhan and Lam, Rudy and Xie, Yizheng and Rebain, Daniel and Lindell, David B. and Tagliasacchi, Andrea},
  journal={arXiv preprint arXiv:2611.12716},
  year={2026}
}
```

## 📜 License

Our code is under the Apache License 2.0 ([LICENSE.md](LICENSE.md)).
The parts that come from 3D Gaussian Splatting keep the Gaussian-Splatting License ([LICENSE_GS.md](LICENSE_GS.md)), which allows non-commercial use only.
