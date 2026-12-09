<h1 align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/fzimmermann89/mr2/refs/heads/main/docs/source/_static/logo_white.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/fzimmermann89/mr2/refs/heads/main/docs/source/_static/logo.svg">
  <img src="https://raw.githubusercontent.com/fzimmermann89/mr2/refs/heads/main/docs/source/_static/logo.svg" alt="MRtwo logo" width="50%">
</picture>

</h1><br>

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)](https://pypi.org/project/mrtwo/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Coverage Badge](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/fzimmermann89/f688ae5c6e8daec44ac7f8fc4067e93f/raw/coverage.json)](https://github.com/fzimmermann89/mr2/actions?query=workflow%3A%22%22Report+PyTest%22%22)
[![DOI](https://img.shields.io/badge/DOI-10.1002%2Fnbm.70405-blue)](https://doi.org/10.1002/nbm.70405)
[![FAIR checklist badge](https://fairsoftwarechecklist.net/badge.svg)](https://fairsoftwarechecklist.net/v0.2?f=31&a=32113&i=21322&r=133)

MRtwo (`mr2`) is a PyTorch-based Python package for MR image reconstruction and processing. Data containers, physics operators, optimizers, and neural networks share a single interface.

[Documentation](https://fzimmermann89.github.io/mr2/) · [Source](https://github.com/fzimmermann89/mr2) · [Issues](https://github.com/fzimmermann89/mr2/issues) · [Try in Colab](https://colab.research.google.com/github/fzimmermann89/mr2)

[![Overview of the MRtwo features](https://raw.githubusercontent.com/fzimmermann89/mr2/refs/heads/main/docs/source/_static/overview.svg)](https://fzimmermann89.github.io/mr2/#overview)

Each entry in the [docs version](https://fzimmermann89.github.io/mr2/#overview) links to its documentation.

## Quickstart

```python
import mr2

# Stored trajectory coordinates must use encoding-matrix units.
trajectory = mr2.data.traj_calculators.KTrajectoryIsmrmrd()
kdata = mr2.data.KData.from_file('acquisition.h5', trajectory)
recon = mr2.algorithms.reconstruction.DirectReconstruction(kdata)
img = recon(kdata)  # IData: complex image tensor and image header
```

The [first reconstruction guide](https://fzimmermann89.github.io/mr2/user_guide.html)
includes the download and plotting steps. Continue with
[data containers](https://fzimmermann89.github.io/mr2/data.html),
[operators](https://fzimmermann89.github.io/mr2/operators.html), or the
[grouped examples](https://fzimmermann89.github.io/mr2/examples.html).
The website follows `main`; APIs added since the latest PyPI release need a
[development install](https://fzimmermann89.github.io/mr2/user_guide.html#installation).

## Installation

Install from PyPI (`pip install mrtwo`, import as `mr2`) or for development (`pip install -e ".[dev]"`).

Requires PyTorch 2.3.1 or newer (CI validates PyTorch 2.3.1 as minimum and 2.13.0 as recommended CPU builds). Notebook-capable Docker image (Python 3.13, PyTorch 2.13): `docker pull ghcr.io/fzimmermann89/mr2_py313:latest`.

## What is new compared to MRpro

MRtwo is a faster-moving continuation of [MRpro](https://github.com/PTB-MR/mrpro). Some features will eventually be backported to MRpro, all new MRpro features are included in MRtwo, and replacing `mrpro` with `mr2` works in most code. Additions not in MRpro:

- Neural network building blocks, [architectures](https://fzimmermann89.github.io/mr2/_autosummary/mr2.nn.nets.html) (UNet, SwinIR, Restormer, Uformer, DiT, VAE, ConvDecoder, SNRAware), [attention](https://fzimmermann89.github.io/mr2/_autosummary/mr2.nn.attention.html), and [data-consistency layers](https://fzimmermann89.github.io/mr2/_autosummary/mr2.nn.data_consistency.html) in [`mr2.nn`](https://fzimmermann89.github.io/mr2/_autosummary/mr2.nn.html)
- [GRAPPA](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.reconstruction.GrappaReconstruction.html), [plug-and-play ADMM](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.reconstruction.PlugAndPlayReconstruction.html), and [ConvDecoder](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.reconstruction.ConvDecoderReconstruction.html) reconstructions
- [ESPIRiT](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.csm.espirit.html) coil sensitivities, [ROVir](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.rovir.html) coil compression, [partial Fourier](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.partial_fourier.html) (POCS, homodyne), [RING](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.Ring.html) radial gradient delay correction, and [Pipe DCF](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.dcf.dcf_pipe.html)
- Affine, B-spline deformable, and correlation-based [image registration](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.image_registration.html)
- [Bloch–McConnell simulation](https://fzimmermann89.github.io/mr2/_autosummary/mr2.operators.models.BMC.html), [SMS encoding](https://fzimmermann89.github.io/mr2/_autosummary/mr2.operators.MultiBandOp.html), [differentiable dictionary matching](https://fzimmermann89.github.io/mr2/_autosummary/mr2.operators.DifferentiableDictionaryMatchOp.html), and [ADMM](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.optimizers.admm_linear.html) / [BiCG](https://fzimmermann89.github.io/mr2/_autosummary/mr2.algorithms.optimizers.bicg.html) optimizers
- Pure-Python [BART I/O](https://fzimmermann89.github.io/mr2/_autosummary/mr2.data.bart.html) (`.cfl`/`.hdr`, `.ra`) without a BART installation
- [A4IM low-field datasets](https://fzimmermann89.github.io/mr2/_autosummary/mr2.phantoms.a4im_lowfield.html) and generic [ISMRMRD dataset](https://fzimmermann89.github.io/mr2/_autosummary/mr2.phantoms.IsmrmrdDataset.html) loading

## Citation

MRtwo is a continuation of MRpro. If you use MRtwo, please cite the MRpro framework paper:

F. F. Zimmermann, P. Schuenke, C. S. Aigner, B. A. Bernhardt, M. Guastini, J. Hammacher,
H. Herthum, N. Jaitner, A. Kofler, L. Lunin, S. Martin, C. Redshaw Kranich, J. Schattenfroh,
D. Schote, Y. Wu, and C. Kolbitsch (2026).
**MRpro: Open Framework for Model-Based, Learned, and Quantitative MR Imaging—Application to Low-Field MRI.**
*NMR in Biomedicine*, 39(11), e70405. Zimmermann and Schuenke contributed equally.
[doi:10.1002/nbm.70405](https://doi.org/10.1002/nbm.70405)
