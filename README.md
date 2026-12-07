# PyDFTsalr

[![PyPI](https://img.shields.io/pypi/v/pydftsalr)](https://pypi.org/project/pydftsalr/)
[![Documentation](https://readthedocs.org/projects/pydftsalr/badge/?version=latest)](https://pydftsalr.readthedocs.io/en/latest/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

A Python library for classical density functional theory (cDFT) of fluids with short-range
attraction and long-range repulsion (SALR) in three-dimensional periodic cells. It computes
equilibrium microphases (cluster crystals, cylinders, gyroid, lamellae and their inverted
counterparts), their thermodynamics, their stress tensor and their elastic constants.
Computations use PyTorch and FFTs, on CPU or on a CUDA GPU.

## Features

- **Functional:** fundamental measure theory (White Bear mark I, tensor form n₂³(1−ξ)³) for the
  hard-sphere core, plus a mean-field sum of Yukawa terms for attraction and repulsion
  (e.g. the hard-core two-Yukawa, HCTYK, model).
- **Ensembles:** grand canonical (fixed μ) and canonical (fixed N, with μ returned as the
  Lagrange multiplier).
- **Solvers:** ABC-FIRE, Anderson acceleration (float64 history, warm start for continuation),
  and Picard. Stalled or NaN iterations return the best profile.
- **Cells:** orthorhombic or triclinic periodic cells.
- **Stress tensor** σ = (1/V)(∂Ω/∂H)ᵀH by a Hellmann–Feynman identity and automatic
  differentiation. Applications:
  - relaxation of the unit cell (σ_ii = Ω/V);
  - full elastic tensors at fixed μ and at fixed N.
- **Structures:** unit cells and initial modulations for LAM, HEX, IA3D, SC, BCC, FCC, HCP and the
  Frank–Kasper phases A15, σ, C14, C15.
- **Bulk correlations:** direct correlation functions and S(k) for linear stability (the λ line).
- **Dynamics:** DDFT with a pseudo-spectral exponential integrator.

## Installation

Requirements: Python ≥ 3.9, [NumPy](https://numpy.org), [SciPy](https://scipy.org) and
[PyTorch](https://pytorch.org). For GPU runs, install the CUDA build of PyTorch first
(see https://pytorch.org/get-started/locally/).

```Shell
pip install pydftsalr
```

Development version:

```Shell
git clone https://github.com/elvissoares/PyDFTsalr
cd PyDFTsalr
pip install -e .
```

## Quick start

```python
import numpy as np
from pydftsalr.dft3d import dft3d
from pydftsalr.stress import stress_tensor

grid = (16, 16, 16)
d = dft3d(grid)
d.Set_FluidProperties([-1.0, 7/19], [1.0, 0.5], sigma=1.0)   # HCTYK: K (units of eps), Z (1/sigma)
d.Set_Geometry([10.0, 10.0, 10.0])
d.Set_Temperature(0.9)                       # kT = k_B T / eps
d.Set_BulkDensity(0.2)                       # sets d.rhob and d.mu
d.Set_External_Potential(np.zeros(grid))     # always call it (creates the mask)
d.Set_InitialCondition()
d.Calculate_Equilibrium()

print('P =', -d.Omega.item() / d.Vol)
sigma, Omega = stress_tensor(d.rho, d.H, d.sigma, d.Kyk, d.Zyk, d.kT, float(d.mu))
print(sigma)                                 # = -P * identity for a fluid
```

For a microphase, assign the chemical potential directly (`d.mu = beta_mu * kT`, in energy
units) and write a positive periodic initial profile into `d.rho`. See the
[user guide](https://pydftsalr.readthedocs.io/en/latest/user-guide/) and the [examples](https://github.com/elvissoares/PyDFTsalr/tree/main/examples).

## Documentation

- [Overview, units and conventions](https://pydftsalr.readthedocs.io/en/latest/)
- [Theory](https://pydftsalr.readthedocs.io/en/latest/theory/): functional, λ line, stress tensor, elasticity at fixed μ and fixed N
- [User guide](https://pydftsalr.readthedocs.io/en/latest/user-guide/): fluid, microphases, canonical ensemble, stress, cell relaxation, elastic constants, DDFT
- [Numerics](https://pydftsalr.readthedocs.io/en/latest/numerics/): solvers, tolerances and the float32 noise floor, grids, memory, pitfalls
- [API reference](https://pydftsalr.readthedocs.io/en/latest/api/)

## Examples

| Script | Content |
|---|---|
| [`examples/01_lambda_line.ipynb`](https://github.com/elvissoares/PyDFTsalr/blob/main/examples/01_lambda_line.ipynb) | λ line and k_c of the HCTYK fluid |
| [`examples/02_lamellar_grand_canonical.ipynb`](https://github.com/elvissoares/PyDFTsalr/blob/main/examples/02_lamellar_grand_canonical.ipynb) | Lamellar phase at fixed μ, stress, period relaxation |
| [`examples/03_lamellar_elastic_constants.ipynb`](https://github.com/elvissoares/PyDFTsalr/blob/main/examples/03_lamellar_elastic_constants.ipynb) | C33 of the lamellar phase at fixed μ and at fixed N |

## Notes on precision

Grid arrays are float32. The residual has a noise floor of rms(ρF) ≈ 10⁻⁷, so tolerances below
the defaults (`atol=1e-6`, `rtol=1e-5`) do not converge. The discretization error of Ω/V
decreases as Δ². It can exceed free-energy differences between competing microphases, so
extrapolate to Δ → 0 when locating phase boundaries. See [Numerics](https://pydftsalr.readthedocs.io/en/latest/numerics/).

## License

GNU General Public License v3.0 (see [LICENSE](https://github.com/elvissoares/PyDFTsalr/blob/main/LICENSE)).

## Contact

Elvis do A. Soares — elvis@peq.coppe.ufrj.br

Programa de Engenharia Química, PEQ/COPPE, Universidade Federal do Rio de Janeiro
