# User guide

Every calculation follows the same steps:

1. Create the solver for a grid.
2. Set the fluid and the geometry.
3. Set the thermodynamic state.
4. Provide an initial profile.
5. Minimize.
6. Post-process: Ω, N, stress.

The snippets below use the HCTYK parameters. Complete, tested scripts are in
[`examples/`](https://github.com/elvissoares/PyDFTsalr/tree/main/examples).

```python
import numpy as np
import torch
from pydftsalr.dft3d import dft3d
from pydftsalr.stress import stress_tensor, stress_diagonal
from pydftsalr.structures import pattern_cell, pattern_g0, Ngridpattern

Kyk, Zyk = [-1.0, 7/19], [1.0, 0.5]   # Yukawa amplitudes (units of eps) and inverse ranges
```

The device is chosen when the module is imported: CUDA if available, otherwise CPU. To force
the CPU, run with `CUDA_VISIBLE_DEVICES=""`.

## 1. Homogeneous fluid

```python
grid = (16, 16, 16)
d = dft3d(grid)
d.Set_FluidProperties(Kyk, Zyk, sigma=1.0)
d.Set_Geometry([10.0, 10.0, 10.0])        # box lengths L_x, L_y, L_z
d.Set_Temperature(0.9)                     # kT = k_B T / eps
d.Set_BulkDensity(0.2)                     # sets d.rhob and d.mu of the homogeneous fluid
d.Set_External_Potential(np.zeros(grid))   # ALWAYS call it: it also creates the mask
d.Set_InitialCondition()                   # rho = rhob inside the mask
d.Calculate_Equilibrium()

P = -d.Omega.item() / d.Vol
sigma, Omega = stress_tensor(d.rho, d.H, d.sigma, d.Kyk, d.Zyk, d.kT, float(d.mu))
# sigma = -P * identity (to float32 precision)
```

## 2. A microphase in the grand-canonical ensemble

Fix μ by assigning `d.mu` directly, in **energy units**. Then write a periodic initial profile
into `d.rho`.

```python
kT, bmu, d0 = 0.4, 0.794, 9.72          # d0: lamellar period (sigma)
grid = Ngridpattern('lamelar')          # suggested grid (16, 16, 128)
L = pattern_cell(d0, 'lamelar')         # box lengths of the unit cell

d = dft3d(grid)
d.Set_FluidProperties(Kyk, Zyk)
d.Set_Geometry(L)
d.Set_Temperature(kT)
d.Set_External_Potential(np.zeros(grid))
d.mu = bmu * kT

X, Y, Z = (torch.as_tensor(a, dtype=torch.float32, device=d.rho.device) for a in (d.X, d.Y, d.Z))
g0 = pattern_g0(d0, X, Y, Z, 'lamelar')     # symmetry-adapted modulation
d.rho[:] = 0.30 + 0.15 * g0                 # B + A*g0, must be POSITIVE everywhere
d.Calculate_Equilibrium(method='anderson')  # ABC-FIRE warm-up, then Anderson

omega = d.Omega.item() / d.Vol               # grand potential density
rho_mean = d.rho.mean().item()
```

Rules for initial profiles:

- **The profile must be positive.** Use ρ₀ = B + A·g₀ with B > A·max|g₀|, or
  ρ₀ = ρ_t e^{a g}/⟨e^{a g}⟩. A negative value gives NaN immediately.
- **Inverted phases** (inverted-HEX, inverted-BCC, …) use the same g₀ with the opposite sign
  of A.
- **Choosing the period near the λ line.** Cells whose first reciprocal shell lies far from k_c
  relax to the homogeneous fluid. Take L so that the first star satisfies |**G**₁| ≈ k_c:
  LAM d = 2π/k_c; HEX nearest-neighbour distance 4π/(√3 k_c); BCC nearest-neighbour distance
  π√6/k_c.
- **Do not start pure Anderson from a cosine guess.** Anderson looks for a zero of the residual,
  not a minimum of Ω, and from a crude guess it can land on the homogeneous fluid. Use
  `method='anderson'` without `warm_start` (it runs an ABC-FIRE warm-up first), or plain
  ABC-FIRE.

### Continuation

To move along μ or the cell size, reuse the converged profile and skip the warm-up:

```python
rho_prev = d.rho.clone()
d2 = dft3d(grid); ...; d2.Set_Geometry(L_new); d2.mu = new_mu
d2.rho[:] = rho_prev                      # same grid: the fractional profile carries over
d2.Calculate_Equilibrium(method='anderson', warm_start=True)
```

This is typically 2.5 to 5 times faster than ABC-FIRE. If the grid changes, resample the
profile by Fourier interpolation first.

## 3. Canonical ensemble (fixed N)

Set `d.rhob` (N = ρ_b V) and call `Calculate_Canonical_Equilibrium`. On return, `d.mu` holds
the Lagrange multiplier μ_L.

```python
d.rhob = N / d.Vol
d.rho[:] = rho_guess
d.Calculate_Canonical_Equilibrium(method='anderson', warm_start=True)
mu_L = float(d.mu)
F_over_V = d.F.item() / d.Vol      # compare canonical states with F/V, not Omega/V
```

Two notes:

- **Compare canonical states with F/V.** Ω = F − μ_L N inherits the error of μ_L.
- **The two ensembles describe the same state.** At the same mean density, the canonical and
  grand-canonical profiles, stresses and μ agree to ~10⁻⁶. The canonical solver also lets you
  follow a branch in ρ̄ where the grand-canonical one jumps, for example inside the λ line or
  near its top.

## 4. Stress tensor

```python
sig, Omega = stress_tensor(d.rho, d.H, d.sigma, d.Kyk, d.Zyk, d.kT, float(d.mu))  # (3,3), full
sdiag, Omega = stress_diagonal(d.rho, d.Lgrid, d.sigma, d.Kyk, d.Zyk, d.kT, float(d.mu))  # orthorhombic
```

The stress is recomputed in float64 on the same device, which adds roughly twice the memory of
one evaluation of Ω. For a canonical solution, pass μ_L.

**Cell relaxation.** At fixed μ, the equilibrium cell satisfies σ_ii = Ω/V for each
independent length. For LAM:

```python
def mismatch(d_period):
    ...                                  # solve at L = pattern_cell(d_period, 'lamelar')
    s, _ = stress_diagonal(d.rho, L, 1.0, Kyk, Zyk, kT, d.mu)
    return s[2] - d.Omega.item() / d.Vol
# secant iterations on mismatch(d) = 0; stop at |mismatch| ~ 5e-7 (float32 floor)
```

See [`examples/02_lamellar_grand_canonical.ipynb`](https://github.com/elvissoares/PyDFTsalr/blob/main/examples/02_lamellar_grand_canonical.ipynb). For
anisotropic cells, use one equation per independent direction. For HCP these are the
directions (x, y) and z, which relaxes c/a; solve them jointly with a Broyden update.

## 5. Elastic constants

For each strain component J, apply ε = ±h (h ~ 10⁻³) to the cell, relax the profile at fixed μ
(for C^μ) or at fixed N (for C^N), and differentiate σ numerically:

```python
H_strained = H0 @ (np.eye(3) + eps * E_J).T     # rows of H are the cell vectors
d.Set_Geometry(None, cell=H_strained)           # Lgrid is ignored when cell is given
```

Two notes on strains:

- **Normal strains** of an orthorhombic cell only rescale `Lgrid`.
- **Shear strains** need `cell=` (triclinic). For cubic phases, C44 can also be obtained
  without a triclinic cell, from the cell rotated to [110], [1̄10], [001].

Useful consistency checks:

- C^N − C^μ = (V/χ) s sᵀ.
- V s_J = −(∂N/∂ε_J)_μ.
- Shear constants are equal in the two ensembles.

**Pitfall.** `pattern_cell(d, 'lamelar')` returns `[d, d, d]`. Rescaling `d` is therefore an
**isotropic** strain, which measures C31 + C32 + C33 rather than C33. Strain `Lz` alone
instead. See [`examples/03_lamellar_elastic_constants.ipynb`](https://github.com/elvissoares/PyDFTsalr/blob/main/examples/03_lamellar_elastic_constants.ipynb).

## 6. Dynamics (DDFT)

```python
d.Set_Diffusion(D=1.0)
d.Set_Dynamics(dt=1e-4)          # time step in units of sigma^2/D
d.Calculate_TimeStep(0.0, 1.0)   # integrate from t = 0 to t = 1
```

The DDFT step uses only the intrinsic part c⁽¹⁾ of the functional; the external potential is
not included in the dynamics.

## 7. Phase coexistence (outline)

Along a branch at fixed T, the grand potential density ω = Ω₀/V₀ (at the relaxed cell)
satisfies dω/dμ = −ρ̄. Two phases coexist where ω_a(μ) = ω_b(μ). Newton's method gives

μ ← μ + (ω_b − ω_a)/(ρ̄_b − ρ̄_a).

The discretization error of ω scales as Δ² (Δ is the grid spacing) and can exceed the
differences between competing morphologies. Extrapolate each phase separately from two grids,
using its own Δ, before the final Newton step.
