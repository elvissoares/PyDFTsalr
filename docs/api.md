# API reference

```python
import pydftsalr                      # imports dft3d, stress, structures
from pydftsalr.dft3d import dft3d
from pydftsalr import stress, structures, dcf, aux
```

`pydftsalr.dft3d` picks `device = cuda` if available, otherwise `cpu`, at import time. All grid
arrays are float32 (complex64 in Fourier space) on that device.

---

## `pydftsalr.dft3d.dft3d`

The cDFT solver for one periodic cell.

### Construction and setup

| Method | Description |
|---|---|
| `dft3d(gridsize)` | `gridsize = (N1, N2, N3)`. Allocates `rho`. |
| `Set_FluidProperties(K, Z, sigma=1.0)` | Yukawa amplitudes `K` (energy) and inverse ranges `Z` (1/σ). u(r) = Σ_i K_i e^{−Z_i(r/σ−1)}/(r/σ) for r ≥ σ, and Σ_i K_i inside the core. |
| `Set_Geometry(Lgrid, cell=None)` | Orthorhombic box `Lgrid = (Lx, Ly, Lz)`, or a triclinic cell `cell` (3×3, **rows** are the cell vectors; `Lgrid` is then ignored and set to the row norms). Builds the grid, the wave vectors k = 2πH⁻¹m, the FMT weights and the Yukawa kernel. Call it after `Set_FluidProperties`. |
| `Set_Temperature(kT)` | Sets `kT` and `beta`. |
| `Set_BulkDensity(rhob)` | Sets `rhob` and computes the homogeneous chemical potential into `mu`, `muid`, `muhs`, `muatt`. |
| `Set_External_Potential(Vext)` | Array of the grid shape. Values ≥ 16128 are treated as walls; this method also creates `mask`. **Always call it**, with zeros for bulk calculations. |
| `Set_InitialCondition()` | Uniform profile `rho = rhob` inside the mask. For microphases, write `d.rho[:] = ...` instead. |
| `Set_Diffusion(D=1.0)` | Diffusion coefficient for DDFT. |

### Equilibrium

`Calculate_Equilibrium(alpha0=0.25, dt=0.1, atol=1e-6, rtol=1e-5, max_iter=9999, method='abc-fire', logoutput=False, m=5, mix=0.02, warm_start=False, Nstall=1000)`

Grand-canonical minimization at fixed `d.mu` (energy units).

| Argument | Meaning |
|---|---|
| `method` | `'abc-fire'`, `'anderson'` or `'picard'` (see [Numerics](numerics.md)) |
| `atol`, `rtol` | Convergence when rms[ρF/(atol + rtol·ρ)] < 1 |
| `alpha0`, `dt` | ABC-FIRE parameters (`dt=0.02` for HEX) |
| `m`, `mix` | Anderson history size and mixing |
| `warm_start` | Anderson without the ABC-FIRE warm-up |
| `Nstall` | Stop and return the best profile after `Nstall` iterations without progress |
| `logoutput` | Print the iteration history and a summary |

`Calculate_Canonical_Equilibrium(...)` takes the same arguments. It minimizes F at fixed
N = `rhob*Vol`: ρ is renormalized at every step, and `d.mu` is the Lagrange multiplier
μ_L = ⟨kT(ln ρ − c⁽¹⁾)⟩_ρ. `d.mu` is not required on input.

### Attributes after a solve

| Attribute | Content |
|---|---|
| `rho` | Density profile (torch, grid shape) |
| `Omega`, `F`, `Fid`, `Fexc`, `Fhs`, `Ftyk` | Grand potential and free-energy parts (0-d tensors, energy units, whole cell) |
| `mu` | Chemical potential (input in GC; Lagrange multiplier in the canonical solver) |
| `Nabs` | Number of particles ∫ρ dV |
| `Niter` | Iterations used |
| `c1`, `c1hs`, `c1att` | One-body direct correlation functions |
| `n0, n1, n2, n3, n1vec, n2vec` | FMT weighted densities |
| `X, Y, Z` (numpy) and `x, y, z` | Cartesian grid coordinates |
| `H`, `Lgrid`, `Vol`, `dV`, `delta`, `Ngrid` | Cell matrix, edge lengths, volume, volume per point, spacing, grid shape |
| `K` (torch, 3×grid), `Knorm` (numpy) | Wave vectors and their norms |

### Lower-level methods

| Method | Description |
|---|---|
| `Update_System()` | FFT of ρ, weighted densities, c⁽¹⁾ and Ω for the current `rho` and `mu` |
| `Calculate_weighted_densities()`, `Calculate_c1()`, `Calculate_Free_energy()`, `Calculate_Omega()` | Individual steps of `Update_System` |
| `Calculate_mu()` | Homogeneous μ at `rhob` (White Bear I / Carnahan–Starling + mean field) |

### Dynamics

| Method | Description |
|---|---|
| `Set_Dynamics(dt=1e-4)` | Step h = dt σ²/D. Prepares the exponential integrator and the 2/3 dealiasing |
| `Calculate_TimeStep(ti, tf)` | Advances ρ from `ti` to `tf` (int((tf − ti)/h) steps), then calls `Update_System()`. `Vext` is not included in the dynamics |

### Information printers

`GetSystemInformation()`, `GetFluidInformation()`, `GetFluidTemperatureInformation()` and
`GetFluidDensityInformation()` print a summary. Their unit labels are legacy.

---

## `pydftsalr.stress`

Stress tensor by Hellmann–Feynman and automatic differentiation (see
[Theory](theory.md#stress-tensor)). The functions re-evaluate Ω from scratch in `dtype`
(float64 by default) on the device of `rho`, with the same functional and filter as `dft3d`.
They are valid at equilibrium.

| Function | Returns |
|---|---|
| `stress_tensor(rho, H, sigma, Kyk, Zyk, kT, mu, dtype=torch.float64)` | `(sigma, Omega)`. `sigma` is the full 3×3 stress (numpy) for the cell `H` (rows = cell vectors) |
| `stress_diagonal(rho, L, sigma, Kyk, Zyk, kT, mu, dtype=torch.float64)` | `((s_xx, s_yy, s_zz), Omega)` for an orthorhombic box, with σ_ii = (L_i/V) ∂Ω/∂L_i |
| `Omega_of_H(rho, H, sigma, Kyk, Zyk, kT, mu)` | Ω of the grid density `rho` in the cell `H` (differentiable in `H`) |
| `Omega_of_L(rho, L, sigma, Kyk, Zyk, kT, mu)` | Same, for an orthorhombic box |

`mu` is the chemical potential in energy units. For a canonical solution, use the Lagrange
multiplier. Typical call: `stress_tensor(d.rho, d.H, d.sigma, d.Kyk, d.Zyk, d.kT, float(d.mu))`.

---

## `pydftsalr.structures`

Unit cells and initial modulations for microphases.

**Pattern names:** `'lamelar'`, `'hex'`, `'ia3d'`, `'sc'`, `'bcc'`, `'fcc'`, `'hcp'`,
`'a15'`, `'sigma'`, `'c14'`, `'c15'`, and the `'inverted-…'` variants (same cell and g₀; flip
the sign of the amplitude).

| Function | Description |
|---|---|
| `pattern_cell(L, pattern)` | Box lengths `[Lx, Ly, Lz]` (numpy) of the unit cell for the characteristic length `L` (see the table below) |
| `pattern_g0(L, X, Y, Z, pattern)` | Initial modulation g₀ on the grid. `X, Y, Z` must be **torch** tensors. LAM, HEX and IA3D use normalized cosine sums; crystals use a sum of spheres of diameter `L` (with the periodic images at the cell corners) |
| `crystal_g0(L, X, Y, Z, pattern, alpha)` | Sum of Gaussians of width `alpha*L` at the lattice sites (`'sc'`, `'bcc'`, `'fcc'`, `'hcp'`) |
| `Ngridpattern(pattern)` | Suggested grid shape (for example LAM (16,16,128), HEX (8,128,128), cubic (128,128,128), IA3D (192,192,192)) |
| `gaussian(X, Y, Z, mu, L, sigma)`, `sphere(X, Y, Z, mu, L, diameter)` | Building blocks; `mu` is the fractional site position |

Meaning of `L` in `pattern_cell`:

| Pattern | `L` | Cell |
|---|---|---|
| `lamelar` | Period d | (d, d, d), layers normal to z |
| `hex` | Nearest-neighbour distance | (L, L, √3 L), cylinders along x |
| `ia3d` | — | cubic, edge √6 L |
| `bcc` | Nearest-neighbour distance | cubic, edge 2L/√3 |
| `fcc` | Nearest-neighbour distance | cubic, edge √2 L |
| `hcp` | Nearest-neighbour distance | orthohexagonal (√3 L, L, √(8/3) L); relax c/a with the stress |

---

## `pydftsalr.dcf`

Bulk direct correlation functions in Fourier space, for linear stability and S(k). `q` is a
numpy array.

| Function | Returns |
|---|---|
| `Chs(q, rhob, sigma=1.0)` | Hard-sphere c(q), White Bear I |
| `Cyk(q, K, Z, sigma=1.0)` | −Σ_i K_i [Ŷ_i(q) + ŵ₃(q; 2σ)] (mean-field kernel with the core value, without β) |
| `CRPA(q, rho, kT, K, Z, sigma=1.0)` | c⁽²⁾(q) = c_hs + βCyk |
| `DRPA(q, rho, kT, K, Z, sigma=1.0)` | 1 − ρc⁽²⁾(q); its zero at min over q defines the λ line |
| `SRPA(q, rho, kT, K, Z, sigma=1.0)` | S(q) = 1/DRPA |
| `Shs(q, rho, sigma=1.0)` | Hard-sphere S(q) |

---

## `pydftsalr.aux`

Fourier transforms used by the functional (numpy):

- `w3FT(k, sigma)`, `w2FT(k, sigma)`: FMT scalar weights.
- `wtensFT`, `wtensoverk2FT`: tensor weights.
- `YKFT(k, Z, sigma)`: Yukawa without the core.
- `sigmaLancsozFT(kx, ky, kz, kcut)`: separable Lanczos filter.
- `translationFT(kx, ky, kz, a)`: translation phase.
