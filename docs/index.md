# PyDFTsalr documentation

PyDFTsalr solves the classical density functional theory (cDFT) of fluids with short-range
attraction and long-range repulsion (SALR) in three-dimensional periodic cells. It is built on
PyTorch and fast Fourier transforms, and runs on CPU or on a CUDA GPU.

| Page | Contents |
|---|---|
| [Theory](theory.md) | Free-energy functional, λ line, stress tensor, elastic constants at fixed μ and fixed N |
| [User guide](user-guide.md) | Step-by-step workflow: fluid, microphases, canonical ensemble, stress, cell relaxation, elasticity, DDFT |
| [Numerics](numerics.md) | Solvers (ABC-FIRE, Anderson, Picard), tolerances and the float32 noise floor, grids, memory, pitfalls |
| [API reference](api.md) | Every public class and function of `dft3d`, `stress`, `structures`, `dcf`, `aux` |
| [Examples](https://github.com/elvissoares/PyDFTsalr/tree/main/examples) | Jupyter notebooks with outputs (run on CPU) |

## Units and conventions

| Quantity | Convention |
|---|---|
| Length | particle diameter `sigma` (default 1) |
| Energy | the Yukawa amplitudes `K` set the scale. With `K = [-1.0, A]`, energies are in units of ε, and `kT` means k_BT/ε |
| Chemical potential `d.mu` | **energy units**, i.e. `d.mu = beta_mu * kT` |
| `d.Omega`, `d.F` | energy units (total for the cell). `d.Omega/d.Vol` is the grand potential density |
| Stress | energy/volume, with the sign convention σ = −P·I for a fluid |
| Density | number density in σ⁻³ |

The printouts of `GetSystemInformation` and related methods still say "A" and "K". They are
labels left over from an older version; the code itself is unit-agnostic.

## Model (HCTYK)

The default use case is the hard-core two-Yukawa fluid

u(r) = ∞ for r < σ, and u(r) = −ε e^{−Z₁(r/σ−1)}/(r/σ) + A e^{−Z₂(r/σ−1)}/(r/σ) for r ≥ σ.

It is passed as `K = [-1.0, A/ε]` and `Z = [Z1, Z2]`, for example `K = [-1.0, 7/19]` and
`Z = [1.0, 0.5]`. Any number of Yukawa terms is accepted. Inside the core, the mean-field
potential is set to its contact value u(σ) (see [Theory](theory.md#mean-field-attraction-and-repulsion)).
