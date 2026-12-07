# Numerics and practical advice

## Solvers

All solvers act on the residual F = −(ln ρ − c⁽¹⁾ − βμ + βV_ext). Convergence is declared when

rms[ρ F / (atol + rtol·|ρ|)] < 1.

| `method` | What it does | When to use |
|---|---|---|
| `'abc-fire'` (default) | ABC-FIRE inertial relaxation (Echeverri Restrepo & Andric, Comput. Mater. Sci. 218, 111978 (2023), https://doi.org/10.1016/j.commatsci.2022.111978) | Robust from crude initial guesses |
| `'anderson'` | ABC-FIRE until the error is 100× the target, then Anderson acceleration (Walker & Ni, SIAM J. Numer. Anal. 49, 1715 (2011), https://doi.org/10.1137/10078356X). The iterate ln ρ and the least-squares problem are kept in float64 | General use; 1.4–1.7× fewer evaluations than ABC-FIRE from a cosine guess |
| `'anderson'`, `warm_start=True` | Anderson only | Continuation from a converged or nearby profile (2.5–5× faster than ABC-FIRE). Do not use from a crude guess: it may converge to the homogeneous fluid |
| `'picard'` | Damped Picard iteration | Rarely useful: it needs `alpha` ≲ 0.07 because of the stiff modes with large 1/S(0) |

Parameters:

- **ABC-FIRE:**
  - `alpha0=0.25`, `dt=0.1`.
  - For HEX phases, `dt=0.1` can diverge: use `dt=0.02`.
  - `Nstall=1000`: if the error has not decreased for `Nstall` iterations, the solver stops and
    returns the best profile. The same happens on NaN. Both cases print a `DFT::` message.
- **Anderson:**
  - `m=5` is the history size and `mix=0.02` the Picard mixing.
  - Near the noise floor, `m=3` is as good or better.

## Tolerances and the float32 noise floor

Everything on the grid is float32. The residual cannot go below
rms(ρF) ≈ 1.5–7 × 10⁻⁷, so tolerances such as `atol=1e-8, rtol=0` never converge. The
defaults `atol=1e-6, rtol=1e-5` are a good compromise.

Consequences:

- **Ω and σ have different error orders.** Ω has a second-order error in the profile, but σ has
  a **first-order** one. Use the default tolerances or tighter for stresses and elastic
  constants.
- **Stress mismatches have a floor.** Cell-relaxation mismatches such as σ_ii − Ω/V cannot be
  reduced below ~2 × 10⁻⁷ ε/σ³.
- **Elastic constants need large enough strains.** Use strains h ~ 10⁻³ or larger, or fits over
  several amplitudes (for example a quartic fit through ±1, ±2 h), so that Δσ is well above
  the floor.

## Grid resolution

The discretization error of Ω/V decreases as Δ². Lamellar phase at k_BT/ε = 0.4, βμ = 0.794:

| N_z (Δ/σ) | βΩ₀/V₀ | d₀/σ |
|---|---|---|
| 64 (0.15) | −1.183338 | 9.7201 |
| 128 (0.076) | −1.182315 | 9.7172 |
| 256 (0.038) | −1.182070 | 9.7166 |
| 512 (0.019) | −1.182010 | 9.7165 |

At Δ ≈ 0.08–0.15σ the error is ~10⁻³–10⁻⁴ in βΩ/V. This is larger than many free-energy
differences between competing microphases (FCC versus HCP is ~10⁻⁶). For phase boundaries,
extrapolate each phase to Δ → 0 using two grids.

`structures.Ngridpattern(pattern)` gives reasonable default grids. Grid sizes whose prime
factors are 2, 3, 5 and 7 give the fastest FFTs.

## Memory

On the GPU, one solver instance needs roughly 1.1 kB per grid point:

| Grid | Memory |
|---|---|
| 128³ | ≈ 2.4 GB |
| 192³ | ≈ 8 GB |

Anderson keeps 2m float64 history arrays on top of that. `stress_tensor` re-evaluates Ω in
float64, which temporarily adds a few arrays of the grid size.

## Cells

- **Orthogonal cells for production.** On an oblique (triclinic) grid, the separable Lanczos
  filter is not 6-fold symmetric. In the primitive HEX cell this gives σ_yz ≈ 4 × 10⁻⁶ and
  relative anisotropies ~10⁻⁴ that decrease as Δ². Use triclinic cells for shear deformations
  and tests.
- **The HEX unit cell is rectangular:** `pattern_cell(L, 'hex')` returns
  (L_x, L_y, L_z) = (L, L, √3 L), with the cylinder axis along x.

## Common pitfalls

| Symptom | Cause / fix |
|---|---|
| `AttributeError: ... 'mask'` in `Set_InitialCondition` | `Set_External_Potential(np.zeros(grid))` was not called (it creates the mask) |
| NaN at the first iteration | Negative initial density |
| Modulated guess relaxes to the homogeneous fluid | Period far from k_c, too small an amplitude, or pure Anderson from a crude guess |
| Ω/V of canonical runs scattered by ~10⁻⁶ | Compare F/V, because Ω = F − μ_L N carries the μ_L error |
| `d.mu` is a 0-d tensor | After `Set_BulkDensity` or a canonical solve it is a tensor; use `float(d.mu)` |
| Morphology changes along a continuation (for example HCP turning into stacked lamellae) | Monitor a structural fingerprint, such as low-order Fourier amplitudes, along branches |
