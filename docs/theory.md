# Theory

## Grand potential

For temperature T, volume V and chemical potential μ, the grand potential functional is

Ω[ρ] = F_id[ρ] + F_hs[ρ] + F_mf[ρ] + ∫ [V_ext(r) − μ] ρ(r) dr

and the equilibrium profile satisfies δΩ/δρ(r) = 0:

ln ρ(r) = c⁽¹⁾(r; [ρ]) + βμ − βV_ext(r),   c⁽¹⁾ = −β δ(F_hs + F_mf)/δρ.

All solvers iterate on this fixed-point equation, written for ln ρ.

### Ideal gas

βF_id = ∫ ρ (ln ρ − 1) dr. The thermal wavelength is set to 1, which only shifts μ.

### Hard spheres: fundamental measure theory, White Bear mark I

βF_hs = ∫ Φ({n_α}) dr, with the weighted densities n_α = ρ ∗ ω_α computed by FFT, and

Φ = φ₁(n₃) n₀ + φ₂(n₃)(n₁n₂ − **n**_{v1}·**n**_{v2}) + φ₃(n₃) n₂³ (1 − ξ)³,  ξ = |**n**_{v2}|²/n₂²

- φ₁ = −ln(1 − n₃)
- φ₂ = 1/(1 − n₃)
- φ₃ = [n₃ + (1 − n₃)² ln(1 − n₃)] / [36π n₃² (1 − n₃)²]

These φ₂, φ₃ are the **White Bear mark I** coefficients (Yu & Wu, J. Chem. Phys. 117, 10156
(2002), https://doi.org/10.1063/1.1520530; Roth et al., J. Phys.: Condens. Matter 14, 12063
(2002), https://doi.org/10.1088/0953-8984/14/46/313). The tensor term is the
Tarazona/Rosenfeld form n₂³(1 − ξ)³, not n₂³ − 3n₂ **n**_{v2}·**n**_{v2}. In the homogeneous limit
the functional reduces to Carnahan–Starling.

### Mean-field attraction and repulsion

F_mf = ½ ∬ ρ(r) u_mf(|r − r′|) ρ(r′) dr dr′, with u_mf the sum of Yukawa terms for r ≥ σ and
the contact value u(σ) = Σ_i K_i for r < σ. This core prescription is implemented as
K_i [Ŷ_i(k) + ŵ₃(k; 2σ)], where ŵ₃(k; 2σ) is the transform of a sphere of radius σ.

For the HCTYK parameters K = [−1, 7/19] and Z = [1, 0.5], the integrated strength
a_vdW = ∫ u_mf dr vanishes. As a result, the homogeneous fluid has no liquid–vapor transition
in mean field, and only microphase separation remains (Pini et al.; Archer et al.).

### Spectral filter

All weight functions and û_mf are multiplied by a separable Lanczos filter
∏_j sinc(m_j / max m_j), where sinc(x) = sin(πx)/(πx) (numpy's normalized sinc) and m_j are
the integer Miller indices. Because the filter depends only on m, it does **not** change when
the cell is deformed. This property matters for the stress tensor.

## Linear stability: the λ line

Around a homogeneous fluid of density ρ, the Hessian of βΩ in Fourier space is

D(k) = 1 − ρ c⁽²⁾(k) = 1/S(k),   c⁽²⁾(k) = c_hs(k) − β û_mf(k).

The fluid becomes unstable to modulations of wave number k_c when min_k D(k) = 0: this is the
λ line. `pydftsalr.dcf` provides c_hs (White Bear I), c⁽²⁾ (`CRPA`), D (`DRPA`) and S (`SRPA`).
See [`examples/01_lambda_line.ipynb`](https://github.com/elvissoares/PyDFTsalr/blob/main/examples/01_lambda_line.ipynb). For the HCTYK model the top of the
line is at k_BT/ε ≈ 0.842, ρσ³ ≈ 0.253, with k_c ≈ 0.67σ⁻¹.

## Periodic cells and reciprocal vectors

The cell is spanned by the rows of H, with V = |det H|. The grid is uniform in fractional
coordinates, so r = Σ_j (i_j/N_j) **a**_j, and the reciprocal vectors are
**k** = 2π H⁻¹ **m**. For an orthorhombic box, H = diag(L_x, L_y, L_z). A triclinic cell is
passed with `Set_Geometry(L, cell=H)`.

## Stress tensor

The thermodynamic definition is

dΩ = −S dT − N dμ + V σ_ij dε_ij,  so σ_ij = (1/V) ∂Ω/∂ε_ij.

Under a homogeneous deformation the cell becomes H(1 + ε)ᵀ and **k** → (1 + ε)⁻ᵀ **k**. At
equilibrium δΩ/δρ = 0, so the derivative can be taken with the density held fixed on the
fractional grid (Hellmann–Feynman theorem):

σ = (1/V) (∂Ω/∂H)ᵀ H,  at fixed ρ(i₁, i₂, i₃).

`pydftsalr.stress` evaluates this with one reverse-mode automatic-differentiation pass. For
a fluid, σ = −P·I. Two practical notes:

- **The stress has a first-order error in the profile, whereas Ω has a second-order error.**
  Converge the profile well before computing the stress.
- **Canonical solutions:** pass the Lagrange multiplier μ_L as `mu`. Then Ω = F − μ_L N, and the
  stress equals the grand-canonical one for the same state.

### Mechanical equilibrium of a periodic phase

At fixed (T, μ), the equilibrium cell minimizes Ω/V. Along each independent periodic
direction this is equivalent to

σ_ii = Ω/V   (that is, P = −Ω/V).

The stress therefore replaces scans of Ω/V over the cell size: one root-finding iteration
(secant or Broyden) per independent length. Examples are the period of LAM, the lattice
constant of cubic phases, and c/a of HCP.

## Elastic constants in two ensembles

Expanding the stress around the reference state, in Voigt notation, gives the stress–strain
(Wallace) coefficients

C^μ_IJ = (∂σ_I/∂ε_J)_μ,   C^N_IJ = (∂σ_I/∂ε_J)_N.

They include the pre-stress, since σ₀ = −P·I ≠ 0. With s_I = (∂σ_I/∂μ)_ε and χ = (∂N/∂μ)_ε,
the Maxwell relation (∂N/∂ε_J)_μ = −V s_J gives

C^N = C^μ + (V/χ) s sᵀ.

The difference is a rank-one, positive semidefinite correction:

- Shear strains leave the mean density unchanged, so s_{4,5,6} = 0 and **shear moduli do not
  depend on the ensemble**.
- In a fluid, C^μ = 0 and C^N_IJ = ρ ∂P/∂ρ (for I, J ≤ 3).
- Along directions in which a microphase is fluid (the planes of LAM, the axis of HEX),
  s = −ρ.
- C^μ measures the rigidity of the periodic order alone. C^N adds the osmotic compressibility,
  as for a sealed sample.

In practice C^μ is obtained by relaxing the profile at fixed `d.mu`, and C^N by relaxing it
with `Calculate_Canonical_Equilibrium` at fixed N = ρ_b V. In both cases σ is computed in the
strained cell and differentiated numerically. See
[`examples/03_lamellar_elastic_constants.ipynb`](https://github.com/elvissoares/PyDFTsalr/blob/main/examples/03_lamellar_elastic_constants.ipynb).

## Dynamics (DDFT)

∂ρ/∂t = ∇·[D ρ ∇ δβF/δρ]

This is integrated pseudo-spectrally: an exponential integrator handles the linear diffusion
term exactly, and the nonlinear term is dealiased with the 2/3 rule.
