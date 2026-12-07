# Examples

Jupyter notebooks, stored with their outputs. They were run on CPU (`CUDA_VISIBLE_DEVICES=""`),
with small grids, in a few minutes each. For production, increase the grids as indicated in
each notebook.

| Notebook | What it shows | Result (small grid) |
|---|---|---|
| [`01_lambda_line.ipynb`](01_lambda_line.ipynb) | λ line and k_c from the RPA direct correlation function; growth of the cluster peak of S(k) | Top at k_BT/ε = 0.842, ρσ³ = 0.253, k_c = 0.673 |
| [`02_lamellar_grand_canonical.ipynb`](02_lamellar_grand_canonical.ipynb) | Lamellar phase at fixed μ; stress tensor; relaxation of the period by σ_zz = Ω/V | d₀ = 9.720σ, βΩ₀/V₀ = −1.18334 (8×8×64) |
| [`03_lamellar_elastic_constants.ipynb`](03_lamellar_elastic_constants.ipynb) | Canonical vs grand canonical at the same state; C33 at fixed μ and at fixed N; check of C^N = C^μ + V s²/χ | C33^μ = 1.109, C33^N = 2.075 ε/σ³; the relation closes to 10⁻⁴ |

To run them, install the package and Jupyter:

```Shell
pip install pydftsalr jupyter matplotlib
jupyter lab
```
