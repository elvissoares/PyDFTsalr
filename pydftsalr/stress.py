import numpy as np
import torch

# Author: Elvis do A. Soares
# Github: @elvissoares
# Stress tensor of a periodic density profile in the cDFT model of dft3d.py
# (FMT White Bear I with the (1-xi)^3 tensor-free form + mean-field two-Yukawa).
#
# By the variational principle (delta Omega / delta rho = 0 at equilibrium),
# the derivative of Omega with respect to a homogeneous strain of the unit cell
# can be taken at fixed density values on the (fractional) grid
# (Hellmann-Feynman). The normal components are
#     sigma_ii = (L_i / V) dOmega/dL_i
# and are obtained here by automatic differentiation with respect to L.

_PI = np.pi


def _sinc_lanczos(N, dtype, device):
    # same filter as aux.sigmaLancsozFT: sinc(k_i/kcut_i) with kcut_i = max(k_i)
    # k_i/kcut_i = m_i/max(m_i) depends only on the Miller index -> strain invariant
    out = []
    for n in N:
        m = torch.fft.fftfreq(n, dtype=dtype, device=device) * n
        out.append(torch.sinc(m / m.max()))
    return out[0][:, None, None] * out[1][None, :, None] * out[2][None, None, :]


def _j0(x):
    small = x < 1e-4
    xs = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1.0 - x**2 / 6.0, torch.sin(xs) / xs)


def _j2(x):
    small = x < 1e-2
    xs = torch.where(small, torch.ones_like(x), x)
    exact = (3.0 / xs**2 - 1.0) * torch.sin(xs) / xs - 3.0 * torch.cos(xs) / xs**2
    return torch.where(small, x**2 / 15.0 - x**4 / 210.0, exact)


def _w3FT(k, sigma):
    return (_PI * sigma**3 / 6) * (_j2(0.5 * sigma * k) + _j0(0.5 * sigma * k))


def _w2FT(k, sigma):
    return _PI * sigma**2 * _j0(0.5 * sigma * k)


def _YKFT(k, Z, sigma):
    # Fourier transform of exp(-Z(r/sigma-1))/(r/sigma) for r > sigma
    small = k * sigma < 1e-6
    ks = torch.where(small, torch.ones_like(k), k) * sigma
    exact = (ks * torch.cos(ks) + Z * torch.sin(ks)) / (ks * (Z**2 + ks**2))
    return 4 * _PI * sigma**3 * torch.where(small, (1 + Z) / Z**2 * torch.ones_like(k), exact)


def Omega_of_H(rho, H, sigma, Kyk, Zyk, kT, mu):
    """Grand potential of the grid density `rho` in a (triclinic) cell H.

    rho : (N1,N2,N3) tensor with the density values on the fractional grid (held fixed)
    H   : (3,3) tensor whose ROWS are the cell vectors (may require grad);
          same convention as dft3d.Set_Geometry(cell=H). k = 2 pi H^{-1} m.
    mu  : chemical potential (grand canonical) or the Lagrange multiplier of
          the canonical minimization (then Omega + mu*N = F at fixed N).
    """
    dtype = rho.dtype
    device = rho.device
    N = rho.shape
    m = [torch.fft.fftfreq(n, dtype=dtype, device=device) * n for n in N]
    M = torch.stack(torch.broadcast_tensors(m[0][:, None, None], m[1][None, :, None], m[2][None, None, :]))
    Hinv = torch.linalg.inv(H)
    kvec = 2 * _PI * torch.einsum('ab,b...->a...', Hinv, M)
    kx, ky, kz = kvec[0], kvec[1], kvec[2]
    k2 = kx**2 + ky**2 + kz**2
    knorm = torch.sqrt(torch.where(k2 > 0, k2, torch.ones_like(k2)))
    knorm = torch.where(k2 > 0, knorm, torch.zeros_like(knorm))

    lanczos = _sinc_lanczos(N, dtype, device)
    w3 = _w3FT(knorm, sigma) * lanczos
    w2 = _w2FT(knorm, sigma) * lanczos
    u = torch.zeros_like(knorm)
    for K, Z in zip(Kyk, Zyk):
        u = u + K * (_YKFT(knorm, Z, sigma) + _w3FT(knorm, 2 * sigma))
    u = u * lanczos

    rho_hat = torch.fft.fftn(rho)
    n3 = torch.fft.ifftn(rho_hat * w3).real
    n2 = torch.fft.ifftn(rho_hat * w2).real
    # vector weight: w2vec_hat = -i k w3_hat
    n2v = torch.stack([torch.fft.ifftn(rho_hat * (-1j) * kk * w3).real for kk in (kx, ky, kz)])

    xi = (n2v * n2v).sum(dim=0) / (n2 + 1e-30)**2
    n0 = n2 / (_PI * sigma**2)
    n1 = n2 / (2 * _PI * sigma)
    n1v = n2v / (2 * _PI * sigma)

    phi1 = -torch.log(1 - n3)
    phi2 = 1.0 / (1.0 - n3)
    small = n3 <= 1e-3
    n3s = torch.where(small, 0.5 * torch.ones_like(n3), n3)
    phi3 = torch.where(small, (1.5 + 8 * n3 / 3 + 15 * n3**2 / 4) / (36 * _PI),
                       (n3s + (1 - n3s)**2 * torch.log(1 - n3s)) / (36 * _PI * n3s**2 * (1 - n3s)**2))
    Phi = n0 * phi1 + phi2 * (n1 * n2 - (n1v * n2v).sum(dim=0)) + phi3 * n2**3 * (1 - xi)**3

    uint = torch.fft.ifftn(rho_hat * u).real

    dV = torch.abs(torch.linalg.det(H)) / (N[0] * N[1] * N[2])
    f = kT * rho * (torch.log(rho + 1.0e-16) - 1.0) + kT * Phi + 0.5 * rho * uint - mu * rho
    return f.sum() * dV


def Omega_of_L(rho, L, sigma, Kyk, Zyk, kT, mu):
    """Grand potential of the grid density `rho` in an orthorhombic box of lengths `L` (3,)."""
    return Omega_of_H(rho, torch.diag(L), sigma, Kyk, Zyk, kT, mu)


def stress_tensor(rho, H, sigma, Kyk, Zyk, kT, mu, dtype=torch.float64):
    """Returns the full (3,3) stress tensor and Omega for the grid density rho in cell H.

    Under a homogeneous deformation F the cell vectors (rows of H) become H F^T, and
        sigma_ab = (1/V) dOmega/dF_ab |_{F=1} = (1/V) sum_i (dOmega/dH_ia) H_ib
    at fixed fractional-grid density (Hellmann-Feynman). sigma = -P*I in a fluid.
    Valid at equilibrium (grand canonical with chemical potential mu, or
    canonical with mu equal to the Lagrange multiplier).
    """
    rho = torch.as_tensor(rho).detach().to(dtype)
    Ht = torch.tensor(np.asarray(H, dtype=float), dtype=dtype, device=rho.device, requires_grad=True)
    Omega = Omega_of_H(rho, Ht, sigma, Kyk, Zyk, kT, float(mu))
    (grad,) = torch.autograd.grad(Omega, Ht)
    V = torch.abs(torch.linalg.det(Ht))
    stress = (grad.T @ Ht / V).detach().cpu().numpy()
    return stress, Omega.item()


def stress_diagonal(rho, L, sigma, Kyk, Zyk, kT, mu, dtype=torch.float64):
    """Returns (sigma_xx, sigma_yy, sigma_zz), Omega for the grid density rho.

    sigma_ii = (L_i/V) dOmega/dL_i at fixed grid density (Hellmann-Feynman).
    Valid at equilibrium (grand canonical with chemical potential mu, or
    canonical with mu equal to the Lagrange multiplier).
    """
    rho = torch.as_tensor(rho).detach().to(dtype)
    Lt = torch.tensor(np.asarray(L, dtype=float), dtype=dtype, device=rho.device, requires_grad=True)
    Omega = Omega_of_L(rho, Lt, sigma, Kyk, Zyk, kT, float(mu))
    (grad,) = torch.autograd.grad(Omega, Lt)
    V = Lt.prod()
    stress = (Lt * grad / V).detach().cpu().numpy()
    return stress, Omega.item()
