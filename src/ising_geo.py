"""Core mathematical library for High-Temperature Ising Spin Systems (Track T, ARR-2026-0EV4CG9NGD8M6948)."""

from __future__ import annotations

from math import log, tanh
import numpy as np


def spin_table(n: int) -> np.ndarray:
    """Return all 2^n spin configurations in {-1, +1}^n as shape (2^n, n)."""
    idx = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = ((idx >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(float)
    return 2.0 * bits - 1.0


def ising_exact(J: np.ndarray, h: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact partition log Z, distribution mu, mean m, and covariance Sigma on {-1, +1}^n."""
    n = J.shape[0]
    S = spin_table(n)
    energies = 0.5 * np.einsum("si,ij,sj->s", S, J, S) + S @ h
    emax = float(np.max(energies))
    w = np.exp(energies - emax)
    z_shift = float(np.sum(w))
    logZ = emax + log(z_shift)
    mu = w / z_shift
    mean = S.T @ mu
    centered = S - mean[None, :]
    cov = (centered * mu[:, None]).T @ centered
    return logZ, mu, mean, cov


def spectral_span(J: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(0.5 * (J + J.T))
    return float(ev[-1] - ev[0])


def glauber_spectral_gap(J: np.ndarray, h: np.ndarray) -> float:
    """Exact spectral gap lambda_1(-L_G) of continuous-time heat-bath Glauber generator on {-1, +1}^n."""
    n = J.shape[0]
    N = 1 << n
    S = spin_table(n)
    _, mu, _, _ = ising_exact(J, h)
    # Build generator L_G: (L_G f)(s) = sum_i p_i(-s_i | s_{-i}) (f(s^{flip i}) - f(s))
    L = np.zeros((N, N), dtype=float)
    fields = S @ J + h[None, :] - S * np.diag(J)[None, :]
    for i in range(n):
        flip_idx = np.arange(N) ^ (1 << i)
        # P(sigma_i = -s_i | s_{-i}) = 1 / (1 + exp(2 s_i field_i))
        p_flip = 1.0 / (1.0 + np.exp(2.0 * S[:, i] * fields[:, i]))
        L[np.arange(N), flip_idx] += p_flip
        L[np.arange(N), np.arange(N)] -= p_flip
    # Symmetrize via sqrt(mu): M = D_mu^{1/2} (-L) D_mu^{-1/2}
    smu = np.sqrt(mu)
    M = (smu[:, None] * (-L)) / smu[None, :]
    M = 0.5 * (M + M.T)
    ev = np.linalg.eigvalsh(M)
    return float(ev[1])


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def mean_field_free_energy(J: np.ndarray, h: np.ndarray, m: np.ndarray) -> float:
    p = 0.5 * (1.0 + m)
    return float(-0.5 * (m @ J @ m) - np.dot(h, m) - np.sum(binary_entropy(p)))


def solve_shifted_mean_field(A: np.ndarray, h: np.ndarray, tol: float = 1e-14, max_iter: int = 5000) -> np.ndarray:
    """Solve unique fixed point m* = tanh(A m* + h) for 0 <= A < I (damped fixed-point)."""
    n = A.shape[0]
    m = np.zeros(n, dtype=float)
    for _ in range(max_iter):
        mn = np.tanh(A @ m + h)
        m_next = 0.5 * m + 0.5 * mn
        if np.max(np.abs(m_next - m)) < tol:
            return m_next
        m = m_next
    return m
