"""Generate 2 publication-grade compact vector PDF figures for Track T (ARR-2026-0EV4CG9NGD8M6948)."""

from __future__ import annotations

import pathlib
import sys
from math import log, tanh

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ising_geo import (
    glauber_spectral_gap,
    ising_exact,
    mean_field_free_energy,
    solve_shifted_mean_field,
    spectral_span,
    spin_table,
)

FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.8,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Exact Glauber spectral gap vs Theorem 3.1 floor 1 - Delta_lambda(J) across 60 spin-glass models
    rng = np.random.default_rng(202642)
    spans_f, gaps_f = [], []
    spans_g, gaps_g = [], []
    # Random frustrated spin glasses (n=6)
    for _ in range(40):
        n = 6
        M = rng.normal(scale=0.4, size=(n, n))
        J = 0.5 * (M + M.T); np.fill_diagonal(J, 0.0)
        J *= rng.uniform(0.08, 0.92) / spectral_span(J)
        h = rng.normal(scale=0.6, size=n)
        spans_g.append(spectral_span(J))
        gaps_g.append(glauber_spectral_gap(J, h))
    # Ferromagnetic Curie-Weiss family (n=6, h=0)
    for beta in np.linspace(0.05, 0.92, 18):
        n = 6
        J = (beta / n) * (np.ones((n, n)) - np.eye(n))
        h = np.zeros(n)
        spans_f.append(spectral_span(J))
        gaps_f.append(glauber_spectral_gap(J, h))

    xs = np.linspace(0.0, 0.95, 200)
    ax1.scatter(spans_g, gaps_g, c="#1d4ed8", s=20, alpha=0.72, label=r"Random frustrated spin glasses ($n=6$)")
    ax1.plot(spans_f, gaps_f, "go-", lw=1.6, ms=4.2, label=r"Curie–Weiss ferromagnet ($n=6, h=0$)")
    ax1.plot(xs, 1.0 - xs, "r--", lw=1.9, label=r"Theorem 3.1 floor $1 - \Delta_\lambda(J)$")
    ax1.set_xlabel(r"Spectral span $\Delta_\lambda(J) = \lambda_{\max}(J) - \lambda_{\min}(J)$")
    ax1.set_ylabel(r"Glauber spectral gap $\lambda_1(-L_G)$")
    ax1.set_title(r"(a) Universal Glauber Spectral-Gap Floor (Theorem 3.1)")
    ax1.set_xlim(0.0, 0.96)
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel (b): Exact Free-Energy Sandwich vs spectral span on a frustrated n=7 spin glass (seed 202643)
    rng2 = np.random.default_rng(202643)
    n = 7
    M = rng2.normal(scale=0.4, size=(n, n))
    J0 = 0.5 * (M + M.T); np.fill_diagonal(J0, 0.0)
    J0 /= spectral_span(J0)
    h0 = rng2.normal(scale=0.4, size=n)
    sp_grid = np.linspace(0.05, 0.88, 25)
    lz, lo, hi = [], [], []
    for sp in sp_grid:
        J = sp * J0
        ev = np.linalg.eigvalsh(J)
        d_val = -ev[0] + 0.01 * (1.0 - sp)
        A = J + d_val * np.eye(n)
        m_star = solve_shifted_mean_field(A, h0)
        logZ, _, _, _ = ising_exact(J, h0)
        neg_F = -mean_field_free_energy(J, h0, m_star)
        _, logdet = np.linalg.slogdet(np.eye(n) - A)
        ub = neg_F - 0.5 * d_val * float(np.sum(1.0 - m_star ** 2)) - 0.5 * float(logdet)
        lz.append(logZ); lo.append(neg_F); hi.append(ub)
    ax2.fill_between(sp_grid, lo, hi, color="#93c5fd", alpha=0.35, label=r"Theorem 4.1 free-energy sandwich")
    ax2.plot(sp_grid, lz, "b-", lw=2.0, label=r"Exact $\ln Z(J, h)$ ($2^7$ sum)")
    ax2.plot(sp_grid, lo, "g--", lw=1.5, label=r"Shifted mean-field lower bound $-\mathcal{F}_{J,h}(m^*)$")
    ax2.plot(sp_grid, hi, "r:", lw=1.7, label=r"Hubbard–Stratonovich upper bound")
    ax2.set_xlabel(r"Spectral span $\Delta_\lambda(J)$")
    ax2.set_ylabel(r"Log-partition function $\ln Z(J, h)$")
    ax2.set_title(r"(b) Non-Asymptotic Free-Energy Sandwich ($n=7$)")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig1_gap_and_free_energy.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Anisotropic Sub-Gaussian CGF vs (1/2) w^T (I - A)^{-1} w across scaling t
    rng = np.random.default_rng(202641)
    n = 7
    S = spin_table(n)
    M = rng.normal(scale=0.4, size=(n, n))
    J = 0.5 * (M + M.T); np.fill_diagonal(J, 0.0)
    J *= 0.65 / spectral_span(J)
    h = rng.normal(scale=0.5, size=n)
    ev = np.linalg.eigvalsh(J)
    d_val = -ev[0] + 0.02 * (1.0 - 0.65)
    A = J + d_val * np.eye(n)
    inv_IA = np.linalg.inv(np.eye(n) - A)
    _, mu, mean, cov = ising_exact(J, h)
    w0 = rng.normal(size=n); w0 /= np.linalg.norm(w0)
    ts = np.linspace(-2.0, 2.0, 120)
    cgfs = []
    for t in ts:
        c = (S - mean[None, :]) @ (t * w0)
        cm = float(np.max(c))
        cgfs.append(cm + log(float(np.sum(mu * np.exp(c - cm)))))
    v_aniso = float(w0 @ inv_IA @ w0)
    v_iso = 1.0 / (1.0 - spectral_span(J))
    v_exact = float(w0 @ cov @ w0)
    ax1.plot(ts, cgfs, "b-", lw=2.0, label=rf"Exact Ising CGF ($\sigma^2_{{\mathrm{{exact}}}} = {v_exact:.3f}$)")
    ax1.plot(ts, 0.5 * v_aniso * ts ** 2, "g--", lw=1.7, label=rf"Anisotropic $\frac{{1}}{{2}}\sigma^2_{{\mathrm{{aniso}}}} t^2$ ($\sigma^2_{{\mathrm{{aniso}}}} = {v_aniso:.3f}$)")
    ax1.plot(ts, 0.5 * v_iso * ts ** 2, "r:", lw=1.7, label=rf"Isotropic $\frac{{1}}{{2}}\sigma^2_{{\mathrm{{iso}}}} t^2$ ($\sigma^2_{{\mathrm{{iso}}}} = {v_iso:.3f}$)")
    ax1.set_xlabel(r"Tilt parameter $t$")
    ax1.set_ylabel(r"Log-MGF $\ln \mathbb{E}[e^{t \langle w_0, \sigma - \mathbb{E}\sigma \rangle}]$")
    ax1.set_title(r"(a) Anisotropic Sub-Gaussian Concentration (Theorem 2.2)")
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.92)

    # Panel (b): Total Variation vs exact Hilbert projective distance & tanh(d_H/4) across 60 pairs
    rng2 = np.random.default_rng(202644)
    dhs, tvs = [], []
    for _ in range(60):
        n2 = 6
        M1 = rng2.normal(scale=0.35, size=(n2, n2))
        J1 = 0.5 * (M1 + M1.T); np.fill_diagonal(J1, 0.0)
        J1 *= rng2.uniform(0.2, 0.8) / spectral_span(J1)
        M2 = rng2.normal(scale=0.22, size=(n2, n2))
        dJ = 0.5 * (M2 + M2.T); np.fill_diagonal(dJ, 0.0)
        h1 = rng2.normal(scale=0.4, size=n2)
        dh = rng2.normal(scale=0.25, size=n2)
        _, mu1, _, _ = ising_exact(J1, h1)
        _, mu2, _, _ = ising_exact(J1 + dJ, h1 + dh)
        lr = np.log(mu2) - np.log(mu1)
        dhs.append(float(np.max(lr) - np.min(lr)))
        tvs.append(0.5 * float(np.sum(np.abs(mu1 - mu2))))
    dg = np.linspace(0.0, max(dhs) * 1.05, 200)
    ax2.scatter(dhs, tvs, c="#1d4ed8", s=20, alpha=0.72, label=r"Random Ising pairs $(J_1, h_1) \to (J_2, h_2)$")
    ax2.plot(dg, np.tanh(0.25 * dg), "r--", lw=1.9, label=r"Sharp hyperbolic ceiling $\tanh(d_H / 4)$")
    ax2.set_xlabel(r"Hilbert projective distance $d_H(\mu_1, \mu_2)$")
    ax2.set_ylabel(r"Total Variation $\|\mu_1 - \mu_2\|_{\mathrm{TV}}$")
    ax2.set_title(r"(b) Hyperbolic Projective Stability (Theorem 5.1)")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig2_cgf_and_stability.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated both Track T vector figures in", FIG_DIR)
