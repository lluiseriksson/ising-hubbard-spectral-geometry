"""Exhaustive numerical verification of all four theorems of Track T (ARR-2026-0EV4CG9NGD8M6948)."""

from __future__ import annotations

import json
import pathlib
import sys
from math import log, tanh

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


def verify_all() -> dict:
    rng = np.random.default_rng(202641)

    # Theorem 2.1: Anisotropic Hubbard-Stratonovich Sub-Gaussian CGF & Covariance Ceiling
    max_cgf_viol = 0.0
    max_cov_viol = 0.0
    max_kl_viol = 0.0
    max_tv_viol = 0.0
    n_t2 = 0

    for n in [4, 6, 8]:
        S = spin_table(n)
        for _ in range(20):
            M = rng.normal(scale=0.35, size=(n, n))
            J = 0.5 * (M + M.T)
            np.fill_diagonal(J, 0.0)
            span = spectral_span(J)
            target_span = rng.uniform(0.2, 0.85)
            J = J * (target_span / span)
            h = rng.normal(scale=0.6, size=n)

            ev = np.linalg.eigvalsh(J)
            eps_shift = 0.05 * (1.0 - (ev[-1] - ev[0]))
            d_val = -ev[0] + eps_shift
            A = J + d_val * np.eye(n)
            inv_IA = np.linalg.inv(np.eye(n) - A)

            _, mu, mean, cov = ising_exact(J, h)
            # Covariance ceiling: inv_IA - cov >= 0
            min_diff_eig = float(np.min(np.linalg.eigvalsh(inv_IA - cov)))
            max_cov_viol = max(max_cov_viol, -min_diff_eig - 1e-12)

            # Sub-Gaussian CGF for 5 random w
            for _ in range(5):
                w = rng.normal(scale=0.5, size=n)
                centered = (S - mean[None, :]) @ w
                cmax = float(np.max(centered))
                cgf = cmax + log(float(np.sum(mu * np.exp(centered - cmax))))
                ub = 0.5 * float(w @ inv_IA @ w)
                max_cgf_viol = max(max_cgf_viol, cgf - ub - 1e-12)

            # External-field KL & TV stability
            dh = rng.normal(scale=0.4, size=n)
            _, mu2, _, _ = ising_exact(J, h + dh)
            kl12 = float(np.sum(mu * np.log(mu / mu2)))
            tv12 = 0.5 * float(np.sum(np.abs(mu - mu2)))
            quad = float(dh @ inv_IA @ dh)
            max_kl_viol = max(max_kl_viol, kl12 - 0.5 * quad - 1e-12)
            max_tv_viol = max(max_tv_viol, tv12 - 0.5 * np.sqrt(quad) - 1e-12)
            n_t2 += 1

    # Theorem 3.1: Spectral-Span Glauber Gap Floor lambda_1(-L_G) >= 1 - Delta_lambda(J)
    rng3 = np.random.default_rng(202642)
    max_gap_viol = 0.0
    n_t3 = 0
    for n in [4, 5, 6]:
        for _ in range(20):
            M = rng3.normal(scale=0.4, size=(n, n))
            J = 0.5 * (M + M.T)
            np.fill_diagonal(J, 0.0)
            span = spectral_span(J)
            target_span = rng3.uniform(0.15, 0.90)
            J = J * (target_span / span)
            h = rng3.normal(scale=0.7, size=n)
            gap = glauber_spectral_gap(J, h)
            floor = 1.0 - spectral_span(J)
            max_gap_viol = max(max_gap_viol, floor - gap - 1e-11)
            n_t3 += 1

    # Theorem 4.1: Exact Free-Energy Sandwich via Shifted Mean-Field + Determinant Gap
    rng4 = np.random.default_rng(202643)
    max_fe_lo_viol = 0.0
    max_fe_hi_viol = 0.0
    n_t4 = 0
    bench_rows = []
    for n in [4, 5, 6, 7]:
        for trial in range(15):
            M = rng4.normal(scale=0.4, size=(n, n))
            J = 0.5 * (M + M.T)
            np.fill_diagonal(J, 0.0)
            span = spectral_span(J)
            target_span = rng4.uniform(0.2, 0.85)
            J = J * (target_span / span)
            h = rng4.normal(scale=0.5, size=n)
            ev = np.linalg.eigvalsh(J)
            d_val = -ev[0] + 0.02 * (1.0 - (ev[-1] - ev[0]))
            A = J + d_val * np.eye(n)
            m_star = solve_shifted_mean_field(A, h)
            logZ, _, _, cov = ising_exact(J, h)
            neg_F = -mean_field_free_energy(J, h, m_star)
            sign, logdet = np.linalg.slogdet(np.eye(n) - A)
            assert sign > 0
            ub = neg_F - 0.5 * d_val * float(np.sum(1.0 - m_star ** 2)) - 0.5 * float(logdet)
            max_fe_lo_viol = max(max_fe_lo_viol, neg_F - logZ - 1e-12)
            max_fe_hi_viol = max(max_fe_hi_viol, logZ - ub - 1e-12)

            if trial == 0:
                gap = glauber_spectral_gap(J, h)
                bench_rows.append({
                    "case": f"Ising_n{n}",
                    "span": spectral_span(J),
                    "cov_norm": float(np.linalg.eigvalsh(cov)[-1]),
                    "cov_ub": 1.0 / (1.0 - spectral_span(J)),
                    "glauber_gap": gap,
                    "gap_floor": 1.0 - spectral_span(J),
                    "logZ": logZ,
                    "fe_lo": neg_F,
                    "fe_hi": ub,
                })
            n_t4 += 1

    # Theorem 5.1: Coupling & Field Projective Stability + Magnetization Lipschitz Law
    rng5 = np.random.default_rng(202644)
    max_dh_viol = 0.0
    max_tv_hyp_viol = 0.0
    max_jef_viol = 0.0
    max_mag_lip_viol = 0.0
    n_t5 = 0

    for n in [4, 6, 8]:
        for _ in range(20):
            M1 = rng5.normal(scale=0.35, size=(n, n))
            J1 = 0.5 * (M1 + M1.T); np.fill_diagonal(J1, 0.0)
            J1 *= rng5.uniform(0.2, 0.8) / spectral_span(J1)
            M2 = rng5.normal(scale=0.2, size=(n, n))
            dJ = 0.5 * (M2 + M2.T); np.fill_diagonal(dJ, 0.0)
            J2 = J1 + dJ
            h1 = rng5.normal(scale=0.5, size=n)
            dh = rng5.normal(scale=0.3, size=n)
            h2 = h1 + dh

            _, mu1, m1, _ = ising_exact(J1, h1)
            _, mu2, _, _ = ising_exact(J2, h2)
            lr = np.log(mu2) - np.log(mu1)
            dh_exact = float(np.max(lr) - np.min(lr))
            d_ub = min(float(np.sum(np.abs(dJ))), 0.5 * n * spectral_span(dJ)) + 2.0 * float(np.sum(np.abs(dh)))
            max_dh_viol = max(max_dh_viol, dh_exact - d_ub - 1e-12)
            tv = 0.5 * float(np.sum(np.abs(mu1 - mu2)))
            jef = float(np.sum((mu1 - mu2) * np.log(mu1 / mu2)))
            max_tv_hyp_viol = max(max_tv_hyp_viol, tv - tanh(0.25 * dh_exact) - 1e-12)
            max_jef_viol = max(max_jef_viol, jef - dh_exact * tanh(0.25 * dh_exact) - 1e-12)

            # Magnetization Lipschitz law under field shift at fixed J1 (span < 1)
            _, _, m1_h2, _ = ising_exact(J1, h2)
            lip = 1.0 / (1.0 - spectral_span(J1))
            max_mag_lip_viol = max(max_mag_lip_viol, float(np.linalg.norm(m1_h2 - m1)) - lip * float(np.linalg.norm(dh)) - 1e-12)
            n_t5 += 1

    res = {
        "theorem_2_1": {
            "n_checks": n_t2,
            "max_cgf_viol": max_cgf_viol,
            "max_cov_viol": max_cov_viol,
            "max_kl_viol": max_kl_viol,
            "max_tv_viol": max_tv_viol,
        },
        "theorem_3_1": {
            "n_checks": n_t3,
            "max_gap_viol": max_gap_viol,
        },
        "theorem_4_1": {
            "n_checks": n_t4,
            "max_fe_lo_viol": max_fe_lo_viol,
            "max_fe_hi_viol": max_fe_hi_viol,
            "bench_rows": bench_rows,
        },
        "theorem_5_1": {
            "n_checks": n_t5,
            "max_dh_viol": max_dh_viol,
            "max_tv_hyp_viol": max_tv_hyp_viol,
            "max_jef_viol": max_jef_viol,
            "max_mag_lip_viol": max_mag_lip_viol,
        },
    }
    out = ROOT / "verification_results.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    verify_all()
