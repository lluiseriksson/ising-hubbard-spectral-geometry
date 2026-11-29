"""Unit tests for all four theorems of Track T (ARR-2026-0EV4CG9NGD8M6948)."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_all import verify_all

RES = verify_all()


def test_theorem_2_1_hubbard_subgaussian_and_cov() -> None:
    t2 = RES["theorem_2_1"]
    assert t2["n_checks"] == 60
    assert t2["max_cgf_viol"] == 0.0
    assert t2["max_cov_viol"] == 0.0
    assert t2["max_kl_viol"] == 0.0
    assert t2["max_tv_viol"] == 0.0


def test_theorem_3_1_glauber_spectral_gap() -> None:
    t3 = RES["theorem_3_1"]
    assert t3["n_checks"] == 60
    assert t3["max_gap_viol"] == 0.0


def test_theorem_4_1_free_energy_sandwich() -> None:
    t4 = RES["theorem_4_1"]
    assert t4["n_checks"] == 60
    assert t4["max_fe_lo_viol"] == 0.0
    assert t4["max_fe_hi_viol"] == 0.0


def test_theorem_5_1_projective_and_lipschitz_stability() -> None:
    t5 = RES["theorem_5_1"]
    assert t5["n_checks"] == 60
    assert t5["max_dh_viol"] == 0.0
    assert t5["max_tv_hyp_viol"] == 0.0
    assert t5["max_jef_viol"] == 0.0
    assert t5["max_mag_lip_viol"] == 0.0
