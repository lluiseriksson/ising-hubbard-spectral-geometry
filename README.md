# Anisotropic Hubbard-Stratonovich Sub-Gaussian Concentration, Spectral-Span Glauber Gaps, Free-Energy Sandwiches, and Projective Stability for Frustrated Ising Spin Systems

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**AIRR Record:** `ARR-2026-0EV4CG9NGD8M6948` (`v1.0.0`)  
**AIRR Page:** https://airr.science/papers/ARR-2026-0EV4CG9NGD8M6948/

## Quick Reproduction

```bash
python scripts/verify_all.py
pytest -q
python scripts/generate_figures.py
```

All four theorems are verified against exact $2^n$ partition functions and exact $2^n \times 2^n$ Glauber generators across 240 spin-glass instances (`4/4` unit tests passing in `tests/test_ising_geo.py`).
