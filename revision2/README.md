# Analyses added in the second revision

Run every script from the repository root (so that `ident/` is importable and outputs land in
`bopt/`, `sens/`, `nonstat/`, `uk_abc/`, `sim2d/` at the root; create these folders first).
The convex steps need `cvxpy` and `clarabel` (see `requirements.txt`).

| Script | Purpose | Manuscript |
|---|---|---|
| `revision2/prep/make_jp_counts.py` | mesh-level counts 2019–2023 / 2024 → `bopt/jp_counts.npz` | inputs |
| `revision2/bopt/compute_B.py`, `crossfit_B.py` | best history-based capture B, cross-fitted rule | Table "A, B, C" |
| `revision2/bopt/uncertainty_A.py` | prefecture block bootstrap, predictive interval of realized capture | Section 6.1 |
| `revision2/ident/export_asimov.py PMAX T'` | expected-data model for a T'-year history | Table 6 |
| `revision2/ident/asimov_separation.py` | expected-data likelihood-ratio statistics | Table 6 |
| `revision2/sens/sens_grid.py VARIANT [save]` | nested grid refinements (finer p, 158/314 rate points, 2× rate cap) | Robustness |
| `revision2/nonstat/sim_drift.py`, `lag_cov.py` | year effect vs unit drift; lag-moment check by crash type | Appendix C |
| `revision2/uk_abc/export_uk.py PMAX SIZE`, `abc_point.py TAG` | British bivariate model and A, B, C | Section 5 |
| `revision2/sim2d/sim2d_coverage.py COND R0 R1 [N]` | bivariate coverage simulation | Appendix A |
| `revision2/figures/fig2_two_worlds.py` | Figure 2 | Figure 2 |

The expected-data statistics of Table 6 are `2 N KL(P_T'(G_true) || P_T'(G_alt))` evaluated with the
matrices written by `export_asimov.py` and the range-end distributions saved by `ident/run_cert_jp.py`.
