# Identification limits of crash records for fatal-crash screening

Code and result files for the manuscript
"Predictable Screening Performance, Uncertain Improvement Potential:
Identification Limits of Crash Records for Fatal-Crash Screening".

All input data are public. No data are redistributed here except derived
summary files in `results/` and `sim/jp_injury_counts_T5.npy`
(mesh-level five-year injury counts used as the simulation truth).

## Data sources (download yourself)

| Folder under `data_root/` | Source |
|---|---|
| `jp_raw/npa/honhyo_<year>.csv` | National Police Agency of Japan, traffic accident open data (main records, 2019–2024): https://www.npa.go.jp/publications/statistics/koutsuu/opendata/index_opendata.html |
| `jp_raw/gsi_rdcl/` | Geospatial Information Authority of Japan, road centre lines (vector tiles) |
| `estat_mesh2020/T001142/` | e-Stat, 2020 Population Census, 250-m mesh population |
| `jp_raw/census_r3/` | MLIT, 2021 road traffic census (link volumes) |
| `jp_raw/n03/` | MLIT National Land Numerical Information, administrative boundaries (N03, 2024) |
| `stats19_uk/dft-road-casualty-statistics-collision-last-5-years.csv` | UK Department for Transport, STATS19 road safety open data: https://www.gov.uk/government/statistics/road-safety-data |

`prep/00_load_accidents_ext.py` converts the NPA main records
(`honhyo_<year>.csv`) into `data_root/jp_raw/accidents_ext.parquet`, one row per
crash with decimal latitude and longitude; `prep/02_layers.py` reads this file.

## Pipeline

Run every script from the repository root.

1. `prep/00_load_accidents_ext.py`, `prep/01_roads.py`, `prep/02_layers.py`, `prep/03_master.py` — build the
   1,044,435 500-m meshes (meshes with a road or a resident population) and the
   mesh-by-year crash table.
2. `theory/robbins_check_jp.py`, `theory/robbins_bootstrap_jp.py`,
   `theory/robbins_check_uk.py` — model-free (Robbins-type) prediction of
   capture versus realized capture (Tables 3 and 4).
3. `ident/export_model_jp.py PMAX full` then `ident/run_cert_jp.py PMAX 3.841 _full`
   — NPMLE and profile-likelihood ranges (Table 5, Table 7). Requires
   `cvxpy` and `clarabel`.
4. `theory/data_needed_two_worlds.py` — expected likelihood-ratio statistic (Table 6).
5. `theory/counterexample_rho.py` — same reliability, different performance (Table 1).
6. `sim/sim_asymmetry.py 1` — coverage simulation (Appendix A).
7. `theory/surrogate_tradeoff_sim.py` — injury-count versus fatal-count rule (Appendix B).
8. `figures/fig1_overview.py`, `figures/fig2_two_worlds.py` — Figures 1 and 2.

## Reproducing the tables and figures of the current manuscript

Table and figure numbers below follow the current manuscript. They supersede the numbers in
the pipeline list above, in `revision2/README.md`, `revision3/README.md` and in script
docstrings, which refer to earlier versions. Copy the scripts of `revision2/` and `revision3/`
to the repository root (`revision3/` last, so that its versions win) and run them from the root.
The rule shares of current performance A use the corrected definition in `revision3/README.md`.

| Manuscript item | Steps |
|---|---|
| Table 1 | `theory/counterexample_rho.py` |
| Tables 3 and 4 | `theory/robbins_check_v2.py`; intervals: `theory/robbins_bootstrap_jp_v2.py` |
| Table 5 (Proposition 5, bound on B − A) | without a mixture model: `bopt/ba_bound.py {jp,jp2km,uk2000} [q]` (q = 0 gives the plug-in column); over the likelihood set: `bopt/ba_bound_wq.py _full_afix 5 30 0` (and `_uk2000_afix 2 45 3`); threshold classes: `bopt/check_threshold_wq.py TAG T YLO YHI` |
| Table 6 (ranges of A, C, C − A) | for PMAX in 0.05, 0.1, 0.2, 1.0: `ident/export_model_jp.py PMAX full`, `ident/fix_a.py _full 5 ident/model_jp_pmaxPMAX_full.npz`, `ident/run_cert_jp.py PMAX 3.841 _full_afix`. Finer fatal-share grid: `sens/sens_grid.py finep save`, `ident/fix_a.py _finep 5`, `ident/run_cert_jp.py 0.1 3.841 _finep_afix` |
| Figure 2 | `figures/fig2_two_worlds.py` (needs the PMAX = 0.1 run of Table 6, tag `_full_afix`) |
| Table 7 (A, B, C) | `uk_abc/export_uk.py PMAX SIZE`, then `uk_abc/abc_table_v2.py` |
| Table 8 (expected likelihood-ratio statistic) | `ident/export_asimov.py 0.1 T'` for T' = 5, 10, 20, then `ident/asimov_separation_afix.py` |
| Section 5.4, ten-year range on expected data | `ident/export_asimov.py 0.1 10`, then `ident/run_cert_jp.py 0.1 3.841 _asimovT10` (about 68 hours) |
| Table 9 (aggregated vs full table) | `ident/export_model_jp.py 1.0`, `ident/fix_a_agg.py 1.0`, `ident/run_cert_jp.py 1.0 3.841 _afix` |
| Table A.1 | `sim/sim_asymmetry.py 1` |
| Table A.2 | `sim2d/sim2d_coverage.py COND R0 R1 [N]` |
| Table A.3 | `bopt/ba_bound_sim.py WORLD NREP SEED` for WORLD in mle, gap_min, gap_max, spread |
| Table B.1 | `theory/surrogate_tradeoff_sim.py` |
| Table C.1 | `nonstat/lag_cov_v2.py`, `nonstat/sim_drift_v2.py` |
| Figure 1 | `figures/fig1_overview.py` (the map in panel (a) uses `data_root/jp_mesh/`; panels (b)–(d) are schematic) |

The result files of these runs are in `results/` (first version), `revision2/` and `revision3/results/` (current values).

## Environment

Python 3.11. See `requirements.txt`. The convex programs use CVXPY with the
Clarabel solver (SCS as a fallback).
