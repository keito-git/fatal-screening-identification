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

`prep/02_layers.py` expects `data_root/jp_raw/accidents_ext.parquet`, one row per
crash from the NPA main records with columns `pref, severity, year, daynight,
acc_type, lat, lon` (latitude/longitude in decimal degrees; `severity` codes
the fatal outcome as in the NPA codebook).

## Pipeline

Run every script from the repository root.

1. `prep/01_roads.py`, `prep/02_layers.py`, `prep/03_master.py` — build the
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

## Environment

Python 3.11. See `requirements.txt`. The convex programs use CVXPY with the
Clarabel solver (SCS as a fallback).
