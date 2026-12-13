# Analyses added in the third revision

Run every script from the repository root, as in `revision2/`. Raw data go under `data_root/`.

**Correction.** Earlier versions defined the selection share of the count rule only at counts observed in the
history, so counts above the threshold that no unit had received a share of 0. This understated the current
performance A. `theory/robbins_fix_lib.py` and `ident/ident_lib.py` (`rule_threshold`, `current_rule_vec_v2`)
give the corrected share: 1 above the threshold count, the tie fraction at it, 0 below.

| Script | Purpose | Manuscript |
|---|---|---|
| `theory/robbins_fix_lib.py`, `robbins_check_v2.py` | corrected predicted vs realized capture | Tables 3 and 4 |
| `theory/robbins_bootstrap_jp_v2.py` | bootstrap intervals of the predicted capture | Section 5.2 |
| `ident/fix_a.py TAG` | rewrite the current-rule vector `a` of a saved model with the corrected shares (`*_afix.npz`) | all ranges |
| `bopt/ba_bound.py {jp,jp2km,uk2000} [q]` | bound on B − A without a mixture model (q = 0 gives the plug-in) | Table "gain B − A" |
| `bopt/ba_bound_wq.py TAG T [YE] [WINDOW]` | certified bound on B − A over the profile-likelihood set | Table "gain B − A" |
| `bopt/crossfit_B_v2.py TAG COUNTS` | cross-fitted history-based rule, realized captures | Section 5.3 |
| `uk_abc/abc_table_v2.py` | A, B, C under the estimate and the range-end distributions | Table "A, B, C" |
| `jp2km/export_jp2km.py` | Japanese data in the British design (2 km, T = 2) | Sections 5.1, 5.3 |
| `nonstat/lag_cov_v2.py`, `sim_drift_v2.py` | history-only drift checks, drift simulation | Appendix C |
| `sens/sens_grid.py lam158p save` | grid with 158 rate points and the finer fatal-share grid | Limitations |
