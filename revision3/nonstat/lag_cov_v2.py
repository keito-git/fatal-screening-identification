"""Non-stationarity diagnostics that use only data available at prediction time (external review 3, item 11).
(a) R(d) = mean over year pairs at lag d of E[c_t c_{t+d}] - 1, c_t = Y_t / mean(Y_t), over the HISTORY years 2019-2023 only
    (d = 1..4); the diagnostic is R(4)/R(1).
(b) In-history backtest: predict the 2023 capture from the 2019-2022 history (T=4) and compare with the realized 2023 capture,
    for the same-type rule and for the injury-to-fatal rule (this also checks the stability of the fatal share).
(c) Corrected Robbins prediction (robbins_fix_lib) of the 2024 capture from 2019-2023 vs realized 2024."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, 'theory'); from robbins_fix_lib import robbins_capture, rule_shares, s_of
SRC = 'data_root/jp_mesh/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
key = ms.set_index(['iy', 'ix']).index; k = 0.10
def realized(H, Z):
    ys, frac = rule_shares(H, k); return float((s_of(H, ys, frac) * Z).sum() / Z.sum())
yr = lambda col, y: cm[cm.year == y].groupby(['iy', 'ix'])[col].sum().reindex(key, fill_value=0).to_numpy().astype(int)
F = {y: yr('fatal', y) for y in range(2019, 2025)}
out = {}
for col in ['n', 'ped', 'vv', 'sv', 'night', 'fatal']:
    Y = {y: yr(col, y) for y in range(2019, 2025)}
    c = {y: Y[y] / Y[y].mean() for y in Y}
    R = {d: float(np.mean([np.mean(c[t] * c[t + d]) - 1 for t in range(2019, 2024 - d)])) for d in range(1, 5)}
    H4 = sum(Y[y] for y in range(2019, 2023)); H5 = sum(Y[y] for y in range(2019, 2024))
    o = dict(R_hist=R, R4_over_R1=R[4] / R[1],
             back_pred=robbins_capture(H4, H4, k), back_real=realized(H4, Y[2023]),
             pred2024=robbins_capture(H5, H5, k), real2024=realized(H5, Y[2024]))
    if col == 'n':
        F4 = sum(F[y] for y in range(2019, 2023)); F5 = sum(F[y] for y in range(2019, 2024))
        o.update(inj_to_fatal_back_pred=robbins_capture(H4, F4, k), inj_to_fatal_back_real=realized(H4, F[2023]),
                 inj_to_fatal_pred2024=robbins_capture(H5, F5, k), inj_to_fatal_real2024=realized(H5, F[2024]))
    out[col] = o; print(col, json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in o.items() if a != 'R_hist'}), flush=True)
json.dump(out, open('nonstat/lag_cov_v2.json', 'w'), indent=1)
