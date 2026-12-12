"""Non-stationarity diagnostic (reviewer #12), Japan meshes, crash types n/ped/vv/sv/night.
(a) Relative between-year moment R(d) = mean over year pairs at lag d of E[c_t c_{t+d}] - 1 with c_t = Y_t / mean(Y_t)
    (year effects cancel). Stationary relative risks give R(d) constant in d.
(b) Robbins prediction of the 2024 capture of the top-10% count rule (history 2019-2023, same crash type) vs realized."""
import json, numpy as np, pandas as pd
SRC = 'data_root/jp_mesh/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
key = ms.set_index(['iy', 'ix']).index; N = len(key); k = 0.10; T = 5
out = {}
for col in ['n', 'ped', 'vv', 'sv', 'night', 'fatal']:
    Y = {y: cm[cm.year == y].groupby(['iy', 'ix'])[col].sum().reindex(key, fill_value=0).to_numpy().astype(float) for y in range(2019, 2025)}
    c = {y: Y[y] / Y[y].mean() for y in Y}
    R = {d: float(np.mean([np.mean(c[t] * c[t + d]) - 1 for t in range(2019, 2025 - d)])) for d in range(1, 6)}
    H = sum(Y[y] for y in range(2019, 2024)).astype(int); Z = Y[2024]
    m = np.bincount(H).astype(float); sf = np.bincount(H, weights=sum(Y[y] for y in range(2019, 2024)))
    # Robbins: E[Z | H=h] * m(h) = (h+1)/T * m(h+1) / ... per year: rate(h) = (h+1) m(h+1) / (T m(h))
    rate = np.zeros(len(m)); rate[:-1] = np.arange(1, len(m)) * m[1:] / np.maximum(m[:-1], 1) / T
    left = k * N; s = np.zeros(len(m))
    for h in range(len(m) - 1, -1, -1):
        if left <= 0: break
        t = min(m[h], left); s[h] = t / m[h] if m[h] else 0; left -= t
    pred = float((s * m * rate).sum() / (m * rate).sum())
    real = float((s[H] * Z).sum() / Z.sum())
    out[col] = dict(R=R, R5_over_R1=R[5] / R[1], pred=pred, real=real, diff_pt=100 * (real - pred), total_2024=float(Z.sum()))
    print(col, json.dumps(out[col]), flush=True)
json.dump(out, open('nonstat/lag_cov.json', 'w'), indent=1)
