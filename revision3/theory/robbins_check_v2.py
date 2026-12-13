"""Re-run of the Japanese (2024 target) and British (2025 target) prediction tables with the corrected Robbins
capture of robbins_fix_lib. Realized capture uses the same rule definition as before."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, 'theory'); from robbins_fix_lib import robbins_capture

def realized(Y, tgt, k):
    ys, Ny = np.unique(Y, return_counts=True); left = k * len(Y); cap = 0.0
    for y, c in zip(ys[::-1], Ny[::-1]):
        sel = Y == y; take = min(c, left); cap += tgt[sel].sum() * take / c; left -= take
        if left <= 0: break
    return cap / tgt.sum()

out = {'jp': [], 'uk': []}
SRC = 'data_root/jp_mesh/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
key = ms.set_index(['iy', 'ix']).index
cnt = lambda col, yrs: cm[cm.year.isin(yrs)].groupby(['iy', 'ix'])[col].sum().reindex(key, fill_value=0).to_numpy()
fut = cnt('fatal', [2024])
for T in [1, 3, 5]:
    hist = range(2024 - T, 2024); Yn, Yf = cnt('n', hist), cnt('fatal', hist)
    for k in [0.01, 0.05, 0.10]:
        r = dict(T=T, k=k, inj_pred=robbins_capture(Yn, Yf, k), inj_real=realized(Yn, fut, k),
                 fat_pred=robbins_capture(Yf, Yf, k), fat_real=realized(Yf, fut, k))
        out['jp'].append(r); print('JP', {a: (round(b * 100, 1) if isinstance(b, float) and b < 1.01 and a not in ('k',) else b) for a, b in r.items()}, flush=True)
d = pd.read_csv('data_root/stats19_uk/dft-road-casualty-statistics-collision-last-5-years.csv',
                usecols=['collision_year', 'collision_severity', 'location_easting_osgr', 'location_northing_osgr'], low_memory=False)
d = d.dropna(subset=['location_easting_osgr', 'location_northing_osgr']); d['sev'] = d.collision_severity.astype(int)
for size in [1000, 2000]:
    d['cx'] = (d.location_easting_osgr // size).astype(int); d['cy'] = (d.location_northing_osgr // size).astype(int)
    units = d[d.collision_year.between(2021, 2022)][['cx', 'cy']].drop_duplicates().set_index(['cx', 'cy']).index
    c2 = lambda sv, yrs: d[d.sev.isin(sv) & d.collision_year.isin(yrs)].groupby(['cx', 'cy']).size().reindex(units, fill_value=0).to_numpy()
    Hall = c2([1, 2, 3], [2023, 2024])
    for tname, sv in [('fatal', [1]), ('KSI', [1, 2])]:
        Hsub = c2(sv, [2023, 2024]); f25 = c2(sv, [2025])
        for k in [0.05, 0.10]:
            r = dict(size=size, target=tname, k=k, all_pred=robbins_capture(Hall, Hsub, k), all_real=realized(Hall, f25, k),
                     own_pred=robbins_capture(Hsub, Hsub, k), own_real=realized(Hsub, f25, k))
            out['uk'].append(r); print('UK', {a: (round(b * 100, 1) if isinstance(b, float) and a != 'k' else b) for a, b in r.items()}, flush=True)
json.dump(out, open('theory/robbins_check_v2.json', 'w'), indent=1)
