"""UK bivariate model for reviewer #14 (C-A in Great Britain). Y = all collisions 2023-2024 (T=2), F = fatal collisions,
units = 2-km (or 1-km) cells with >=1 collision in 2021-2022 (same universe as the main UK analysis).
Saves ident/model_jp_pmax{PMAX}_uk{SIZE}.npz (the 'jp' prefix only reuses run_cert_jp.py; the data are British).
Usage: python3 uk_abc/export_uk.py PMAX SIZE"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'ident'); from ident_lib import build, current_rule_vec
pmax, size = float(sys.argv[1]), int(sys.argv[2]); T, k = 2, 0.10
d = pd.read_csv('data_root/stats19_uk/dft-road-casualty-statistics-collision-last-5-years.csv',
                usecols=['collision_year', 'collision_severity', 'location_easting_osgr', 'location_northing_osgr'], low_memory=False)
d = d.dropna(subset=['location_easting_osgr', 'location_northing_osgr']); d['sev'] = d.collision_severity.astype(int)
d['cx'] = (d.location_easting_osgr // size).astype(int); d['cy'] = (d.location_northing_osgr // size).astype(int)
units = d[d.collision_year.between(2021, 2022)][['cx', 'cy']].drop_duplicates().set_index(['cx', 'cy']).index
cnt = lambda sub, yrs: sub[sub.collision_year.isin(yrs)].groupby(['cx', 'cy']).size().reindex(units, fill_value=0).to_numpy()
Yn = cnt(d, [2023, 2024]); Yf = cnt(d[d.sev == 1], [2023, 2024]); Z = cnt(d[d.sev == 1], [2025])
edges = list(range(0, int(Yn.max()) + 2)) + [10**6]
M = build(Yn, Yf, T, edges, YF=5, nlam=80, pmax=pmax)
np.savez(f'ident/model_jp_pmax{pmax}_uk{size}.npz', P=M['cell'], n=np.round(M['f'] * M['N']), rate=M['rate'],
         a=current_rule_vec(M, Yn, T, k), al=M['al'], ap=M['ap'], k=k)
np.savez(f'uk_abc/counts_uk{size}.npz', Yn=Yn, Yf=Yf, Z=Z)
print('units', len(units), 'P', M['cell'].shape, 'Yn max', Yn.max(), 'fatal hist', Yf.sum(), 'fatal 2025 in universe', Z.sum())
