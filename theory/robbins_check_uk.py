"""Robbins (model-free) expected capture vs realized 2025 capture, UK STATS19.
Universe = grid cells with any collision in 2021-2022 (defined before the history window); history 2023-2024 (T=2); target 2025.
Own history: rank by own-severity count. Surrogate: rank by all-collision count, target fatal or KSI (thinning identity)."""
import json, numpy as np, pandas as pd
d = pd.read_csv('data_root/stats19_uk/dft-road-casualty-statistics-collision-last-5-years.csv',
                usecols=['collision_year', 'collision_severity', 'location_easting_osgr', 'location_northing_osgr'], low_memory=False)
d = d.dropna(subset=['location_easting_osgr', 'location_northing_osgr']); d['sev'] = d.collision_severity.astype(int)
T = 2

def realized(Y, tgt, k):
    ys, Ny = np.unique(Y, return_counts=True); left = k * len(Y); cap = 0.0
    for y, c in zip(ys[::-1], Ny[::-1]):
        sel = Y == y; take = min(c, left); cap += tgt[sel].sum() * take / c; left -= take
        if left <= 0: break
    return cap / tgt.sum()

def robbins(Y, rate_of, k):
    ys, Ny = np.unique(Y, return_counts=True); rate = np.array([rate_of(y) for y in ys]); left = k * len(Y); cap = 0.0
    for i in np.argsort(-ys):
        take = min(Ny[i], left); cap += take * rate[i]; left -= take
        if left <= 0: break
    return cap / (Ny * rate).sum()

out = []
for size in [1000, 2000]:
    d['cx'] = (d.location_easting_osgr // size).astype(int); d['cy'] = (d.location_northing_osgr // size).astype(int)
    units = d[d.collision_year.between(2021, 2022)][['cx', 'cy']].drop_duplicates().set_index(['cx', 'cy']).index
    cnt = lambda sv, yrs: d[d.sev.isin(sv) & d.collision_year.isin(yrs)].groupby(['cx', 'cy']).size().reindex(units, fill_value=0).to_numpy()
    Hall = cnt([1, 2, 3], [2023, 2024])
    for tname, sv in [('fatal', [1]), ('KSI', [1, 2])]:
        Hsub = cnt(sv, [2023, 2024]); fut = cnt(sv, [2025])
        pAll = pd.Series(Hall).value_counts(); ESub = pd.Series(Hsub).groupby(Hall).mean(); pSub = pd.Series(Hsub).value_counts()
        sur = lambda y: ESub.get(y + 1, 0.0) * pAll.get(y + 1, 0) / (T * pAll[y])
        own = lambda y: (y + 1) * pSub.get(y + 1, 0) / (T * pSub[y])
        for k in [0.05, 0.10]:
            r = dict(size=size, target=tname, k=k, units=len(units),
                     surrogate_robbins=robbins(Hall, sur, k), surrogate_realized=realized(Hall, fut, k),
                     own_robbins=robbins(Hsub, own, k), own_realized=realized(Hsub, fut, k))
            out.append(r)
            print(f'{size}m {tname:5s} k={k:.2f}  all-history->target: Robbins {r["surrogate_robbins"]:.3f} realized {r["surrogate_realized"]:.3f} | '
                  f'own history: Robbins {r["own_robbins"]:.3f} realized {r["own_realized"]:.3f}', flush=True)
json.dump(out, open('theory/robbins_check_uk.json', 'w'), indent=1)
