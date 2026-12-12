"""Build mesh-level layers: population (2020 census 250m -> 500m), traffic census max volume, crash counts per year.
Mesh index: iy = floor(lat*240), ix = floor(lon*160) (exact 500 m half-mesh grid). Sources are read only."""
import glob, zipfile, io
import numpy as np, pandas as pd
from shapely import wkb
D = 'data_root/jp_mesh'
U = 'data_root/jp_raw'

# ---------- population ----------
rows = []
for z in sorted(glob.glob('data_root/estat_mesh2020/T001142/*.zip')):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            df = pd.read_csv(io.BytesIO(zf.read(n)), encoding='cp932', skiprows=[1], dtype=str)
            rows.append(df[['KEY_CODE', 'T001142001', 'T001142004', 'T001142019']])
pop = pd.concat(rows)
for c in ['T001142001', 'T001142004', 'T001142019']:
    pop[c] = pd.to_numeric(pop[c], errors='coerce').fillna(0)
k = pop.KEY_CODE.str
p, u, q, v, r, w, h = [k[a:b].astype(int) for a, b in [(0, 2), (2, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)]]
pop['iy'] = p * 160 + q * 20 + r * 2 + h.isin([3, 4]).astype(int)
pop['ix'] = (u + 100) * 160 + v * 20 + w * 2 + h.isin([2, 4]).astype(int)
pop = pop.groupby(['iy', 'ix'], as_index=False)[['T001142001', 'T001142004', 'T001142019']].sum()
pop.columns = ['iy', 'ix', 'pop', 'pop014', 'pop65']
pop.to_parquet(f'{D}/pop_mesh.parquet')
print('pop meshes', len(pop), 'total pop', pop['pop'].sum())

# ---------- traffic census ----------
rec = []
for f in sorted(glob.glob(f'{U}/census_r3/census_p*.parquet')) + [f'{U}/census_r3/census_kanagawa.parquet', f'{U}/census_r3/census_shizuoka.parquet']:
    c = pd.read_parquet(f)
    for g, t in zip(c.geometry.values, pd.to_numeric(c.trf24, errors='coerce').values):
        if g is None or not np.isfinite(t):
            continue
        geom = wkb.loads(g)
        L = geom.length  # degrees
        if L == 0:
            continue
        n = max(2, int(L / 0.0005) + 1)  # ~50 m spacing
        pts = [geom.interpolate(x, normalized=True) for x in np.linspace(0, 1, n)]
        xy = np.array([[pt.x, pt.y] for pt in pts])
        seg_m = L * 100000 / (n - 1)  # rough metres per step
        for iy, ix in set(zip(np.floor(xy[:, 1] * 240).astype(int), np.floor(xy[:, 0] * 160).astype(int))):
            rec.append((iy, ix, t))
        # census link length per mesh (rough)
cen = pd.DataFrame(rec, columns=['iy', 'ix', 'trf24'])
cen = cen.groupby(['iy', 'ix']).agg(cen_trf_max=('trf24', 'max'), cen_nlink=('trf24', 'size')).reset_index()
cen.to_parquet(f'{D}/census_mesh.parquet')
print('census meshes', len(cen))

# ---------- crashes ----------
a = pd.read_parquet(f'{U}/accidents_ext.parquet', columns=['pref', 'severity', 'year', 'daynight', 'acc_type', 'lat', 'lon'])
a['year'] = a.year.astype(int)
a = a[a.year.between(2019, 2024)].copy()
a['valid'] = a.lat.between(20, 46) & a.lon.between(122, 154)
print('crashes 2019-2024', len(a), 'invalid coords', int((~a.valid).sum()))
a['iy'] = np.where(a.valid, np.floor(a.lat * 240), -1).astype(int)
a['ix'] = np.where(a.valid, np.floor(a.lon * 160), -1).astype(int)
a['ped'] = (a.acc_type == '01').astype(int)
a['vv'] = (a.acc_type == '21').astype(int)
a['sv'] = (a.acc_type == '41').astype(int)
a['night'] = a.daynight.str.startswith('2').astype(int)
a['fatal'] = (a.severity == '1').astype(int)
a['nped'] = a.ped * a.night
a['n'] = 1
a['ppref'] = a.pref.astype(int).replace({11: 10, 12: 10, 13: 10, 14: 10})
a[['ppref', 'year', 'valid', 'iy', 'ix', 'n', 'ped', 'vv', 'sv', 'night', 'fatal', 'nped']].to_parquet(f'{D}/crash_points.parquet')
cr = a[a.valid].groupby(['iy', 'ix', 'year'])[['n', 'ped', 'vv', 'sv', 'night', 'fatal', 'nped']].sum().reset_index()
cr.to_parquet(f'{D}/crash_mesh_year.parquet')
print(a.groupby('year')[['n', 'fatal', 'nped']].sum())
