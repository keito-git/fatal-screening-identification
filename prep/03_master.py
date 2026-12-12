"""Target mesh set, prefecture assignment (N03 point-in-polygon on mesh centroid; nearest assigned mesh as fallback),
and feature/label tables for the rolling windows."""
import glob
import numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
D = 'data_root/jp_mesh'
U = 'data_root/jp_raw'
roads = pd.read_parquet(f'{D}/roads_mesh.parquet').drop(columns='key')
pop = pd.read_parquet(f'{D}/pop_mesh.parquet')
cen = pd.read_parquet(f'{D}/census_mesh.parquet')
m = roads.merge(pop, on=['iy', 'ix'], how='outer').fillna(0)
m = m[(m['pop'] > 0) | (m['len_all'] > 0)].reset_index(drop=True)
m = m.merge(cen, on=['iy', 'ix'], how='left').fillna({'cen_trf_max': 0, 'cen_nlink': 0})
m['lat'] = (m.iy + 0.5) / 240; m['lon'] = (m.ix + 0.5) / 160
print('target meshes', len(m))

# prefecture by N03
polys = []
for f in sorted(glob.glob(f'{U}/n03/n03_*/N03-20240101_??.shp') + [f'{U}/n03/N03-20240101_14.shp']):
    g = gpd.read_file(f, columns=['N03_007'])
    g['jis'] = int(f[-6:-4])
    polys.append(g[['jis', 'geometry']])
P = gpd.GeoDataFrame(pd.concat(polys, ignore_index=True), crs=polys[0].crs)
pts = gpd.GeoDataFrame(m[['iy', 'ix']], geometry=gpd.points_from_xy(m.lon, m.lat), crs=P.crs)
j = gpd.sjoin(pts, P, how='left', predicate='within')
j = j[~j.index.duplicated()]
m['jis'] = j['jis'].values
miss = m.jis.isna()
print('centroid outside N03 polygons', int(miss.sum()))
t = cKDTree(np.c_[m.loc[~miss, 'iy'], m.loc[~miss, 'ix'] * 1.0])
_, idx = t.query(np.c_[m.loc[miss, 'iy'], m.loc[miss, 'ix'] * 1.0])
m.loc[miss, 'jis'] = m.loc[~miss, 'jis'].values[idx]
m['jis'] = m.jis.astype(int)
m.to_parquet(f'{D}/meshes.parquet')
print(m.groupby('jis').size().describe())

# crash windows
cr = pd.read_parquet(f'{D}/crash_mesh_year.parquet')
key = pd.MultiIndex.from_frame(m[['iy', 'ix']])
cats = ['n', 'ped', 'vv', 'sv', 'night', 'fatal', 'nped']
def year_tab(y):
    c = cr[cr.year == y].set_index(['iy', 'ix'])[cats]
    return c.reindex(key).fillna(0).values
Y = {y: year_tab(y) for y in range(2019, 2025)}
ix_of = {(a, b): i for i, (a, b) in enumerate(zip(m.iy.values, m.ix.values))}
iy_a, ix_a = m.iy.values, m.ix.values

def neigh_sum(v, r_in, r_out):
    """sum of v over meshes with Chebyshev distance in (r_in, r_out]"""
    s = pd.Series(v, index=pd.MultiIndex.from_arrays([iy_a, ix_a]))
    tot = np.zeros(len(v))
    for dy in range(-r_out, r_out + 1):
        for dx in range(-r_out, r_out + 1):
            if max(abs(dy), abs(dx)) <= r_in:
                continue
            k = pd.MultiIndex.from_arrays([iy_a + dy, ix_a + dx])
            tot += s.reindex(k).fillna(0).values
    return tot

static = m[['pop', 'pop014', 'pop65', 'len_all', 'len_w13', 'len_w55', 'len_natpref', 'len_hwy', 'n_seg', 'len_foot', 'cen_trf_max', 'cen_nlink']].copy()
static['pop_n3'] = neigh_sum(m['pop'].values, 0, 1)
static['road_n3'] = neigh_sum(m['len_all'].values, 0, 1)
for name, years, ylab in [('train', range(2019, 2023), 2023), ('test', range(2020, 2024), 2024)]:
    W = sum(Y[y] for y in years)
    F = pd.DataFrame(W, columns=[f'w_{c}' for c in cats])
    for l, y in enumerate(reversed(list(years)), 1):
        F[f'lag{l}_n'] = Y[y][:, 0]
    F['nb3_n'] = neigh_sum(W[:, 0], 0, 1)
    F['nb3_ped'] = neigh_sum(W[:, 1], 0, 1)
    F['nb3_night'] = neigh_sum(W[:, 4], 0, 1)
    F['nb5_n'] = neigh_sum(W[:, 0], 1, 2)
    F = pd.concat([F, static.reset_index(drop=True)], axis=1)
    for i, c in enumerate(cats):
        F[f'y_{c}'] = Y[ylab][:, i]
    F.to_parquet(f'{D}/feat_{name}.parquet')
    print(name, F.shape, 'label>0 share', (F.y_n > 0).mean(), 'label crashes', F.y_n.sum())
