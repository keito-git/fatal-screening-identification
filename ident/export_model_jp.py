"""Build the (lambda,p)-grid model for Japan and save matrices for the convex solver (runs in the main python)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'ident'); from ident_lib import build, current_rule_vec
SRC = 'data_root/jp_mesh/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
key = ms.set_index(['iy', 'ix']).index
cnt = lambda col, yrs: cm[cm.year.isin(yrs)].groupby(['iy', 'ix'])[col].sum().reindex(key, fill_value=0).to_numpy()
T = 5; Yn = cnt('n', range(2019, 2024)); Yf = cnt('fatal', range(2019, 2024))
pmax = float(sys.argv[1]); k = 0.10
table = sys.argv[2] if len(sys.argv) > 2 else 'binned'
if table == 'full':   # no aggregation: every injury count is its own bin, fatal counts 0..4 exact (max observed = 4)
    edges = list(range(0, int(Yn.max()) + 2)) + [10**6]; M = build(Yn, Yf, T, edges, YF=5, nlam=int(sys.argv[3]) if len(sys.argv) > 3 else 80, pmax=pmax)
else:
    M = build(Yn, Yf, T, [0, 1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 200, 400, 10**6], pmax=pmax)
np.savez(f'ident/model_jp_pmax{pmax}' + ('_full' if table == 'full' else '') + '.npz', P=M['cell'], n=np.round(M['f'] * M['N']), rate=M['rate'],
         a=current_rule_vec(M, Yn, T, k), al=M['al'], ap=M['ap'], k=k)
print('saved', M['cell'].shape)
