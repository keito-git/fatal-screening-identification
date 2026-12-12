"""Mesh-level bootstrap CI of the Robbins (model-free) expected capture, T=5, k in {1,5,10}%, Japan, history 2019-2023.
Meshes are grouped by their (injury count, fatal count) history pair; a multinomial resample over meshes = multinomial over groups."""
import numpy as np, pandas as pd, json
SRC = 'data_root/jp_mesh/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
key = ms.set_index(['iy', 'ix']).index
cnt = lambda col, yrs: cm[cm.year.isin(yrs)].groupby(['iy', 'ix'])[col].sum().reindex(key, fill_value=0).to_numpy()
T = 5; Yn, Yf = cnt('n', range(2019, 2024)), cnt('fatal', range(2019, 2024))
g = pd.DataFrame({'n': Yn, 'f': Yf}).value_counts().reset_index(); g.columns = ['n', 'f', 'cnt']
N = len(Yn); rng = np.random.default_rng(20261211)

def capture(cnts, k):
    df = g.assign(c=cnts); byn = df.groupby('n').agg(m=('c', 'sum')); byn['sf'] = df.assign(x=df.f * df.c).groupby('n').x.sum()
    byn = byn[byn.m > 0]; ns = byn.index.to_numpy(); m = byn.m.to_numpy(float); sf = byn.sf.to_numpy(float)
    nxt = {y: i for i, y in enumerate(ns)}
    rate = np.array([(sf[nxt[y + 1]] / m[i]) / T if (y + 1) in nxt else 0.0 for i, y in enumerate(ns)])  # E[Yf|n=y+1] P(y+1)/(T P(y)) = sf(y+1)/(T m(y))
    o = np.argsort(-ns); left = k * m.sum(); cap = 0.0
    for i in o:
        take = min(m[i], left); cap += take * rate[i]; left -= take
        if left <= 0: break
    return cap / (m * rate).sum()

out = {}
for k in [0.01, 0.05, 0.10]:
    est = capture(g.cnt.to_numpy(), k)
    bs = [capture(rng.multinomial(N, g.cnt / N), k) for _ in range(300)]
    out[k] = dict(est=est, lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), sd=float(np.std(bs)))
    print(f'k={k:.2f}  Robbins {est:.3f}  95% CI [{out[k]["lo"]:.3f}, {out[k]["hi"]:.3f}]  sd {out[k]["sd"]:.4f}', flush=True)
json.dump(out, open('theory/robbins_bootstrap_jp.json', 'w'), indent=1)
