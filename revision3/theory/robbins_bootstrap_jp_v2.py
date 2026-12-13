"""Mesh bootstrap CI of the corrected Robbins capture (robbins_fix_lib logic on the (n, f) group table), T=5, Japan."""
import numpy as np, pandas as pd, json
D = np.load('bopt/jp_counts.npz'); Yn, Yf = D['Yn'], D['Yf']; N = len(Yn)
g = pd.DataFrame({'n': Yn, 'f': Yf}).value_counts().reset_index(); g.columns = ['n', 'f', 'cnt']
gn, gf = g.n.to_numpy(), g.f.to_numpy(); rng = np.random.default_rng(20261213)
def capture(c, k):
    o = np.argsort(-gn); left = k * c.sum(); ystar, frac = gn.min(), 1.0
    byn = pd.Series(c).groupby(gn).sum().sort_index(ascending=False)
    for y, m in byn.items():
        if m >= left: ystar, frac = y, left / m; break
        left -= m
    s = np.where(gn - 1 > ystar, 1.0, np.where(gn - 1 == ystar, frac, 0.0))
    return float((c * gf * s).sum() / (c * gf).sum())
out = {}
for k in [0.01, 0.05, 0.10]:
    est = capture(g.cnt.to_numpy().astype(float), k)
    bs = [capture(rng.multinomial(N, g.cnt / N).astype(float), k) for _ in range(1000)]
    out[k] = dict(est=est, lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), sd=float(np.std(bs)))
    print(k, {a: round(b, 4) for a, b in out[k].items()}, flush=True)
json.dump(out, open('theory/robbins_bootstrap_jp_v2.json', 'w'), indent=1)
