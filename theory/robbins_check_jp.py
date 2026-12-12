"""Proposition check: the expected capture of a count-ranking rule is a Robbins (empirical-Bayes) functional of the
OBSERVED count distribution, so it needs no estimate of the latent rate distribution G.
Own history:  E[lam | Y=y]      = (y+1) P(Y=y+1) / (T P(Y=y))
Surrogate:    E[lam p | Yn=y]   = E[Yf | Yn=y+1] P(Yn=y+1) / (T P(Yn=y))   (thinning model Yf|Yn ~ Bin(Yn,p))
Compare with the realized 2024 capture and the NPMLE-based value."""
import numpy as np, pandas as pd, json
SRC = 'data_root/jp_mesh/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); ms = pd.read_parquet(SRC + 'meshes.parquet', columns=['iy', 'ix'])
key = ms.set_index(['iy', 'ix']).index
cnt = lambda col, yrs: cm[cm.year.isin(yrs)].groupby(['iy', 'ix'])[col].sum().reindex(key, fill_value=0).to_numpy()

def robbins_capture(Y, cond_num, T, k):
    """Y: ranking counts per unit; cond_num(y) -> E[future rate | Y=y] (Robbins). Ties split pro rata."""
    N = len(Y); ys, Ny = np.unique(Y, return_counts=True); order = np.argsort(-ys)
    rate = np.array([cond_num(y) for y in ys]); total = (Ny * rate).sum()
    left, cap = k * N, 0.0
    for i in order:
        take = min(Ny[i], left); cap += take * rate[i]; left -= take
        if left <= 0: break
    return cap / total

def realized(Y, target, k):
    N = len(Y); thr_n = k * N; ys, Ny = np.unique(Y, return_counts=True); cap = 0.0; left = thr_n
    for y in ys[::-1]:
        sel = Y == y; take = min(Ny[ys == y][0], left); cap += target[sel].sum() * take / sel.sum(); left -= take
        if left <= 0: break
    return cap / target.sum()

out = {}
for T in [1, 3, 5]:
    hist = range(2024 - T, 2024)
    Yn, Yf = cnt('n', hist), cnt('fatal', hist); fut = cnt('fatal', [2024])
    pY = pd.Series(Yn).value_counts(); EYf = pd.Series(Yf).groupby(Yn).mean()
    pF = pd.Series(Yf).value_counts()
    sur = lambda y: EYf.get(y + 1, 0.0) * pY.get(y + 1, 0) / (T * pY[y])
    own = lambda y: (y + 1) * pF.get(y + 1, 0) / (T * pF[y])
    for k in [0.01, 0.05, 0.10]:
        r = dict(surrogate_robbins=robbins_capture(Yn, sur, T, k), surrogate_realized2024=realized(Yn, fut, k),
                 own_robbins=robbins_capture(Yf, own, T, k), own_realized2024=realized(Yf, fut, k))
        out[f'T{T}_k{k}'] = r
        print(f'T={T} k={k:.2f}  injury-history: Robbins {r["surrogate_robbins"]:.3f} realized {r["surrogate_realized2024"]:.3f} | '
              f'fatal-history: Robbins {r["own_robbins"]:.3f} realized {r["own_realized2024"]:.3f}')
json.dump(out, open('theory/robbins_check_jp.json', 'w'), indent=1)
