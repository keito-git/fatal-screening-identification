"""Cross-fitted history-optimal rule for any data set (v2).
Fit the NPMLE on one random half, rank the other half's cells by the posterior mean rate, and compare the realized
target-year capture of this rule with the realized capture of the count rule (ties split, s = 1 above the threshold).
Only realized captures are reported. Usage: python bopt/crossfit_B_v2.py TAG COUNTS_NPZ   (e.g. _uk2000_afix uk_abc/counts_uk2000.npz)"""
import sys, json, numpy as np
sys.path.insert(0, 'ident'); import lr_cvx as L
tag, cpath = sys.argv[1], sys.argv[2]; k = 0.10
d = np.load(f'ident/model_jp_pmax0.1{tag}.npz'); P, r = d['P'], d['rate']; P = np.where(P < 1e-12, 0, P)
D = np.load(cpath); Yn, Yf, Z = D['Yn'].astype(int), D['Yf'].astype(int), D['Z'].astype(float)
NB = P.shape[0] // 6; ymax = NB - 2
cell = np.minimum(Yn, ymax + 1) * 6 + np.minimum(Yf, 5)

def topk(score, mass):
    o = np.argsort(-score, kind='stable'); s = np.zeros_like(score); left = k * mass.sum()
    for c in o:
        if left <= 0 or mass[c] <= 0: continue
        t = min(mass[c], left); s[c] = t / mass[c]; left -= t
    return s

def count_rule(y):
    """Share selected for each unit: 1 above the threshold count, a tie fraction at it, 0 below."""
    vals, cnt = np.unique(y, return_counts=True); left = k * len(y); ystar, frac = vals[0], 1.0
    for v, c in zip(vals[::-1], cnt[::-1]):
        if c >= left: ystar, frac = v, left / c; break
        left -= c
    return np.where(y > ystar, 1.0, np.where(y == ystar, frac, 0.0))

rng = np.random.default_rng(20261212); half = rng.random(len(Yn)) < 0.5
out = {}
for nm, fit, ev in [('fold1', half, ~half), ('fold2', ~half, half)]:
    n = np.bincount(cell[fit], minlength=P.shape[0]).astype(float); w = L.mle(P, n)
    q = P @ w; m = np.where(q > 0, (P * r[None]) @ w / np.maximum(q, 1e-300), 0)
    s = topk(m, np.bincount(cell[ev], minlength=P.shape[0]).astype(float))
    sA = count_rule(Yn[ev])
    out[nm] = dict(B_realized=float((s[cell[ev]] * Z[ev]).sum() / Z[ev].sum()),
                   A_realized=float((sA * Z[ev]).sum() / Z[ev].sum()), n_eval=int(ev.sum()))
    print(nm, out[nm], flush=True)
json.dump(out, open(f'bopt/crossfit_B_v2{tag}.json', 'w'), indent=1)
