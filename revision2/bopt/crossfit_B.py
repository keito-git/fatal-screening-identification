"""Cross-fitted estimate of the history-optimal capture: rank cells by the NPMLE posterior mean fitted on one half,
evaluate the fixed rule on the other half with the generalized identity E[r h(Y,F)] = E[F h(Y-1,F-1)]/T, and with 2024."""
import sys, json, numpy as np
sys.path.insert(0, 'ident'); import lr_cvx as L
pmax = sys.argv[1] if len(sys.argv) > 1 else '0.1'; k = 0.10
d = np.load(f'ident/model_jp_pmax{pmax}_full.npz'); P, r = d['P'], d['rate']; P = np.where(P < 1e-12, 0, P)
D = np.load('bopt/jp_counts.npz'); Yn, Yf, Z = D['Yn'], D['Yf'], D['Z']
NB = P.shape[0] // 6; ymax = NB - 2
cell = np.minimum(Yn, ymax + 1) * 6 + np.minimum(Yf, 5)
cm1 = np.where(Yf > 0, np.minimum(np.maximum(Yn - 1, 0), ymax + 1) * 6 + np.minimum(np.maximum(Yf - 1, 0), 5), -1)
def topk(score, mass):
    o = np.argsort(-score, kind='stable'); s = np.zeros_like(score); left = k * mass.sum()
    for c in o:
        if left <= 0 or mass[c] <= 0: continue
        t = min(mass[c], left); s[c] = t / mass[c]; left -= t
    return s
rng = np.random.default_rng(20261212); half = rng.random(len(Yn)) < 0.5
out = {}
for nm, fit, ev in [('fold1', half, ~half), ('fold2', ~half, half)]:
    n = np.bincount(cell[fit], minlength=P.shape[0]).astype(float); w = L.mle(P, n)
    q = P @ w; m = np.where(q > 0, (P * r[None]) @ w / np.maximum(q, 1e-300), 0)
    s = topk(m, np.bincount(cell[ev], minlength=P.shape[0]).astype(float))
    rob = float((Yf[ev] * np.where(cm1[ev] >= 0, s[np.maximum(cm1[ev], 0)], 0)).sum() / Yf[ev].sum())
    # injury-count rule on the evaluation half for reference
    vals, cnt = np.unique(Yn[ev], return_counts=True); sy = {}; left = k * ev.sum()
    for v, c in zip(vals[::-1], cnt[::-1]):
        if left <= 0: break
        t = min(c, left); sy[v] = t / c; left -= t
    sA = np.array([sy.get(v, 0.0) for v in Yn[ev]]); sAm1 = np.array([sy.get(v - 1, 0.0) if f > 0 else 0.0 for v, f in zip(Yn[ev], Yf[ev])])
    out[nm] = dict(B_robbins=rob, B_realized2024=float((s[cell[ev]] * Z[ev]).sum() / Z[ev].sum()),
                   A_robbins=float((Yf[ev] * sAm1).sum() / Yf[ev].sum()), A_realized2024=float((sA * Z[ev]).sum() / Z[ev].sum()))
    print(nm, out[nm], flush=True)
json.dump(out, open(f'bopt/crossfit_B_pmax{pmax}.json', 'w'), indent=1)
