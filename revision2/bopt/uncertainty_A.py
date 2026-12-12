"""(1) Prefecture block bootstrap of the Robbins estimate of A (injury-count rule, T=5, k=10%).
(2) Predictive interval of the realized next-year capture: Z_i | history ~ mixed Poisson under the NPMLE (pmax 0.1)."""
import json, numpy as np
D = np.load('bopt/jp_counts.npz'); Yn, Yf, Z, pref = D['Yn'], D['Yf'], D['Z'], D['pref']; T = 5; k = 0.10
rng = np.random.default_rng(20261212)
YM = int(Yn.max()) + 2
def table(idx):  # counts m(y) and fatal sums sf(y) over the selected meshes
    return np.bincount(Yn[idx], minlength=YM).astype(float), np.bincount(Yn[idx], weights=Yf[idx], minlength=YM)
def capture(m, sf):
    rate = np.zeros(YM); rate[:-1] = sf[1:] / np.maximum(m[:-1], 1) / T; rate[m == 0] = 0
    left = k * m.sum(); cap = 0.0
    for y in range(YM - 1, -1, -1):
        if m[y] == 0: continue
        t = min(m[y], left); cap += t * rate[y]; left -= t
        if left <= 0: break
    return cap / (m * rate).sum()
P_ids = np.unique(pref); groups = {p: np.where(pref == p)[0] for p in P_ids}
tabs = {p: table(g) for p, g in groups.items()}
est = capture(*table(np.arange(len(Yn))))
bs = []
for _ in range(1000):
    pick = rng.choice(P_ids, len(P_ids), replace=True)
    m = sum(tabs[p][0] for p in pick); sf = sum(tabs[p][1] for p in pick); bs.append(capture(m, sf))
out = dict(est=est, block_lo=float(np.quantile(bs, .025)), block_hi=float(np.quantile(bs, .975)), block_sd=float(np.std(bs)), n_blocks=len(P_ids))
# (2) predictive interval of realized capture given history, under the NPMLE
d = np.load('ident/model_jp_pmax0.1_full.npz'); P, r = d['P'], d['rate']; w = np.load('bopt/mle_pmax0.1.npy')
NB = P.shape[0] // 6; ymax = NB - 2; cell = np.minimum(Yn, ymax + 1) * 6 + np.minimum(Yf, 5)
ncell = np.bincount(cell, minlength=P.shape[0])
# injury-count rule: selected share per y (ties split)
vals, cnt = np.unique(Yn, return_counts=True); sy = np.zeros(ymax + 2); left = k * len(Yn)
for v, c in zip(vals[::-1], cnt[::-1]):
    if left <= 0: break
    t = min(c, left); sy[min(v, ymax + 1)] = t / c; left -= t
ssel = np.repeat(sy, 6)
post = P * w[None]; post = post / np.maximum(post.sum(1, keepdims=True), 1e-300)
cells = np.where(ncell > 0)[0]
caps = []
for _ in range(1000):
    tot = 0.0; capd = 0.0
    for c in cells:
        nsel = rng.binomial(ncell[c], ssel[c]) if 0 < ssel[c] < 1 else int(ncell[c] * ssel[c])
        for part, m_ in ((1, nsel), (0, ncell[c] - nsel)):
            if m_ == 0: continue
            atoms = rng.multinomial(m_, post[c]); z = rng.poisson(atoms @ r)
            tot += z; capd += z * part
    caps.append(capd / tot)
out.update(pred_mean=float(np.mean(caps)), pred_lo=float(np.quantile(caps, .025)), pred_hi=float(np.quantile(caps, .975)),
           realized_2024=float((sy[np.minimum(Yn, ymax + 1)] * Z).sum() / Z.sum()))
json.dump(out, open('bopt/uncertainty_A.json', 'w'), indent=1); print(json.dumps(out, indent=1))
