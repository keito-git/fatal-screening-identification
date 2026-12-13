"""Grid sensitivity (reviewer #8): refit the NPMLE on nested refinements of the (lambda, p) grid and check whether the
two extreme distributions of the base analysis (pmax=0.1, full table) stay inside the 95% profile-likelihood set.
A refinement contains every base atom, so the extreme distributions embed exactly; the question is whether the larger
maximum likelihood of the finer grid pushes them out (LR > 3.841).
Usage: .venv_cvx/bin/python sens/sens_grid.py VARIANT   (base | finep | lam158 | lam314 | cap2 | lam158p = lam158 and finep together)"""
import sys, json, time, numpy as np
from scipy.stats import poisson, binom
sys.path.insert(0, 'ident'); import lr_cvx as L
from ident_lib import current_rule_vec
var = sys.argv[1]; T, k, pmax = 5, 0.10, 0.1
D = np.load('bopt/jp_counts.npz'); Yn, Yf = D['Yn'], D['Yf']; N = len(Yn)
lmax = Yn.max() / T * 1.3
def lam_grid(nlam, cap=1.3):
    lam = np.concatenate([[0.0], np.logspace(-3, np.log10(Yn.max() / T * 1.3), nlam - 1)])
    if cap > 1.3:   # extend with the same log spacing up to cap * max rate
        step = np.log10(lam[-1]) - np.log10(lam[-2]); x = np.log10(lam[-1])
        while 10 ** (x + step) <= Yn.max() / T * cap: x += step; lam = np.append(lam, 10 ** x)
    return lam
pg = np.concatenate([[0.0], np.linspace(0, 0.1, 21)[1:]])
if var in ('finep', 'lam158p'): pg = np.unique(np.concatenate([pg, np.arange(1, 10) * 0.001]))
nlam = {'lam158': 158, 'lam314': 314, 'lam158p': 158}.get(var, 80)
lam = lam_grid(nlam, cap=2.0 if var == 'cap2' else 1.3)
nmax = int(Yn.max() * (2.0 if var == 'cap2' else 1.3)) + 50
LLg, PPg = np.meshgrid(lam, pg, indexing='ij'); al, ap = LLg.ravel(), PPg.ravel()
ns = np.arange(nmax + 1); pois = poisson.pmf(ns[None, :], T * lam[:, None])
edges = list(range(0, int(Yn.max()) + 2)) + [10**6]; B = len(edges) - 1; YF = 5
cell = np.zeros((len(lam), len(pg), B, YF + 1))
for j, p in enumerate(pg):
    bn = np.stack([binom.pmf(y, ns, p) for y in range(YF)] + [binom.sf(YF - 1, ns, p)], 1)
    for b in range(B):
        sl = slice(edges[b], min(edges[b + 1], nmax + 1)); cell[:, j, b, :] = pois[:, sl] @ bn[sl]
P = cell.reshape(len(al), -1).T; P = np.where(P < 1e-12, 0, P)
bidx = np.digitize(Yn, edges) - 1; n = np.zeros((B, YF + 1))
np.add.at(n, (bidx, np.minimum(Yf, YF)), 1); n = n.ravel()
r = al * ap; a = current_rule_vec(dict(nmax=nmax, pois=pois, pg=pg, lam=lam, rate=r), Yn, T, k)
if len(sys.argv) > 2 and sys.argv[2] == 'save':
    np.savez(f'ident/model_jp_pmax0.1_{var}.npz', P=P, n=n, rate=r, a=a, al=al, ap=ap, k=k); print('saved'); sys.exit()
t0 = time.time(); w = L.mle(P, n); llmax = L.ll(P, n, w)
A = lambda w: float(a @ w / (r @ w)); C = lambda w: float(r @ L.greedy_v(w, r, k) / (r @ w))
out = dict(variant=var, atoms=len(al), nlam=len(lam), npg=len(pg), lam_max=float(lam[-1]), ll_max=llmax, A_hat=A(w), C_hat=C(w), sec=0)
for nm in ['gap_min', 'gap_max']:
    Wb = np.load(f'ident/cert_world_jp_{nm}_pmax0.1_full_q3.841.npy'); ww = np.zeros(len(al))
    for x_l, x_p, x_w in Wb.T:
        if x_w <= 0: continue
        j = np.where((np.abs(al - x_l) <= 1e-9 * max(1, x_l)) & (np.abs(ap - x_p) < 1e-12))[0]
        assert len(j) == 1, (x_l, x_p); ww[j[0]] += x_w
    out[nm] = dict(LR=float(2 * (llmax - L.ll(P, n, ww))), A=A(ww), C=C(ww), gap=C(ww) - A(ww))
out['sec'] = time.time() - t0
json.dump(out, open(f'sens/sens_grid_{var}.json', 'w'), indent=1); print(json.dumps(out), flush=True)
