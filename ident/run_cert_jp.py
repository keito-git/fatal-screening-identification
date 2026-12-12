"""Profile-likelihood ranges (Japan, k=10%) with verified inner points and certified outer bounds where available.
Usage: .venv_cvx/bin/python ident/run_cert_jp.py PMAX Q"""
import sys, json, time, numpy as np
sys.path.insert(0, 'ident'); import lr_cert as C, lr_cvx as L
pmax, q = sys.argv[1], float(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else ''
d = np.load(f'ident/model_jp_pmax{pmax}{tag}.npz'); P, n, r, a, k = d['P'], d['n'], d['rate'], d['a'], float(d['k'])
P = np.where(P < 1e-12, 0, P); w = L.mle(P, n)
# t grid: atom rates around the upper tail of the MLE distribution (where the top-k threshold lies) + a uniform spread
ur = np.unique(r); o = np.argsort(r); cw = np.cumsum(w[o]); thr = r[o][np.searchsorted(cw, 1 - k)]
near = ur[(ur >= thr / 4) & (ur <= thr * 4)]; ts = np.unique(np.concatenate([near[np.linspace(0, len(near) - 1, min(20, len(near))).astype(int)],
                                                                          ur[np.linspace(0, len(ur) - 1, 6).astype(int)]]))
t0 = time.time(); out, W = C.ranges(P, n, r, a, k, q, w, t_values=ts)
res = dict(pmax=float(pmax), q=q, A_hat=float(a @ w / (r @ w)), C_hat=float(r @ L.greedy_v(w, r, k) / (r @ w)),
           seconds=time.time() - t0, **{kk: (list(map(float, vv)) if kk != 'diag' else vv) for kk, vv in out.items()})
for nm, ww in W.items():
    vv = L.greedy_v(ww, r, k); res[f'world_{nm}'] = dict(A=float(a @ ww / (r @ ww)), C=float(r @ vv / (r @ ww)),
                                                          drop=float(2 * (L.ll(P, n, w) - L.ll(P, n, ww))))
    np.save(f'ident/cert_world_jp_{nm}_pmax{pmax}{tag}_q{q}.npy', np.stack([d['al'], d['ap'], ww]))
json.dump(res, open(f'ident/cert_ranges_jp_pmax{pmax}{tag}_q{q}.json', 'w'), indent=1)
print(json.dumps(res), flush=True)
