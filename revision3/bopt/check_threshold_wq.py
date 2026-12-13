"""Check which injury-count classes can be the threshold class of the budget-matched current rule over W_q
(reviewer 4, item 3.3). A class y can be the threshold only if L[P(Y>y)] < k < U[P(Y>=y)].
Usage: .venv_cvx/bin/python bopt/check_threshold_wq.py TAG T YLO YHI"""
import sys, json, numpy as np
from scipy.stats import poisson
sys.path.insert(0, 'ident'); import lr_cvx as L, lr_cert as C
tag, T, ylo, yhi = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); q = 3.841
d = np.load(f'ident/model_jp_pmax0.1{tag}.npz'); P, n, r, al, k = d['P'], d['n'], d['rate'], d['al'], float(d['k'])
P = np.where(P < 1e-12, 0, P); K = P.shape[1]; w0 = L.mle(P, n); pr = C.Problem(P, n, r, k, q, w0); zero = np.zeros(K)
def ub(c):
    w, v, mult = pr.solve(c, zero)
    b = pr.dual_bound(mult, c, zero, 0.0) if mult is not None else float(c.max()); return max(b, float(c @ w))
lb = lambda c: -ub(-c)
out = {}
for y in range(ylo, yhi + 1):
    gt = np.array([poisson.sf(y, T * l) for l in al]); ge = gt + np.array([poisson.pmf(y, T * l) for l in al])
    L_gt, U_ge = lb(gt), ub(ge)
    out[y] = dict(L_P_gt=L_gt, U_P_ge=U_ge, can_be_threshold=bool(L_gt < k < U_ge)); print(y, out[y], flush=True)
json.dump(out, open(f'bopt/check_threshold_wq{tag}.json', 'w'), indent=1)
