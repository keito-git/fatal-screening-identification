"""Coverage of the profile-likelihood ranges in the 2-D (injury rate, fatal share) model.
Usage: .venv_cvx/bin/python sim2d/sim2d_coverage.py COND REP_START REP_END [N]
COND: homo (fatal share nearly constant), hetero (strongly varying), corr (share falls with the injury rate).
Truth G is a discrete distribution on the same (lambda, p) grid that the estimator uses (no grid misspecification)."""
import sys, json, time, numpy as np
from scipy.stats import poisson, binom, gamma, beta
sys.path.insert(0, 'ident'); import lr_cert as C, lr_cvx as L
cond, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 50000
T, k, q = 5, 0.10, 3.841
lam = np.concatenate([[0.0], np.logspace(-3, np.log10(8.0), 29)])
pg = np.concatenate([[0.0], np.linspace(0, 0.1, 21)[1:], [0.15, 0.2, 0.3, 0.5]])
LL, PP = np.meshgrid(lam, pg, indexing='ij'); al, ap = LL.ravel(), PP.ravel(); rate = al * ap
# truth: lambda ~ gamma(shape .3, mean .31/yr) discretised on the grid; p | lambda ~ beta with mean m(lambda), concentration kappa
edges_l = np.concatenate([[0, lam[1] / 2], np.sqrt(lam[1:-1] * lam[2:]), [np.inf]])
wl = np.diff(gamma.cdf(edges_l, 0.3, scale=0.31 / 0.3))
def p_weights(m, kappa):
    e = np.concatenate([[0], (pg[1:] + pg[:-1]) / 2, [1]]); return np.diff(beta.cdf(e, m * kappa, (1 - m) * kappa))
G = np.zeros((len(lam), len(pg)))
for i, l in enumerate(lam):
    if cond == 'homo': m, kap = 0.01, 1000.0
    elif cond == 'hetero': m, kap = 0.01, 5.0
    else: m, kap = 0.02 / (1 + 4 * min(l, 4) / 4) , 20.0      # mean share 2% at low rate, 0.4% at high rate
    G[i] = wl[i] * p_weights(m, kap)
G = G.ravel() / G.sum()
def cells_matrix(ymax):
    ns = np.arange(ymax + 1); pois = poisson.pmf(ns[None], T * lam[:, None]); tail = poisson.sf(ymax, T * lam)
    cell = np.zeros((len(lam), len(pg), ymax + 2, 6))
    for j, p in enumerate(pg):
        bn = np.stack([binom.pmf(f, ns, p) for f in range(5)] + [binom.sf(4, ns, p)], 1)
        cell[:, j, :ymax + 1, :] = pois[:, :, None] * bn[None]
        cell[:, j, ymax + 1, 0] = tail          # tail bin (rarely used): put all mass in f=0 column
    return cell.reshape(len(al), -1).T
def topk_rule(Y):   # injury-count rule fitted on the sample: selection prob per y, ties split
    vals, cnt = np.unique(Y, return_counts=True); s = {}; left = k * len(Y)
    for v, c in zip(vals[::-1], cnt[::-1]):
        if left <= 0: break
        t = min(c, left); s[v] = t / c; left -= t
    return s
def C_of(w):
    o = np.argsort(-rate); cw = np.cumsum(w[o]); cr = np.cumsum(w[o] * rate[o]) / (w @ rate)
    return float(np.interp(k, np.concatenate([[0], cw]), np.concatenate([[0], cr])))
rng = np.random.default_rng(1000 + r0 * 7 + {'homo': 0, 'hetero': 1, 'corr': 2}[cond])
res = []
for rep in range(r0, r1):
    t0 = time.time()
    idx = rng.choice(len(G), N, p=G); Y = rng.poisson(T * al[idx]); F = rng.binomial(Y, ap[idx])
    ymax = int(Y.max()); P = cells_matrix(ymax)
    n = np.zeros(P.shape[0]); np.add.at(n, np.minimum(Y, ymax + 1) * 6 + np.minimum(F, 5), 1)
    s = topk_rule(Y); ns = np.arange(ymax + 1)
    sy = np.array([s.get(y, 0.0) for y in ns]); sel = poisson.pmf(ns[None], T * lam[:, None]) @ sy
    a = np.repeat(sel, len(pg)) * rate
    A_true = float(G @ a / (G @ rate)); C_true = C_of(G); gap_true = C_true - A_true
    Pz = np.where(P < 1e-12, 0, P); w = L.mle(Pz, n)
    ur = np.unique(rate[rate > 0]); o = np.argsort(rate); cw = np.cumsum(w[o]); thr = rate[o][np.searchsorted(cw, 1 - k)]
    near = ur[(ur >= thr / 4) & (ur <= thr * 4)]
    ts = np.unique(np.concatenate([near[np.linspace(0, len(near) - 1, min(12, len(near))).astype(int)], ur[np.linspace(0, len(ur) - 1, 4).astype(int)]]))
    out, _ = C.ranges(Pz, n, rate, a, k, q, w, t_values=ts, log=lambda *x: None)
    rr = dict(rep=rep, A_true=A_true, C_true=C_true, gap_true=gap_true, A=[out['A_min'][0], out['A_max'][0]],
              C=[out['C_min'][0], out['C_max'][0]], gap=[out['gap_min'][0], out['gap_max'][0]],
              A_hat=float(w @ a / (w @ rate)), C_hat=C_of(w), sec=time.time() - t0)
    res.append(rr); print(json.dumps(rr), flush=True)
    json.dump(res, open(f'sim2d/cov_{cond}_{r0}_{r1}_N{N}.json', 'w'))
