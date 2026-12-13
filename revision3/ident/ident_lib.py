"""Partial identification of current performance (A), ceiling (C) and improvement potential (C - A)
under the thinning model: Yn ~ Poisson(T lam), Yf | Yn ~ Bin(Yn, p); future fatal rate r = lam * p.
Feasible set: atom weights w on a (lam, p) grid whose implied (Yn-bin x Yf-cell) probabilities lie within
simultaneous (Bonferroni) CIs of the observed frequencies (scale `zmul` of the half-width), plus the fatal-rate mean CI.
A = expected next-year fatal capture of the rule 'top-k by observed T-year injury count' (selection shares fixed by the
observed count distribution); C = top-k mass of r (oracle). Both are divided by the observed fatal mean (ratio fixed)."""
import numpy as np
from scipy.optimize import linprog
from scipy.stats import poisson, binom, norm

def build(Yn, Yf, T, edges, YF=5, nlam=60, pmax=1.0, zmul=1.0, alpha=0.05):
    N = len(Yn); nmax = int(Yn.max() * 1.3) + 50
    lam = np.concatenate([[0.0], np.logspace(-3, np.log10(Yn.max() / T * 1.3), nlam - 1)])
    pg = np.concatenate([[0.0], np.linspace(0, 0.1, 21)[1:], [0.125, 0.15, 0.2, 0.3, 0.5, 1.0]])
    pg = pg[pg <= pmax + 1e-12]
    LL, PP = np.meshgrid(lam, pg, indexing='ij'); al, ap = LL.ravel(), PP.ravel(); K = len(al)
    ns = np.arange(nmax + 1); pois = poisson.pmf(ns[None, :], T * lam[:, None])
    B = len(edges) - 1
    cell = np.zeros((len(lam), len(pg), B, YF + 1))
    for j, p in enumerate(pg):
        bn = np.stack([binom.pmf(y, ns, p) for y in range(YF)] + [binom.sf(YF - 1, ns, p)], 1)
        for b in range(B):
            sl = slice(edges[b], min(edges[b + 1], nmax + 1)); cell[:, j, b, :] = pois[:, sl] @ bn[sl]
    cell = cell.reshape(K, -1).T
    bidx = np.digitize(Yn, edges) - 1; obs = np.zeros((B, YF + 1))
    for b in range(B):
        yy = np.minimum(Yf[bidx == b], YF)
        for y in range(YF + 1): obs[b, y] = (yy == y).sum()
    f = obs.ravel() / N; z = norm.ppf(1 - alpha / (2 * len(f))) * zmul
    se = np.sqrt(f * (1 - f) / N); lo, hi = np.maximum(f - z * se, 0), f + z * se + 3.0 / N * max(zmul, 1e-3)
    rate = al * ap; mf = Yf.mean() / T; mse = Yf.std() / T / np.sqrt(N)
    Aub = np.vstack([cell, -cell, rate[None], -rate[None]])
    bub = np.concatenate([hi, -lo, [mf + z * mse], [-(mf - z * mse)]])
    return dict(al=al, ap=ap, rate=rate, K=K, Aub=Aub, bub=bub, mf=mf, pois=pois, lam=lam, pg=pg, N=N, nmax=nmax, cell=cell, f=f)

def current_rule_vec(M, Yn_hist, T, k):
    """a_j such that A(w) = sum_j w_j a_j / mf, for the rule 'top-k by observed T-year injury count'."""
    N = len(Yn_hist); vals, cnt = np.unique(Yn_hist, return_counts=True)
    share = np.zeros(M['nmax'] + 1); left = k * N
    for v, c in zip(vals[::-1], cnt[::-1]):
        if left <= 0: break
        t = min(c, left); share[min(v, M['nmax'])] = t / c; left -= t
    ns = np.arange(M['nmax'] + 1)
    pois = poisson.pmf(ns[None, :], T * M['lam'][:, None])          # lam x n
    sel_prob_lam = pois @ share                                       # P(selected | lam)
    nlam = len(M['lam']); npg = len(M['pg'])
    return np.repeat(sel_prob_lam, npg) * M['rate']

def solve_range(M, obj_lin=None, k=0.10, kind='A', tgrid=80):
    """Return (min, max) of A, C or C-A over the feasible set."""
    K, Aub, bub, rate, mf = M['K'], M['Aub'], M['bub'], M['rate'], M['mf']
    Aeq1 = np.ones((1, K)); bnd = [(0, None)] * K
    a = obj_lin if obj_lin is not None else np.zeros(K)
    if kind == 'A':
        lo = linprog(a / mf, A_ub=Aub, b_ub=bub, A_eq=Aeq1, b_eq=[1], bounds=bnd, method='highs')
        hi = linprog(-a / mf, A_ub=Aub, b_ub=bub, A_eq=Aeq1, b_eq=[1], bounds=bnd, method='highs')
        if lo.status != 0 or hi.status != 0: return np.nan, np.nan, None, None
        return lo.fun, -hi.fun, lo.x, hi.x
    # max of C - a.w : variables (w, v)
    c = np.concatenate([a / mf, -rate / mf])
    A2 = np.vstack([np.hstack([Aub, np.zeros((Aub.shape[0], K))]), np.hstack([-np.eye(K), np.eye(K)])])
    b2 = np.concatenate([bub, np.zeros(K)])
    Aeq = np.vstack([np.concatenate([np.ones(K), np.zeros(K)]), np.concatenate([np.zeros(K), np.ones(K)])])
    up = linprog(c, A_ub=A2, b_ub=b2, A_eq=Aeq, b_eq=[1, k], bounds=[(0, None)] * (2 * K), method='highs')
    if up.status != 0: return np.nan, np.nan, None, None
    # min of C - a.w : min_t [t k + sum w ((r - t)+ - a)] / mf
    best, bx = np.inf, None
    for t in np.unique(np.quantile(rate, np.linspace(0, 1, tgrid))):
        r = linprog((np.maximum(rate - t, 0) - a), A_ub=Aub, b_ub=bub, A_eq=Aeq1, b_eq=[1], bounds=bnd, method='highs')
        if r.status == 0 and (t * k + r.fun) / mf < best: best, bx = (t * k + r.fun) / mf, r.x
    return best, -up.fun, bx, up.x[:K]

def ceiling_of(w, rate, k):
    o = np.argsort(rate)[::-1]; cum = np.cumsum(w[o]); take = np.clip(k - (cum - w[o]), 0, w[o])
    return float((take * rate[o]).sum() / (w * rate).sum())

def rule_threshold(Yn_hist, k):
    """Threshold y* and tie fraction of the rule 'top-k by observed count, ties split'."""
    vals, cnt = np.unique(Yn_hist, return_counts=True); left = k * len(Yn_hist)
    for v, c in zip(vals[::-1], cnt[::-1]):
        if c >= left: return int(v), left / c
        left -= c
    return int(vals[0]), 1.0

def current_rule_vec_v2(lam_atoms, rate_atoms, ystar, frac, T):
    """Corrected a_j: the rule selects EVERY count above y* (also counts no unit has) and a fraction at y*.
    current_rule_vec gave share 0 to unobserved counts above y*, which understated A."""
    m = T * lam_atoms
    sel = poisson.sf(ystar, m) + frac * poisson.pmf(ystar, m)
    return sel * rate_atoms
