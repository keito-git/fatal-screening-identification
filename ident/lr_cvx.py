"""Profile-likelihood ranges of ratio functionals over S_q = {w in simplex : l(w) >= l_max - q/2}.
Each functional is (affine numerator) / (fatal mean r.w); ratios are solved exactly by Dinkelbach iterations,
each step a convex program (exponential cone, Clarabel). Ceiling uses v <= w, sum v = k (max) or the CVaR dual over a t-grid (min)."""
import numpy as np, cvxpy as cp

def em_max(P, n, iters=100000, tol=1e-13):
    K = P.shape[1]; w = np.full(K, 1 / K); N = n.sum()
    for _ in range(iters):
        w_new = w * ((n / np.maximum(P @ w, 1e-300)) @ P) / N
        if np.abs(w_new - w).max() < tol: break
        w = w_new
    return w_new

def ll(P, n, w):
    q = P @ w; m = n > 0
    return float((n[m] * np.log(np.maximum(q[m], 1e-300))).sum())

def greedy_v(w, cv, k):
    """v <= w, sum v = k, maximizing cv.v (fill atoms in decreasing cv)."""
    v = np.zeros_like(w); left = k
    for j in np.argsort(-cv):
        t = min(w[j], left); v[j] = t; left -= t
        if left <= 0: break
    return v

class Set:
    def __init__(self, P, n, rate, k, q, w_ref):
        P = np.where(P < 1e-12, 0, P)  # drop denormal cell probabilities
        m = n > 0; Pm = P[m]; K = P.shape[1]
        qref = Pm @ w_ref; self.P, self.n, self.q, self.lref = P, n, q, ll(P, n, w_ref); self.w_ref = w_ref
        self.w = cp.Variable(K, nonneg=True); self.v = cp.Variable(K, nonneg=True)
        self.cw = cp.Parameter(K); self.cv = cp.Parameter(K)
        # auxiliary y = relative cell probabilities; frequency-weighted log-likelihood (fast, well-conditioned)
        y = cp.Variable(int(m.sum())); f = n[m] / n[m].sum()
        cons = [cp.sum(self.w) == 1, y == (Pm / qref[:, None]) @ self.w, cp.sum(cp.multiply(n[m], cp.log(y))) >= -q / 2,
                cp.sum(self.v) == k, self.v <= self.w]
        self.prob = cp.Problem(cp.Maximize(self.cw @ self.w + self.cv @ self.v), cons)
        self.rate, self.k = rate, k
        self.vtol = 0
    def argmax(self, cw, cv):
        sc = max(np.abs(cw).max(), np.abs(cv).max(), 1e-12)
        self.cw.value, self.cv.value = cw / sc, cv / sc
        for slv, kw in [('CLARABEL', {}), ('CLARABEL', dict(max_iter=500, static_regularization_constant=1e-7)),
                        ('SCS', dict(eps_abs=1e-7, eps_rel=1e-7, max_iters=50000))]:
            try:
                self.prob.solve(solver=slv, **kw)
                if self.w.value is not None: break
            except cp.error.SolverError:
                continue
        else:
            raise RuntimeError('all solver settings failed')
        w = np.clip(self.w.value, 0, None); w /= w.sum(); v = np.clip(self.v.value, 0, None)
        drop = 2 * (self.lref - ll(self.P, self.n, w))
        if drop > self.q:  # solver tolerance: pull back toward the MLE until feasible (keeps a valid inner point)
            vr = greedy_v(self.w_ref, cv, self.k); lo, hi = 0.0, 1.0
            for _ in range(40):
                s_ = (lo + hi) / 2; ws = (1 - s_) * w + s_ * self.w_ref
                if 2 * (self.lref - ll(self.P, self.n, ws)) <= self.q: hi = s_
                else: lo = s_
            self.npull = getattr(self, 'npull', 0) + 1; self.maxpull = max(getattr(self, 'maxpull', 0), hi)
            w = (1 - hi) * w + hi * self.w_ref; v = (1 - hi) * v + hi * vr
            drop = 2 * (self.lref - ll(self.P, self.n, w))
        self.maxdrop = max(getattr(self, 'maxdrop', 0), drop)
        return w, v

def dinkel(S, num, maximize=True, it=30):
    """num(theta) -> (cw, cv, const) for the numerator; returns extreme ratio and its w."""
    r = S.rate; th = None; w = None
    cw0, cv0, c0 = num
    for _ in range(it):
        s = 1 if maximize else -1
        t = 0.0 if th is None else th
        w, v = S.argmax(s * (cw0 - t * r), s * cv0)
        new = (cw0 @ w + cv0 @ v + c0) / (r @ w)
        if th is not None and abs(new - th) < 1e-7: return new, w
        th = new
    return th, w

def ranges(P, n, rate, a, k, q, w_hat, tgrid=25):
    S = Set(P, n, rate, k, q, w_hat); Z = np.zeros_like(rate); out = {}; W = {}
    out['A'] = (dinkel(S, (a, Z, 0), False)[0], dinkel(S, (a, Z, 0), True)[0])
    cmax, _ = dinkel(S, (Z, rate, 0), True)
    gmax, W['gmax'] = dinkel(S, (-a, rate, 0), True)
    ts = np.unique(np.quantile(rate[rate > 0], np.linspace(0, 1, tgrid)))
    cmin = gmin = np.inf
    for t in ts:
        g = np.maximum(rate - t, 0)
        v, _ = dinkel(S, (g, Z, t * k), False); cmin = min(cmin, v)
        v, w = dinkel(S, (g - a, Z, t * k), False)
        if v < gmin: gmin, W['gmin'] = v, w
    out['C'] = (cmin, cmax); out['gap'] = (gmin, gmax)
    return out, W

def mle(P, n, em_iters=10000):
    """NPMLE: convex solve (Clarabel) then EM polish on the observed (n>0) cells only (fast, exact likelihood)."""
    P = np.where(P < 1e-12, 0, P); m = n > 0; Pm, nn = P[m], n[m]; N = nn.sum()
    x = cp.Variable(P.shape[1], nonneg=True)
    try:
        cp.Problem(cp.Maximize(cp.sum(cp.multiply(nn / N, cp.log(Pm @ x)))), [cp.sum(x) == 1]).solve(solver='CLARABEL')
        w = np.clip(x.value, 0, None) + 1e-12; w /= w.sum()
    except cp.error.SolverError:          # fall back to plain EM from the uniform start
        w = np.full(P.shape[1], 1 / P.shape[1]); em_iters *= 4
    for _ in range(em_iters):
        w = w * ((nn / np.maximum(Pm @ w, 1e-300)) @ Pm) / N
    return w
