"""Profile-likelihood ranges with CERTIFIED brackets.
Inner value: a verified feasible point (log-likelihood drop <= q checked exactly; pulled toward the MLE if the solver overshoots).
Outer value: the exact Lagrangian dual function evaluated at the solver's dual multipliers (weak duality => valid for any
multipliers), then maximised/minimised over the ratio parameter theta by bisection. True extreme lies in [inner, outer].
Ratio functionals: (c.w + d.v + const) / (r.w).  Ceiling uses v<=w, sum v=k; the minimum ceiling is taken over all atom
rates t (exact: the CVaR dual is piecewise linear in t with kinks at atom rates)."""
import numpy as np, cvxpy as cp
from lr_dual import D_exact, dual_ub
from lr_cvx import em_max, ll, greedy_v

class Problem:
    def __init__(self, P, n, rate, k, q, w_ref):
        P = np.where(P < 1e-12, 0, P); m = n > 0
        self.P, self.n, self.r, self.k, self.q, self.w_ref = P, n, rate, k, q, w_ref
        self.R = P[m] / (P[m] @ w_ref)[:, None]; self.nn = n[m]; self.lref = ll(P, n, w_ref); K = P.shape[1]
        self.w = cp.Variable(K, nonneg=True); self.v = cp.Variable(K, nonneg=True); self.y = cp.Variable(len(self.nn))
        self.cw = cp.Parameter(K); self.cv = cp.Parameter(K)
        self.cons = [cp.sum(self.w) == 1, self.y == self.R @ self.w,
                     cp.sum(cp.multiply(self.nn / self.nn.sum(), cp.log(self.y))) >= -q / 2 / self.nn.sum(), cp.sum(self.v) == k, self.v <= self.w]
        self.prob = cp.Problem(cp.Maximize(self.cw @ self.w + self.cv @ self.v), self.cons)
        self.npull = 0; self.maxpull = 0.0

    def drop(self, w): return 2 * (self.lref - ll(self.P, self.n, w))

    def solve(self, c, d):
        """max c.w + d.v. Returns feasible (w, v) and dual multipliers (beta, mu) (or None)."""
        sc = max(np.abs(c).max(), np.abs(d).max(), 1e-300); self.cw.value, self.cv.value = c / sc, d / sc
        ok = False
        for slv, kw in [('CLARABEL', dict(equilibrate_max_iter=50, static_regularization_constant=1e-7, max_iter=300)), ('CLARABEL', {}),
                        ('SCS', dict(eps_abs=1e-6, eps_rel=1e-6, max_iters=20000))]:
            try:
                self.prob.solve(solver=slv, **kw)
                if self.w.value is not None: ok = True; break
            except cp.error.SolverError: continue
        if not ok:   # fall back to the MLE as a (feasible) inner point, no dual
            w = self.w_ref.copy(); return w, greedy_v(w, d, self.k), None
        w = np.clip(self.w.value, 0, None); w /= w.sum(); v = np.clip(self.v.value, 0, None)
        v = np.minimum(v, w); v = v * (self.k / v.sum()) if v.sum() > 0 else greedy_v(w, d, self.k)
        if (v > w + 1e-15).any(): v = greedy_v(w, d, self.k)
        if self.drop(w) > self.q:
            vr = greedy_v(self.w_ref, d, self.k); lo, hi = 0.0, 1.0
            for _ in range(50):
                s = (lo + hi) / 2
                if self.drop((1 - s) * w + s * self.w_ref) <= self.q: hi = s
                else: lo = s
            w = (1 - hi) * w + hi * self.w_ref; v = (1 - hi) * v + hi * vr; self.npull += 1; self.maxpull = max(self.maxpull, hi)
        beta, mu = self.cons[1].dual_value, self.cons[2].dual_value
        if beta is None or mu is None: return w, v, None
        if (beta < 0).sum() > (beta > 0).sum(): beta = -beta
        mu = float(np.abs(mu)) / self.nn.sum(); mu = max(mu, 1e-300)
        return w, v, (np.maximum(beta, 1e-300 * self.nn) * sc, mu * sc)   # multipliers of the UNscaled problem

    def dual_bound(self, mult, c, d, const):
        """Valid upper bound on max_{w in S} c.w + max_v d.v + const for the given multipliers (exact, scan delta)."""
        beta, mu = mult; u = np.log(beta / (mu * self.nn)); x = np.concatenate([u, [np.log(mu)]])
        if np.abs(d).max() == 0: return D_exact(x, c, None, self.R, self.nn, self.q, self.k) + const
        best = np.inf
        for t in np.unique(d):
            best = min(best, D_exact(np.concatenate([x, [t]]), c, d, self.R, self.nn, self.q, self.k))
        return best + const

    def polish(self, beta, mu, c, d):
        """Improve solver multipliers by local minimisation of the dual (any result stays valid)."""
        dd = d if np.abs(d).max() > 0 else None
        sc = max(np.abs(c).max(), (np.abs(d).max() if dd is not None else 0), 1e-300)
        x0 = np.concatenate([np.log(beta / (mu * self.nn)), [np.log(mu / sc)]])
        if dd is not None: x0 = np.concatenate([x0, [np.quantile(d / sc, 1 - self.k)]])
        base = self.dual_bound((beta, mu), c, d, 0.0)
        val, xb = dual_ub(c, dd, self.R, self.nn, self.q, self.k, x0=x0)
        if val >= base: return beta, mu
        m = len(self.nn); mu2 = np.exp(xb[m]) * sc
        return mu2 * self.nn * np.exp(xb[:m]), mu2

    def ratio(self, c, d, const, maximize, it=25):
        """Extreme of (c.w + d.v + const)/(r.w). Returns (inner, outer, w)."""
        s = 1.0 if maximize else -1.0; r = self.r; th = None; mult = None; w_best = None; inner = -np.inf
        for _ in range(it):
            t0 = 0.0 if th is None else th
            w, v, mm = self.solve(s * (c - t0 * r), s * d)
            val = (c @ w + d @ v + const) / (r @ w)
            if s * val > inner: inner, w_best = s * val, w
            if mm is not None: mult = (mm, t0)
            if th is not None and abs(val - th) < 1e-8: break
            th = val
        inner = s * inner
        if mult is None: return inner, np.nan, w_best
        (beta, mu), t0 = mult
        beta, mu = self.polish(beta, mu, s * (c - inner * r), s * d)
        # certificate: theta is an outer bound if max_w s*(c - theta r).w + s*d.v + s*const <= 0
        g = lambda th_: self.dual_bound((beta, mu), s * (c - th_ * r), s * d, s * const)
        lo, hi = (inner, inner + 1.0) if maximize else (inner - 1.0, inner)   # ratios are shares in [0,1]
        if maximize:
            if g(hi) > 0: return inner, np.inf, w_best
            for _ in range(60):
                mid = (lo + hi) / 2
                if g(mid) <= 0: hi = mid
                else: lo = mid
            return inner, hi, w_best
        else:
            if g(lo) > 0: return inner, -np.inf, w_best
            for _ in range(60):
                mid = (lo + hi) / 2
                if g(mid) <= 0: lo = mid
                else: hi = mid
            return inner, lo, w_best

def ranges(P, n, rate, a, k, q, w_ref, t_values=None, log=print):
    pr = Problem(P, n, rate, k, q, w_ref); Z = np.zeros_like(rate); out = {}; W = {}
    Ai = pr.ratio(a, Z, 0.0, False); Ax = pr.ratio(a, Z, 0.0, True)
    out['A_min'], out['A_max'] = Ai[:2], Ax[:2]
    Cx = pr.ratio(Z, rate, 0.0, True); out['C_max'] = Cx[:2]
    Gx = pr.ratio(-a, rate, 0.0, True); out['gap_max'] = Gx[:2]; W['gap_max'] = Gx[2]
    ts = np.unique(rate) if t_values is None else t_values
    cmin = [np.inf, np.inf]; gmin = [np.inf, np.inf]
    for i, t in enumerate(ts):
        g = np.maximum(rate - t, 0)
        ci = pr.ratio(g, Z, t * k, False); gi = pr.ratio(g - a, Z, t * k, False)
        cmin = [min(cmin[0], ci[0]), min(cmin[1], ci[1])]
        if gi[0] < gmin[0]: W['gap_min'] = gi[2]
        gmin = [min(gmin[0], gi[0]), min(gmin[1], gi[1])]
    out['C_min'] = tuple(cmin); out['gap_min'] = tuple(gmin)
    out['diag'] = dict(pulls=pr.npull, max_pull=pr.maxpull, n_t=len(ts))
    return out, W
