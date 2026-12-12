"""Simulation for review items #2 and #6 (one-dimensional setting: target = next-period crash rate lam, rule = rank by
T-period count). Truth G = NPMLE of Japan 2019-2023 injury rates (per year) on a fixed lambda grid (well-specified model).
For N meshes and T years: draw data, compute the 95% profile-likelihood ranges of A (current-rule expected capture) and
C (top-k ceiling) using verified feasible points (inner ranges), plus the model-free Robbins estimate of A.
Outputs: widths vs N, T and coverage of the true A and C.  Run with .venv_cvx/bin/python."""
import sys, json, time, numpy as np, cvxpy as cp
from scipy.stats import poisson
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
K_TOP, Q = 0.10, 3.841
lam = np.concatenate([[0.0], np.logspace(-3, np.log10(150), 79)])          # per-year rates (grid)

def fit_npmle(y, T, iters=3000):
    ys, cnt = np.unique(y, return_counts=True); P = poisson.pmf(ys[:, None], T * lam[None, :]); w = np.full(len(lam), 1 / len(lam))
    for _ in range(iters): w = w * ((cnt / np.maximum(P @ w, 1e-300)) @ P) / cnt.sum()
    return w

def truth(w):
    o = np.argsort(-lam); cw = np.cumsum(w[o]); take = np.clip(K_TOP - (cw - w[o]), 0, w[o])
    return float((take * lam[o]).sum() / (w @ lam))

def rule_vec(y, T):
    """a_j = lam_j * P(selected | lam_j) for the rule 'top-k by observed count' with ties split (shares fixed by data)."""
    ys, cnt = np.unique(y, return_counts=True); left = K_TOP * len(y); share = {}
    for v, c in zip(ys[::-1], cnt[::-1]):
        if left <= 0: break
        t = min(c, left); share[v] = t / c; left -= t
    sel = np.zeros(len(lam))
    for v, s in share.items(): sel += s * poisson.pmf(v, T * lam)
    return lam * sel

def true_A(w, T, a_shares_y, N_big=None):
    return None

def robbins_A(y, T):
    ys, cnt = np.unique(y, return_counts=True); p = dict(zip(ys, cnt)); rate = np.array([(v + 1) * p.get(v + 1, 0) / (T * p[v]) for v in ys])
    left = K_TOP * len(y); cap = 0.0
    for i in np.argsort(-ys):
        t = min(cnt[i], left); cap += t * rate[i]; left -= t
        if left <= 0: break
    return cap / (cnt * rate).sum()

class LR:
    def __init__(self, y, T):
        ys, cnt = np.unique(y, return_counts=True); self.P = poisson.pmf(ys[:, None], T * lam[None, :]); self.n = cnt.astype(float)
        self.w_hat = fit_npmle(y, T, 4000); self.l = lambda w: float(self.n @ np.log(np.maximum(self.P @ w, 1e-300)))
        self.lmax = self.l(self.w_hat); R = self.P / (self.P @ self.w_hat)[:, None]
        self.w = cp.Variable(len(lam), nonneg=True); self.v = cp.Variable(len(lam), nonneg=True); yv = cp.Variable(len(cnt))
        self.cw = cp.Parameter(len(lam)); self.cv = cp.Parameter(len(lam))
        f = self.n / self.n.sum()
        cons = [cp.sum(self.w) == 1, yv == R @ self.w, cp.sum(cp.multiply(f, cp.log(yv))) >= -Q / 2 / self.n.sum(), cp.sum(self.v) == K_TOP, self.v <= self.w]
        self.prob = cp.Problem(cp.Maximize(self.cw @ self.w + self.cv @ self.v), cons)
    def solve(self, c, d):
        sc = max(np.abs(c).max(), np.abs(d).max(), 1e-300); self.cw.value, self.cv.value = c / sc, d / sc
        w = None
        for kw in [dict(equilibrate_max_iter=50, static_regularization_constant=1e-7, max_iter=300), {}]:
            try:
                self.prob.solve(solver='CLARABEL', **kw)
                if self.w.value is not None: w = np.clip(self.w.value, 0, None); w /= w.sum(); break
            except cp.error.SolverError: pass
        if w is None: w = self.w_hat.copy()
        if 2 * (self.lmax - self.l(w)) > Q:                       # pull back to a verified feasible point
            lo, hi = 0.0, 1.0
            for _ in range(40):
                s = (lo + hi) / 2
                if 2 * (self.lmax - self.l((1 - s) * w + s * self.w_hat)) <= Q: hi = s
                else: lo = s
            w = (1 - hi) * w + hi * self.w_hat
        return w
    def ratio(self, c, d_on, const, maximize, it=12):
        s = 1.0 if maximize else -1.0; th = 0.0; best = None
        for _ in range(it):
            w = self.solve(s * (c - th * lam), s * (lam if d_on else np.zeros_like(lam)))
            val = (c @ w + (truth_top(w) if d_on else 0) + const) / (lam @ w)
            best = val if best is None else (max(best, val) if maximize else min(best, val))
            if abs(val - th) < 1e-7: break
            th = val
        return best

def truth_top(w):
    o = np.argsort(-lam); cw = np.cumsum(w[o]); take = np.clip(K_TOP - (cw - w[o]), 0, w[o]); return float((take * lam[o]).sum())

def ranges(y, T):
    M = LR(y, T); a = rule_vec(y, T); Z = np.zeros_like(lam)
    Amin, Amax = M.ratio(a, False, 0, False), M.ratio(a, False, 0, True)
    Cmax = M.ratio(Z, True, 0, True)
    Cmin = min(M.ratio(np.maximum(lam - t, 0), False, t * K_TOP, False) for t in lam[lam > 0])
    return dict(A=[Amin, Amax], C=[Cmin, Cmax], A_hat=float(a @ M.w_hat / (lam @ M.w_hat)), robbins=robbins_A(y, T))

if __name__ == '__main__':
    Yjp = np.load('sim/jp_injury_counts_T5.npy'); G = fit_npmle(Yjp, 5, 6000); Ctrue = truth(G)
    out = dict(C_true=Ctrue, runs=[])
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for T in [5]:
        for N in [10_000, 100_000]:
            for r in range(reps):
                t0 = time.time(); lam_i = rng.choice(lam, size=N, p=G); y = rng.poisson(T * lam_i)
                # true expected capture of the data-fixed rule (selection shares from this sample), exact under G
                A_true = float(rule_vec(y, T) @ G / (lam @ G))
                res = ranges(y, T); res.update(T=T, N=N, rep=r, A_true=A_true, sec=time.time() - t0)
                out['runs'].append(res)
                print(json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, (list, float)) else v) for k, v in res.items()}), flush=True)
                json.dump(out, open(f'sim/sim_asymmetry_seed{sys.argv[1] if len(sys.argv) > 1 else 1}.json', 'w'))
