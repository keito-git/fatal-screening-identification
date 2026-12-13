"""Certified upper bound on sup_{G in W_q} {B_G - A_G} over the mixture profile-likelihood set W_q (reviewer 3, item 1).

Weak duality for the fractional knapsack: for every t >= 0 and every w,
  (B(w) - A(w)) E_w[r] <= sum_h [ (x_h)_+ - s_A(h) x_h ],   x_h = q_h(w) - t P_h(w),
with q_h(w) = sum_j w_j r_j P_hj, P_h(w) = sum_j w_j P_hj, and s_A the current rule with its budget matched to k under w
(threshold class y* fixed over the set; tie share s in [s_lo, s_hi]).
Terms:
  y <  y*: (x_h)_+          <= (U[q_h] - t L[P_h])_+
  y =  y*: (x)_+ - s x      <= max over the vertices of [L[q]-tU[P], U[q]-tL[P]] x [s_lo, s_hi]
  y >  y*, h in H_e:        (t P_h - q_h)_+ <= (t U[P_h] - L[q_h])_+
  y >  y*, h not in H_e:    (t P_h - q_h)_+ <= sum_j w_j P_hj (t - r_j)_+   (summed: one linear functional of w)
Every U[.] / L[.] is a certified bound of a linear functional over W_q (Lagrangian dual at the solver's multipliers).
Inner value: the largest B - A over all feasible w returned by the solver (and the saved extreme distributions).
Usage: .venv_cvx/bin/python bopt/ba_bound_wq.py TAG T [YE] [WINDOW]   (e.g. _full_afix 5 30 0; _uk2000_afix 2 45 3)"""
import sys, json, time, numpy as np
from scipy.stats import poisson
sys.path.insert(0, 'ident'); import lr_cvx as L, lr_cert as C
tag, T = sys.argv[1], float(sys.argv[2]); q = 3.841
d = np.load(f'ident/model_jp_pmax0.1{tag}.npz'); P, n, r, al, k = d['P'], d['n'], d['rate'], d['al'], float(d['k'])
P = np.where(P < 1e-12, 0, P); K = P.shape[1]; nb = P.shape[0] // 6
w0 = L.mle(P, n); pr = C.Problem(P, n, r, k, q, w0); zero = np.zeros(K)
feas = [w0]; log = []

def ub(c):
    """Certified upper bound of max_{w in W_q} c.w (falls back to max_j c_j if no multipliers)."""
    t0 = time.time(); w, v, mult = pr.solve(c, zero); feas.append(w)
    b = pr.dual_bound(mult, c, zero, 0.0) if mult is not None else float(c.max())
    b = max(b, float(c @ w)); log.append((float(c @ w), b, time.time() - t0)); return b
lb = lambda c: -ub(-c)
row = lambda y, f: y * 6 + f

# threshold class of the matched current rule
ny = n.reshape(nb, 6).sum(1); counts = np.repeat(np.arange(nb), ny.astype(int))
from ident_lib import rule_threshold
ystar, frac_obs = rule_threshold(counts, k)
gtf = lambda y: np.array([poisson.sf(y, T * l) for l in al]); eqf = lambda y: np.array([poisson.pmf(y, T * l) for l in al])
W = int(sys.argv[4]) if len(sys.argv) > 4 else 0       # half-width of the window of candidate threshold classes
s_rng = {}
for y in range(max(ystar - W, 0), ystar + W + 1):
    U_gt, L_gt, U_ge = ub(gtf(y)), lb(gtf(y)), ub(gtf(y) + eqf(y))
    if not (L_gt < k < U_ge):
        continue
    U_eq, L_eq = ub(eqf(y)), lb(eqf(y))
    s_rng[y] = (min(1.0, max(0.0, (k - U_gt) / U_eq)), min(1.0, max(0.0, (k - L_gt) / L_eq)))
assert ystar in s_rng, s_rng
if W > 0: assert min(s_rng) > max(ystar - W, 0) and max(s_rng) < ystar + W, ('enlarge the window', s_rng)
y_bot, y_top = min(s_rng), max(s_rng); s_lo, s_hi = s_rng[ystar]
gt = gtf(y_top)
Er_lo = lb(r)
print(f'y*={ystar} tie classes {s_rng} Er_lo={Er_lo:.6f}', flush=True)

def boxes(y, f):
    """Certified [L, U] of P_h and of q_h for h = (y, f)."""
    Ph = P[row(y, f)]; Qh = P[row(y, f)] * r
    return (lb(Ph), ub(Ph)), (lb(Qh), ub(Qh))
low = {(y, f): boxes(y, f) for y in range(y_bot) for f in range(min(y, 5) + 1)}   # f = 5 is the class F >= 5
eqc = {(y, f): boxes(y, f) for y in s_rng for f in range(min(y, 5) + 1)}
YE = int(sys.argv[3]) if len(sys.argv) > 3 else 30
He = [(y, f) for y in range(y_top + 1, YE + 1) for f in (0, 1)]
sel = {}
for h in He:   # only U[P_h] and L[q_h] enter the term (t P_h - q_h)_+
    Ph = P[row(*h)]; sel[h] = ((np.nan, ub(Ph)), (lb(Ph * r), np.nan)); print('box', h, sel[h], flush=True)
rest = gt - sum(P[row(*h)] for h in He)          # P(history in the remainder | atom), y > y*
rest = np.clip(rest, 0, None)

def bound(t, rem):
    tot = rem
    for (pl, ph), (ql, qh) in low.values(): tot += max(qh - t * pl, 0.0)
    for (y, f), ((pl, ph), (ql, qh)) in eqc.items():
        sl, sh = s_rng[y]; xl, xh = ql - t * ph, qh - t * pl; tot += max(max(x, 0.0) - s * x for x in (xl, xh) for s in (sl, sh))
    for (pl, ph), (ql, qh) in sel.values(): tot += max(t * ph - ql, 0.0)
    return tot / Er_lo

# t near the B threshold at the MLE
post = (P @ (w0 * r)) / np.maximum(P @ w0, 1e-300); pm = P @ w0; o = np.argsort(-post); cum = np.cumsum(pm[o])
t_mle = float(post[o][np.searchsorted(cum, k)])
res = []
for t in t_mle * np.array([0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5]):
    rem = ub(rest * np.maximum(t - r, 0)); b = bound(t, rem); res.append((float(t), float(rem / Er_lo), float(b)))
    print(f't={t:.5f} remainder={rem / Er_lo:.4f} bound={b:.4f}', flush=True)

# inner value over every feasible w met, with the budget-matched current rule
lam = np.unique(al); li = np.searchsorted(lam, al); pois = poisson.pmf(np.arange(nb)[None, :], T * lam[:, None])
def BA(w):
    wl = np.bincount(li, weights=w, minlength=len(lam)); py = wl @ pois
    s = np.zeros(nb); left = k
    for v in range(nb - 1, -1, -1):
        if left <= 1e-15: break
        tk = min(py[v], left); s[v] = tk / py[v] if py[v] > 0 else 0; left -= tk
    s[ystar + 1:] = 1.0                                   # every count above y* is selected
    rl = np.bincount(li, weights=w * r, minlength=len(lam)); A = rl @ (pois @ s) / (r @ w)
    qh = P @ (w * r); ph = P @ w; po = qh / np.maximum(ph, 1e-300); oo = np.argsort(-po); left = k; Bn = 0.0
    for c in oo:
        if left <= 0: break
        tk = min(ph[c], left); Bn += qh[c] * tk / ph[c] if ph[c] > 0 else 0; left -= tk
    return float(Bn / (r @ w) - A), float(A), float(Bn / (r @ w))
import glob
for f in glob.glob(f'ident/cert_world_jp_*_pmax0.1{tag}_q3.841.npy'): feas.append(np.load(f)[2])
inner = [BA(w) for w in feas if pr.drop(w) <= q + 1e-6]
ib = max(inner, key=lambda x: x[0])
out = dict(tag=tag, q=q, ystar=ystar, tie_classes={int(a): b for a, b in s_rng.items()}, Er_lo=Er_lo, He=f'y={y_top + 1}..{YE}, f in (0,1)', t_mle=t_mle,
           scan=res, BA_upper=min(b for _, _, b in res), BA_inner=ib[0], inner_at=dict(A=ib[1], B=ib[2]), BA_mle=BA(w0)[0],
           n_feasible=len(inner), n_solves=len(log), solve_seconds=sum(x[2] for x in log),
           fallback_bounds=int(sum(1 for x in log if x[1] == x[0])))
print(json.dumps(out, indent=1)); json.dump(out, open(f'bopt/ba_bound_wq{tag}.json', 'w'), indent=1)
