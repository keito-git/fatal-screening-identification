"""Mixing-distribution-free upper bound on the gain B - A of the best history-based rule over the current rule.

By the generalized Robbins identity, every quantity is a function of the cell probabilities P(y, f) of the history table:
  P_h m_h = (f + 1) / T * P(y + 1, f + 1)     (expected next-period fatal rate mass of history h = (y, f))
  E[r]    = E[F] / T
  A       = sum_h s_A(y) P_h m_h / E[r]       (current rule: top-k by y, ties split; budget matched to k under P)
  B       = max_{s: sum_h s_h P_h <= k} sum_h s_h P_h m_h / E[r]
Weak duality for the fractional knapsack gives, for every t >= 0 and every P,
  (B - A) E[r] <= sum_h [ (x_h)_+ - s_A(h) x_h ],  x_h = P_h m_h - t P_h,
because sum_h s_A(h) P_h = k. Each term involves at most two cells and is monotone in each, so its maximum over a box
that contains the likelihood set is available in closed form. The likelihood set is the multinomial profile-likelihood set
{P : 2 (l_max - l(P)) <= q}; its projection on any linear functional is the one-dimensional profile interval at the same q,
so every box edge below is valid for every P in the set at once. We report min over t of the bound divided by the lower
bound of E[r]. With q = 0 the bound equals the plug-in (empirical Robbins) value of B - A.

Usage: .venv_cvx/bin/python bopt/ba_bound.py {jp|uk2000} [q]"""
import sys, json, numpy as np
from scipy.optimize import brentq

ds = sys.argv[1]; q = float(sys.argv[2]) if len(sys.argv) > 2 else 3.841; k = 0.10
if ds == 'jp':
    D = np.load('bopt/jp_counts.npz'); T = 5
elif ds == 'jp2km':
    D = np.load('jp2km/counts_jp2km.npz'); T = 2
else:
    D = np.load(f'uk_abc/counts_{ds}.npz'); T = 2
Y, F = D['Yn'].astype(int), D['Yf'].astype(int); N = len(Y)
assert (F <= Y).all()

def ci(nc, q):
    """Profile-likelihood interval of a binomial proportion with count nc out of N (multinomial projection)."""
    if q == 0: return nc / N, nc / N
    def dev(p):
        a = nc * np.log(nc / (N * p)) if nc > 0 else 0.0
        b = (N - nc) * np.log((N - nc) / (N * (1 - p))) if nc < N else 0.0
        return 2 * (a + b) - q
    ph = nc / N
    lo = 0.0 if nc == 0 else brentq(dev, 1e-300, ph)
    hi = brentq(dev, max(ph, 1e-300) * (1 + 1e-12) if nc > 0 else 1e-300, 1 - 1e-15)
    return lo, hi

# observed table
keys, counts = np.unique(Y * 1000 + F, return_counts=True)
cnt = {(int(kk // 1000), int(kk % 1000)): int(c) for kk, c in zip(keys, counts)}
assert F.max() < 1000
nP = lambda y, f: cnt.get((y, f), 0)

# rule threshold of the current rule (from the data) and its range over the set
ys, ny = np.unique(Y, return_counts=True); left = k * N
for v, c in zip(ys[::-1], ny[::-1]):
    if c >= left: ystar = int(v); break
    left -= c
# classes whose selection share can vary over the set: L[P(Y>y)] < k < U[P(Y>=y)]; above them s=1, below s=0
def s_range(y):
    n_gt, n_eq = int((Y > y).sum()), int((Y == y).sum())
    Lgt, Ugt = ci(n_gt, q); Leq, Ueq = ci(n_eq, q)
    lo = 0.0 if Ueq == 0 else min(1.0, max(0.0, (k - Ugt) / Ueq))
    hi = 1.0 if Leq == 0 else min(1.0, max(0.0, (k - Lgt) / Leq))
    return lo, hi
tie_ys = [y for y in range(0, int(Y.max()) + 1) if ci(int((Y > y).sum()), q)[0] < k < ci(int((Y >= y).sum()), q)[1]] if q > 0 else [ystar]
y_top, y_bot = max(tie_ys), min(tie_ys)
s_rng = {y: s_range(y) for y in tie_ys}
s_lo, s_hi = s_rng[ystar]
# E[F] = sum_{j>=1} P(F >= j); the lower edge of each tail probability is valid for every P in the set at once
EF_lo = sum(ci(int((F >= j).sum()), q)[0] for j in range(1, int(F.max()) + 1))
Er_lo = EF_lo / T

# box edges for every cell that enters a term
memo = {}
def box(y, f):
    if (y, f) not in memo: memo[(y, f)] = ci(nP(y, f), q)
    return memo[(y, f)]
def qbox(y, f):   # P_h m_h = (f+1)/T P(y+1, f+1)
    lo, hi = box(y + 1, f + 1); return (f + 1) / T * lo, (f + 1) / T * hi

# cells with y > y*: observed ones individually, unobserved ones through the total mass of all unobserved cells
sel_obs = [(y, f) for (y, f) in cnt if y > y_top]
n_unobs_mass_hi = ci(0, q)[1]   # all cells with zero count together have zero count: one binomial projection
low_cells = [(y, f) for y in range(0, y_bot) for f in range(0, y + 1)]
eq_cells = [(y, f) for y in tie_ys for f in range(0, y + 1)]
# note: unobserved cells with y < y* or y = y* are included individually above (their count is 0)
pre_sel = [(box(*h), qbox(*h)) for h in sel_obs]
pre_low = [(box(*h), qbox(*h)) for h in low_cells]
pre_eq = [(box(*h), qbox(*h), s_rng[h[0]]) for h in eq_cells]

def bound(t):
    tot = 0.0
    for (pl, ph), (ql, qh) in pre_sel: tot += max(t * ph - ql, 0.0)           # (t P - q)_+ for A-selected histories
    tot += t * n_unobs_mass_hi                                                 # unobserved selected histories: (tP - q)_+ <= tP
    for (pl, ph), (ql, qh) in pre_low: tot += max(qh - t * pl, 0.0)           # (q - t P)_+ for A-unselected histories
    for (pl, ph), (ql, qh), (sl, sh) in pre_eq:                                # tie classes: max of (x)_+ - s x over the box
        xl, xh = ql - t * ph, qh - t * pl
        tot += max(max(x, 0.0) - s * x for x in (xl, xh) for s in (sl, sh))
    return tot / Er_lo

ts = np.concatenate([[0.0], np.logspace(-6, 1, 1400)])
bs = np.array([bound(t) for t in ts]); i = int(np.argmin(bs))
out = dict(dataset=ds, q=q, T=T, N=N, ystar=ystar, tie_classes=tie_ys, tie_share_range=[s_lo, s_hi], Er_lo=Er_lo, t_best=float(ts[i]), BA_upper=float(bs[i]),
           n_observed_cells=len(cnt), unobserved_mass_hi=n_unobs_mass_hi)

# plug-in check at the empirical table: direct greedy B - A
if q == 0:
    hist = {}
    for (y, f) in set(list(cnt) + [(y - 1, f - 1) for (y, f) in cnt if y >= 1 and f >= 1] + low_cells + eq_cells):
        Ph = nP(y, f) / N; Qh = (f + 1) / T * nP(y + 1, f + 1) / N
        if Ph > 0 or Qh > 0: hist[(y, f)] = (Ph, Qh)
    Er = sum(f * c for (y, f), c in cnt.items()) / N / T
    sA = lambda y: 1.0 if y > ystar else (s_lo if y == ystar else 0.0)
    A = sum(sA(y) * Qh for (y, f), (Ph, Qh) in hist.items()) / Er
    order = sorted(hist.items(), key=lambda kv: -(kv[1][1] / kv[1][0] if kv[1][0] > 0 else np.inf))
    left, Bn = k, 0.0
    for (h, (Ph, Qh)) in order:
        if Ph == 0: Bn += Qh; continue   # history with zero estimated mass but positive rate mass: selected at no cost
        tk = min(Ph, left); Bn += Qh * tk / Ph; left -= tk
        if left <= 0: break
    out.update(A_plugin=A, B_plugin=Bn / Er, BA_plugin_direct=Bn / Er - A)
print(json.dumps(out, indent=1))
json.dump(out, open(f'bopt/ba_bound_{ds}_q{q}.json', 'w'), indent=1)
