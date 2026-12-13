"""Coverage of the mixing-distribution-free upper bound on B - A (reviewer 4, item 4).
For a known distribution G (atoms of rate and fatal share with weights w), simulate the Japanese history table
(N units, T = 5 years), compute the model-free bound of bopt/ba_bound.py at several likelihood thresholds q,
and compare it with the true B - A under G (budget-matched current rule, best history rule; cells of the model table).
Usage: .venv_cvx/bin/python bopt/ba_bound_sim.py WORLD NREP SEED   (WORLD: mle | gap_min | gap_max | spread)"""
import sys, json, time, numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson
sys.path.insert(0, 'ident'); import lr_cvx as L
world, nrep, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
QS = [3.841, 6.635, 10.0, 20.0]; k = 0.10; T = 5
d = np.load('ident/model_jp_pmax0.1_full_afix.npz'); P, n, r, al, ap = d['P'], d['n'], d['rate'], d['al'], d['ap']
P = np.where(P < 1e-12, 0, P); nb = P.shape[0] // 6; N = int(n.sum())
if world in ('mle', 'spread'):
    w = L.mle(P, n)
else:
    w = np.load(f'ident/cert_world_jp_{world}_pmax0.1_full_afix_q3.841.npy')[2]
if world == 'spread':
    # stress test: at every rate, move the weight to the smallest and the largest fatal share on the grid while keeping
    # the mean fatal share of that rate; this maximizes the variation of the fatal share and hence B - A
    pmin, pmax_ = ap.min(), ap.max(); w2 = np.zeros_like(w)
    for l in np.unique(al):
        m = al == l; wl = w[m].sum()
        if wl <= 0: continue
        pbar = (w[m] * ap[m]).sum() / wl; pi = (pbar - pmin) / (pmax_ - pmin)
        jmin = np.nonzero(m & (ap == pmin))[0][0]; jmax = np.nonzero(m & (ap == pmax_))[0][0]
        w2[jmin] += wl * (1 - pi); w2[jmax] += wl * pi
    w = w2
w = np.clip(w, 0, None); w = w / w.sum()

def true_BA(w):
    lam = np.unique(al); li = np.searchsorted(lam, al); pois = poisson.pmf(np.arange(nb)[None, :], T * lam[:, None])
    wl = np.bincount(li, weights=w, minlength=len(lam)); py = wl @ pois
    s = np.zeros(nb); left = k
    for v in range(nb - 1, -1, -1):
        if left <= 1e-15: break
        tk = min(py[v], left); s[v] = tk / py[v] if py[v] > 0 else 0; left -= tk
    ystar = int(np.max(np.nonzero(s < 1)[0])) if (s < 1).any() else 0
    s[ystar + 1:] = 1.0
    rl = np.bincount(li, weights=w * r, minlength=len(lam)); A = rl @ (pois @ s) / (r @ w)
    qh = P @ (w * r); ph = P @ w; po = qh / np.maximum(ph, 1e-300); oo = np.argsort(-po); left = k; Bn = 0.0
    for c in oo:
        if left <= 0: break
        tk = min(ph[c], left); Bn += qh[c] * tk / ph[c] if ph[c] > 0 else 0; left -= tk
    return float(Bn / (r @ w) - A)

def ci(nc, q, N):
    def dev(p):
        a = nc * np.log(nc / (N * p)) if nc > 0 else 0.0
        b = (N - nc) * np.log((N - nc) / (N * (1 - p))) if nc < N else 0.0
        return 2 * (a + b) - q
    ph = nc / N
    lo = 0.0 if nc == 0 else brentq(dev, 1e-300, ph)
    hi = 1.0 if nc == N else brentq(dev, max(ph, 1e-300) * (1 + 1e-12) if nc > 0 else 1e-300, 1 - 1e-15)
    return lo, hi

def bound(Y, F, q):
    """Same computation as bopt/ba_bound.py (model-free bound over the multinomial likelihood set at level q)."""
    N = len(Y); keys, counts = np.unique(Y * 1000 + F, return_counts=True)
    cnt = {(int(a // 1000), int(a % 1000)): int(c) for a, c in zip(keys, counts)}; nP = lambda y, f: cnt.get((y, f), 0)
    ymax = int(Y.max()); gtc = np.bincount(Y, minlength=ymax + 2)[::-1].cumsum()[::-1]   # gtc[y] = #(Y >= y)
    ngt = lambda y: int(gtc[y + 1]) if y + 1 <= ymax else 0; nge = lambda y: int(gtc[y]) if y <= ymax else 0
    tie = [y for y in range(0, ymax + 1) if ci(ngt(y), q, N)[0] < k < ci(nge(y), q, N)[1]]
    def s_range(y):
        Lgt, Ugt = ci(ngt(y), q, N); Leq, Ueq = ci(nge(y) - ngt(y), q, N)
        lo = 0.0 if Ueq == 0 else min(1.0, max(0.0, (k - Ugt) / Ueq)); hi = 1.0 if Leq == 0 else min(1.0, max(0.0, (k - Lgt) / Leq))
        return lo, hi
    s_rng = {y: s_range(y) for y in tie}; y_top, y_bot = max(tie), min(tie)
    EF_lo = sum(ci(int((F >= j).sum()), q, N)[0] for j in range(1, int(F.max()) + 1)); Er_lo = EF_lo / T
    memo = {}
    def box(y, f):
        if (y, f) not in memo: memo[(y, f)] = ci(nP(y, f), q, N)
        return memo[(y, f)]
    qbox = lambda y, f: tuple((f + 1) / T * v for v in box(y + 1, f + 1))
    sel = [(box(*h), qbox(*h)) for h in cnt if h[0] > y_top]; um = ci(0, q, N)[1]
    low = [(box(y, f), qbox(y, f)) for y in range(0, y_bot) for f in range(0, y + 1)]
    eq = [(box(y, f), qbox(y, f), s_rng[y]) for y in tie for f in range(0, y + 1)]
    def b(t):
        tot = sum(max(t * ph - ql, 0.0) for (pl, ph), (ql, qh) in sel) + t * um
        tot += sum(max(qh - t * pl, 0.0) for (pl, ph), (ql, qh) in low)
        for (pl, ph), (ql, qh), (sl, sh) in eq:
            xl, xh = ql - t * ph, qh - t * pl; tot += max(max(x, 0.0) - s * x for x in (xl, xh) for s in (sl, sh))
        return tot / Er_lo
    ts = np.concatenate([[0.0], np.logspace(-6, 1, 400)])
    return float(min(b(t) for t in ts)), tie

truth = true_BA(w); rng = np.random.default_rng(seed); res = []
for rep in range(nrep):
    t0 = time.time(); j = rng.choice(len(w), size=N, p=w)
    Y = rng.poisson(T * al[j]); F = rng.binomial(Y, ap[j])
    row = dict(rep=rep)
    for q in QS:
        bq, tie = bound(Y, F, q); row[f'q{q}'] = bq; row[f'tie{q}'] = tie
    res.append(row); print(json.dumps(row), f'{time.time() - t0:.1f}s', flush=True)
out = dict(world=world, truth=truth, N=N, nrep=nrep, seed=seed,
           coverage={str(q): float(np.mean([x[f'q{q}'] >= truth for x in res])) for q in QS},
           mean_bound={str(q): float(np.mean([x[f'q{q}'] for x in res])) for q in QS}, reps=res)
print(json.dumps({kk: v for kk, v in out.items() if kk != 'reps'}, indent=1))
json.dump(out, open(f'bopt/ba_bound_sim_{world}.json', 'w'), indent=1)
