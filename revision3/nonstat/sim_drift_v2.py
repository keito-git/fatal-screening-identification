"""Drift simulation with the corrected Robbins capture and the history-only diagnostic R(4)/R(1) (years 1-5 only).
Same design as sim_drift.py: lambda_i ~ Gamma(0.3, mean 0.31/yr), history years 1-5, target year 6, top-10% rule."""
import json, sys, numpy as np
sys.path.insert(0, 'theory'); from robbins_fix_lib import robbins_capture, rule_shares, s_of
rng = np.random.default_rng(20261212); N, k = 400_000, 0.10
def run(cond, sigma=0.0):
    lam0 = rng.gamma(0.3, 0.31 / 0.3, N)
    if cond == 'year':
        g = np.array([1.0, 1.15, 0.9, 1.2, 0.85, 1.1]); L = lam0[:, None] * g[None]
    else:
        steps = rng.normal(0, sigma, (N, 6)); steps[:, 0] = rng.normal(0, sigma * 2, N)
        lw = np.cumsum(steps, 1); L = lam0[:, None] * np.exp(lw - lw.var(0) / 2)
    Y = rng.poisson(L); H = Y[:, :5].sum(1)
    pred = robbins_capture(H, H, k); ys, fr = rule_shares(H, k)
    true = float((s_of(H, ys, fr) * L[:, 5]).sum() / L[:, 5].sum())
    c = Y[:, :5] / Y[:, :5].mean(0)
    R = [float(np.mean([np.mean(c[:, t] * c[:, t + d]) - 1 for t in range(5 - d)])) for d in range(1, 5)]
    return dict(cond=cond, sigma=sigma, pred=100 * pred, true=100 * true, bias_pt=100 * (true - pred), R=R, R4_over_R1=R[3] / R[0])
res = [run('stationary', 0.0), run('year')] + [run('drift', s) for s in (0.1, 0.2, 0.3, 0.5)]
for r in res: print(json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items() if a != 'R'}))
json.dump(res, open('nonstat/sim_drift_v2.json', 'w'), indent=1)
