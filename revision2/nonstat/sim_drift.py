"""Simulation for reviewer #12: does the Robbins prediction of the next-year capture survive (i) a uniform year effect and
(ii) unit-specific drift of the relative risk? Also reports the lag-moment ratio R(5)/R(1) used as the diagnostic.
lambda_i ~ Gamma(0.3, mean 0.31/yr); history years 1..5, target year 6; rule = top 10% by 5-year count (ties split)."""
import json, numpy as np
rng = np.random.default_rng(20261212); N, k, T = 400_000, 0.10, 5
def run(cond, sigma=0.0):
    lam0 = rng.gamma(0.3, 0.31 / 0.3, N)
    if cond == 'year':
        g = np.array([1.0, 1.15, 0.9, 1.2, 0.85, 1.1]); L = lam0[:, None] * g[None]
    else:
        steps = rng.normal(0, sigma, (N, 6)); steps[:, 0] = rng.normal(0, sigma * 2, N)  # start off the stationary point
        lw = np.cumsum(steps, 1); L = lam0[:, None] * np.exp(lw - lw.var(0) / 2)   # keep the yearly mean roughly fixed
    Y = rng.poisson(L)
    H = Y[:, :5].sum(1); Z = Y[:, 5]
    m = np.bincount(H).astype(float)
    rate = np.zeros(len(m)); rate[:-1] = np.arange(1, len(m)) * m[1:] / np.maximum(m[:-1], 1)
    left = k * N; s = np.zeros(len(m))
    for h in range(len(m) - 1, -1, -1):
        if left <= 0: break
        t = min(m[h], left); s[h] = t / m[h] if m[h] else 0; left -= t
    pred = (s * m * rate).sum() / (m * rate).sum()
    true = (s[H] * L[:, 5]).sum() / L[:, 5].sum()          # expected capture given the history (no target noise)
    c = Y / Y.mean(0)
    R = [np.mean([np.mean(c[:, t] * c[:, t + d]) - 1 for t in range(6 - d)]) for d in range(1, 6)]
    return dict(cond=cond, sigma=sigma, pred=100 * pred, true=100 * true, bias_pt=100 * (true - pred), R=R, R5_over_R1=R[4] / R[0])
res = [run('stationary', 0.0), run('year')] + [run('drift', s) for s in (0.1, 0.2, 0.3, 0.5)]
for r in res: print(json.dumps(r))
json.dump(res, open('nonstat/sim_drift.json', 'w'), indent=1)
