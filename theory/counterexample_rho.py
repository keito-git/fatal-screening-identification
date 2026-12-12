"""Item #8: two rate distributions with identical mean and variance (hence identical reliability rho at every T)
but different ceiling C(k) and achievable capture A(k,T). Exact expected values under Poisson counts, ties split."""
import numpy as np, json
from scipy.stats import poisson, gamma

def capture(atoms, wts, T, k, ymax=400):
    """C: top-k mass of G; A: expected share captured by ranking on Poisson(T*lam) count (ties split pro rata)."""
    atoms, wts = np.asarray(atoms, float), np.asarray(wts, float); mu = wts @ atoms
    o = np.argsort(-atoms); cw = np.cumsum(wts[o]); ca = np.cumsum(wts[o] * atoms[o])
    j = np.searchsorted(cw, k); C = (ca[j - 1] if j else 0) + (k - (cw[j - 1] if j else 0)) * atoms[o][j]
    y = np.arange(ymax + 1); py = poisson.pmf(y[:, None], T * atoms[None, :])  # (y, atom)
    mass = py @ wts; fat = py @ (wts * atoms)          # share of units / fatal-rate mass at count y
    left, A = k, 0.0
    for yy in y[::-1]:
        if mass[yy] <= 0: continue
        take = min(1.0, left / mass[yy]); A += take * fat[yy]; left -= take * mass[yy]
        if left <= 1e-15: break
    return C / mu, A / mu

mu, var, k, T = 0.02, 0.02**2 * 4, 0.10, 5    # mean fatal rate per unit-year and dispersion (illustrative)
rho = T * var / (T * var + mu)
# World 1: gamma with matched moments, discretised on quantiles
sh = mu**2 / var; sc = var / mu; qs = (np.arange(4000) + .5) / 4000
g_atoms = gamma.ppf(qs, sh, scale=sc); g_w = np.full(4000, 1 / 4000)
# World 2: two-point mixture with the same mean and variance: a small high-risk group
def two_point(pi):
    # atoms l0 (share 1-pi) and l1 (share pi): mean mu, variance var
    d = np.sqrt(var / (pi * (1 - pi))); return [mu - pi * d, mu + (1 - pi) * d], [1 - pi, pi]
out = {'mu': mu, 'var': var, 'T': T, 'k': k, 'rho': rho, 'worlds': {}}
for name, (at, ww) in {'gamma': (g_atoms, g_w), 'two_point_pi0.05': two_point(0.05), 'two_point_pi0.20': two_point(0.20)}.items():
    at = np.asarray(at); assert at.min() >= 0
    C, A = capture(at, ww, T, k); out['worlds'][name] = dict(C=C, A=A, gap=C - A, mean=float(np.dot(ww, at)), var=float(np.dot(ww, (at - np.dot(ww, at))**2)))
    print(f'{name:18s} mean {out["worlds"][name]["mean"]:.4f} var {out["worlds"][name]["var"]:.6f} rho {rho:.3f}  C {C:.3f}  A {A:.3f}  C-A {C-A:.3f}')
json.dump(out, open('theory/counterexample_rho.json', 'w'), indent=1)
