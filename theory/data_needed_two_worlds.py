"""Item #2: how much data would separate the two well-fitting Japanese worlds (pmax 0.1, full table)?
Expected likelihood-ratio statistic for N meshes observed T years: E[2 log LR] = 2 N KL(P_T(world_max) || P_T(world_min)),
where P_T is the distribution of the (injury count, fatal count) pair after T years under the thinning model. The two worlds
are recovered on the (lambda, p) grid; their current-rule capture is the same (66.0%) but their ceilings differ (68.9% vs 82.7%)."""
import numpy as np, json
from scipy.stats import poisson, binom
al, ap, wmin = np.load('ident/cert_world_jp_gap_min_pmax0.1_full_q3.841.npy')
_, _, wmax = np.load('ident/cert_world_jp_gap_max_pmax0.1_full_q3.841.npy')
lam_u = np.unique(al); p_u = np.unique(ap)

def pair_dist(w, T, nmax=None):
    """Distribution over (n, f) with n up to nmax, f up to n (exact thinning: f|n ~ Bin(n,p))."""
    nmax = nmax or int(max(lam_u) * T * 1.5 + 60); ns = np.arange(nmax + 1); D = np.zeros((nmax + 1, 8))  # fatal 0..6, 7+
    for lv in lam_u:
        sel = (al == lv) & (w > 1e-14)
        if not sel.any(): continue
        pn = poisson.pmf(ns, T * lv)
        for pv, ww in zip(ap[sel], w[sel]):
            bf = np.stack([binom.pmf(f, ns, pv) for f in range(7)] + [binom.sf(6, ns, pv)], 1)
            D += ww * pn[:, None] * bf
    return D

out = {}
for T in [5, 10, 20, 50, 100]:
    P1, P0 = pair_dist(wmax, T), pair_dist(wmin, T)
    m = P1 > 1e-300
    kl = float((P1[m] * (np.log(P1[m]) - np.log(np.maximum(P0[m], 1e-300)))).sum())
    kl2 = float((P0[m] * (np.log(np.maximum(P0[m], 1e-300)) - np.log(P1[m]))).sum())
    N_need = 3.841 / (2 * min(kl, kl2)); N_need80 = (1.96 + 0.84)**2 / (2 * min(kl, kl2))   # ~80% power (non-central approx)
    out[T] = dict(KL_per_mesh=min(kl, kl2), E2logLR_at_Japan_N=2 * 1_044_435 * min(kl, kl2), meshes_needed_crit=N_need, meshes_needed_80power=N_need80)
    print(f'T={T:3d}  KL/mesh {min(kl,kl2):.3e}  E[2logLR] at N=1.04M: {out[T]["E2logLR_at_Japan_N"]:.2f}  meshes for 80% power: {N_need80:,.0f}')
json.dump(out, open('theory/data_needed_two_worlds.json', 'w'), indent=1)
