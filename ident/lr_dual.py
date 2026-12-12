"""Certified outer bounds for profile-likelihood ranges via Lagrangian duality (any dual point gives a valid bound).
Primal:  max_w c.w + max_{0<=v<=w, sum v=k} d.v   s.t. w in simplex, sum_i n_i log((R w)_i) >= -q/2,
R = P_obs / q_hat (the MLE has value 0).  With beta_i = mu n_i exp(u_i) the dual function is
  D(u, mu, delta) = max_j [c_j + (d_j - delta)_+ + mu S_j(u)] + delta k + mu (q/2 - sum_i n_i (1 + u_i)),
  S_j(u) = sum_i n_i exp(u_i) R_ij.
A smoothed D is minimised with L-BFGS; the EXACT D at the result is returned, so the bound is valid whatever the optimiser does."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax, expit

def _parts(x, R, n, d):
    m = R.shape[0]; u, s = x[:m], x[m]; mu = np.exp(s); dl = x[m + 1] if d is not None else 0.0
    return u, mu, dl

def D_exact(x, c, d, R, n, q, k):
    u, mu, dl = _parts(x, R, n, d)
    h = c + mu * (R.T @ (n * np.exp(u))) + (np.maximum(d - dl, 0) if d is not None else 0)
    return h.max() + (dl * k if d is not None else 0) + mu * (q / 2 - (n * (1 + u)).sum())

def D_smooth(x, c, d, R, n, q, k, tau):
    m = R.shape[0]; u, mu, dl = _parts(x, R, n, d); e = n * np.exp(u)
    S = R.T @ e; h = c + mu * S
    if d is not None: uu = (d - dl) / tau; h = h + tau * np.logaddexp(0, uu)
    pj = softmax(h / tau); f = tau * logsumexp(h / tau) + mu * (q / 2 - (n * (1 + u)).sum())
    g = np.zeros_like(x)
    g[:m] = mu * (e * (R @ pj) - n)
    g[m] = mu * (pj @ S + q / 2 - (n * (1 + u)).sum())
    if d is not None: f += dl * k; g[m + 1] = k - (pj * expit(uu)).sum()
    return f, g

def dual_ub(c, d, R, n, q, k=0.0, x0=None):
    m = R.shape[0]
    sc = max(np.abs(c).max(), (np.abs(d).max() if d is not None else 0), 1e-300)
    c, d = c / sc, (d / sc if d is not None else None)            # work on unit scale, rescale at the end
    given = x0 is not None
    if x0 is None:
        x0 = np.zeros(m + 1 + (d is not None)); x0[m] = np.log(1e-3)
        if d is not None: x0[m + 1] = np.quantile(d, 0.9)
    best, xb = D_exact(x0, c, d, R, n, q, k), x0
    pre = np.ones(len(x0)); pre[:m] = 1 / np.sqrt(n)            # x = pre * x_tilde
    fs = lambda xt, *a: (lambda f, g: (f, g * pre))(*D_smooth(xt * pre, *a))
    starts = [None] if given else [-2, -4, -6, -8]
    for s0 in starts:                                              # several starting multipliers
        x = xb.copy()
        if s0 is not None: x[m] = s0 * np.log(10)
        for tau in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
            r = minimize(fs, x / pre, args=(c, d, R, n, q, k, tau), jac=True, method='L-BFGS-B', options=dict(maxiter=20000, maxcor=30))
            x = r.x * pre; v = D_exact(x, c, d, R, n, q, k)
            if v < best: best, xb = v, x.copy()
    return best * sc, xb
