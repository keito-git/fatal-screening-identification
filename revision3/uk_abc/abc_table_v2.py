"""Table of A, B, C (v2, corrected rule shares) under the estimate and the two range-end distributions.
A: injury-count rule with the budget matched to k exactly under each distribution (computed on the latent atoms).
B: best rule on the history cells, plus the rate share of units whose count lies beyond the cell grid
   (both rules select them, since their count exceeds every threshold). C: greedy oracle.
Usage: .venv_cvx/bin/python uk_abc/abc_table_v2.py"""
import sys, json, numpy as np
from scipy.stats import poisson
sys.path.insert(0, 'ident'); import lr_cvx as L
runs = [('jp', 'pmax0.1', '_full', 5), ('jp', 'pmax0.2', '_full', 5), ('jp_finep', 'pmax0.1', '_finep', 5), ('gb', 'pmax0.1', '_uk2000', 2)]
out = {}
for nmset, pm, tag, T in runs:
    d = np.load(f'ident/model_jp_{pm}{tag}_afix.npz'); P, n, r, al, k = d['P'], d['n'], d['rate'], d['al'], float(d['k'])
    P = np.where(P < 1e-12, 0, P); nb = P.shape[0] // 6; ymax_cell = nb - 1
    ws = {'mle': L.mle(P, n)}
    for g in ['gap_min', 'gap_max']:
        fa = f'ident/cert_world_jp_{g}_{pm}{tag}_afix_q3.841.npy'   # range ends from the corrected run, if present
        fo = f'ident/cert_world_jp_{g}_{pm}{tag}_q3.841.npy'
        import os; ws[g] = np.load(fa if os.path.exists(fa) else fo, allow_pickle=True)[2]
        print('world', g, fa if os.path.exists(fa) else fo)
    for g, w in ws.items():
        tot = r @ w
        def bud(y, f): return float((poisson.sf(y, T * al) + f * poisson.pmf(y, T * al)) @ w)
        y = 0
        while bud(y, 0) > k: y += 1
        f = (k - bud(y, 0)) / float(poisson.pmf(y, T * al) @ w)
        A = float(((poisson.sf(y, T * al) + f * poisson.pmf(y, T * al)) * r) @ w / tot)
        # B - A on the history cells, both with budget k on the cell mass (any mass the cell grid truncates has a count
        # above every threshold, so both rules would select it; it cancels in B - A)
        q = P @ w; num = P @ (w * r); post = np.where(q > 0, num / np.maximum(q, 1e-300), 0)
        def fill(order):
            left = k; v = 0.0
            for c in order:
                if left <= 0: break
                t = min(q[c], left); v += num[c] * (t / q[c]) / tot if q[c] > 0 else 0; left -= t
            return v
        yc = np.repeat(np.arange(nb), 6)
        Bc = fill(np.argsort(-post, kind='stable'))
        qy = np.bincount(yc, weights=q, minlength=nb); sy = np.zeros(nb); left = k   # count rule, ties split in proportion
        for v in range(nb - 1, -1, -1):
            if left <= 1e-15: break
            t = min(qy[v], left); sy[v] = t / qy[v] if qy[v] > 0 else 0; left -= t
        Ac = float(sy[yc] @ num / tot)
        B = A + (Bc - Ac); tail = 1 - float(q.sum())
        C = float(r @ L.greedy_v(w, r, k) / tot)
        out[f'{nmset}_{pm}_{g}'] = dict(A=100 * A, B=100 * B, C=100 * C, BA=100 * (B - A), CB=100 * (C - B), tail=100 * tail, ystar=y, frac=f)
        print(nmset, pm, g, {kk: round(v, 2) for kk, v in out[f'{nmset}_{pm}_{g}'].items()}, flush=True)
json.dump(out, open('uk_abc/abc_table_v2.json', 'w'), indent=1)
