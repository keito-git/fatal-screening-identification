"""Table 6: likelihood-ratio statistic on expected data, 2 N KL(P_T'(G_true) || P_T'(G_alt)), between the NPMLE and the
two range-end distributions of the five-year analysis (pmax=0.1). Needs ident/model_jp_pmax0.1_asimovT{5,10,20}.npz."""
import numpy as np
w_ref = np.load('bopt/mle_pmax0.1.npy'); N = 1044435
W = {nm: np.load(f'ident/cert_world_jp_{nm}_pmax0.1_full_afix_q3.841.npy')[2] for nm in ['gap_min', 'gap_max']}; W['mle'] = w_ref
def kl2(P, wt, wa):
    pt = P @ wt; pa = P @ wa; m = pt > 0; return 2 * N * np.sum(pt[m] * np.log(pt[m] / np.maximum(pa[m], 1e-300)))
for t in [5, 10, 20]:
    P = np.load(f'ident/model_jp_pmax0.1_asimovT{t}.npz')['P']
    for a, b in [('mle', 'gap_min'), ('mle', 'gap_max'), ('gap_min', 'mle'), ('gap_max', 'mle'), ('gap_min', 'gap_max'), ('gap_max', 'gap_min')]:
        print(f"T'={t} truth={a:8s} alt={b:8s} {kl2(P, W[a], W[b]):9.2f}")
