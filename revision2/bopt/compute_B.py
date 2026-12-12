"""History-optimal capture B (best rule using the full (Y,F) history) vs A and C.
B(G): top-k share of E_G[r | Y,F] weighted by P_G(Y,F).  Data rule: rank cells by posterior mean under the NPMLE.
Generalized Robbins identity: E[r h(Y,F)] = E[F h(Y-1,F-1)] / T  -> model(G)-free estimate of any fixed rule."""
import sys, json, numpy as np
sys.path.insert(0, 'ident'); import lr_cvx as L
pmax = sys.argv[1]; k = 0.10; T = 5
d = np.load(f'ident/model_jp_pmax{pmax}_full.npz'); P, n, r, a = d['P'], d['n'], d['rate'], d['a']
D = np.load('bopt/jp_counts.npz'); Yn, Yf, Z = D['Yn'], D['Yf'], D['Z']
NB = P.shape[0] // 6; ymax = NB - 2
cell = np.minimum(Yn, ymax + 1) * 6 + np.minimum(Yf, 5)
def topk(score, mass, k):
    o = np.argsort(-score, kind='stable'); s = np.zeros_like(score); left = k * mass.sum()
    for c in o:
        if left <= 0 or mass[c] <= 0: continue
        t = min(mass[c], left); s[c] = t / mass[c]; left -= t
    return s
def post(w):
    q = P @ w; m = (P * r[None]) @ w; return q, np.where(q > 0, m / np.maximum(q, 1e-300), 0)
def B_of(w):
    q, m = post(w); s = topk(m, q, k); return float((s * q * m).sum() / (q * m).sum()), s
def cap_of(w, s):
    q, m = post(w); return float((s * q * m).sum() / (q * m).sum())
def C_of(w):
    o = np.argsort(-r); cw = np.cumsum(w[o]); cr = np.cumsum(w[o] * r[o]) / (w @ r)
    return float(np.interp(k, np.concatenate([[0], cw]), np.concatenate([[0], cr])))
pois_sel = a / np.where(r > 0, r, 1)   # P(selected | lambda) of the injury-count rule (a = sel_prob * r)
out = {'pmax': float(pmax)}
w_hat = L.mle(P, n); np.save(f'bopt/mle_pmax{pmax}.npy', w_hat)
worlds = {'mle': w_hat}
for nm in ['gap_min', 'gap_max']:
    try: worlds[nm] = np.load(f'ident/cert_world_jp_{nm}_pmax{pmax}_full_q3.841.npy')[2]
    except FileNotFoundError: pass
# data rule: rank cells by MLE posterior mean, select top-k meshes
_, m_hat = post(w_hat); ncell = np.bincount(cell, minlength=P.shape[0]).astype(float)
s_data = topk(m_hat, ncell, k); s_i = s_data[cell]
# generalized Robbins estimate: sum_i F_i s(Y_i-1, F_i-1) / sum F_i
cm1 = np.where(Yf > 0, np.minimum(np.maximum(Yn - 1, 0), ymax + 1) * 6 + np.minimum(np.maximum(Yf - 1, 0), 5), -1)
rob = float((Yf * np.where(cm1 >= 0, s_data[np.maximum(cm1, 0)], 0)).sum() / Yf.sum())
out['data_rule'] = dict(selected_share=float(s_i.mean()), realized_2024=float((s_i * Z).sum() / Z.sum()), robbins_pred=rob)
for nm, w in worlds.items():
    Bw, _ = B_of(w)
    out[nm] = dict(A=float(w @ a / (w @ r)), B=Bw, C=C_of(w), cap_data_rule=cap_of(w, s_data),
                   budget_injury_rule=float(w @ pois_sel), budget_data_rule=float((s_data * (P @ w)).sum()),
                   lr_stat=float(2 * (n[n > 0] @ (np.log(P[n > 0] @ w_hat) - np.log(np.maximum(P[n > 0] @ w, 1e-300))))))
json.dump(out, open(f'bopt/B_pmax{pmax}.json', 'w'), indent=1); print(json.dumps(out, indent=1))
