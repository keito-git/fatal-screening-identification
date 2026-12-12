"""A, B, C at the NPMLE (and at saved range-end worlds if present) for a saved model. Usage: .venv_cvx/bin/python uk_abc/abc_point.py TAG"""
import sys, json, glob, numpy as np
sys.path.insert(0, 'ident'); import lr_cvx as L
tag = sys.argv[1]; d = np.load(f'ident/model_jp_pmax0.1{tag}.npz'); P, n, r, a, k = d['P'], d['n'], d['rate'], d['a'], float(d['k'])
P = np.where(P < 1e-12, 0, P)
def abc(w):
    q = P @ w; num = P @ (w * r); post = np.where(q > 0, num / np.maximum(q, 1e-300), 0)
    o = np.argsort(-post); left = k; B = 0.0
    for c in o:
        if left <= 0: break
        t = min(q[c], left); B += num[c] * (t / q[c]) if q[c] > 0 else 0; left -= t
    tot = r @ w
    return dict(A=float(a @ w / tot), B=float(B / tot), C=float(r @ L.greedy_v(w, r, k) / tot), budget_A=float((a / np.where(r > 0, r, np.inf)) @ w))
w = L.mle(P, n); out = {'mle': abc(w)}
for f in glob.glob(f'ident/cert_world_jp_*_pmax0.1{tag}_q3.841.npy'):
    out[f.split('world_jp_')[1].split('_pmax')[0]] = abc(np.load(f)[2])
print(json.dumps(out)); json.dump(out, open(f'uk_abc/abc{tag}.json', 'w'), indent=1)
