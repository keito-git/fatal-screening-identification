"""Expected-data ('Asimov') model for a hypothetical T'-year history: n = N * P_T'(G_ref), G_ref = NPMLE (T=5, pmax).
Ranges computed on these counts approximate the typical width of the profile-likelihood ranges with a T'-year history.
Usage: python ident/export_asimov.py PMAX TPRIME   (global python; needs only numpy/scipy)"""
import sys, numpy as np
from scipy.stats import poisson
sys.path.insert(0, 'ident'); from ident_lib import build
pmax, Tp = float(sys.argv[1]), int(sys.argv[2]); k = 0.10
D = np.load('bopt/jp_counts.npz'); Yn5 = D['Yn']; N = len(Yn5); ymax = int(Yn5.max()) * Tp // 5
assert int(Yn5.max()) * Tp % 5 == 0
w_ref = np.load(f'bopt/mle_pmax{pmax}.npy')
fake = np.zeros(10, int); fake[0] = ymax
edges = list(range(0, ymax + 2)) + [10**6]
M = build(fake, np.zeros(10, int), Tp, edges, YF=5, nlam=80, pmax=pmax)
assert len(M['al']) == len(w_ref)
P = M['cell']; n = N * (P @ w_ref); n[n < 1e-6] = 0.0
# injury-count rule for the T'-year history: top-k share by Y under the expected distribution
ns = np.arange(M['nmax'] + 1); qy = M['pois'].T @ w_ref.reshape(len(M['lam']), len(M['pg'])).sum(1)
share = np.zeros_like(qy); left = k
for y in range(len(qy) - 1, -1, -1):
    if left <= 0: break
    t = min(qy[y], left); share[y] = t / qy[y] if qy[y] > 0 else 0; left -= t
sel = M['pois'] @ share
a = np.repeat(sel, len(M['pg'])) * M['rate']
np.savez(f'ident/model_jp_pmax{pmax}_asimovT{Tp}.npz', P=P, n=n, rate=M['rate'], a=a, al=M['al'], ap=M['ap'], k=k)
print('saved', P.shape, 'N', n.sum(), 'A_ref', (a @ w_ref) / (M['rate'] @ w_ref))
