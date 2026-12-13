"""Write a copy of a saved model with the corrected current-rule vector (ident_lib.current_rule_vec_v2).
The rule threshold is rebuilt from the observed injury-count margin of the saved table (rows = count bins x 6 fatal cells).
Usage: python ident/fix_a.py TAG T   ->  ident/model_jp_pmax0.1{TAG}_afix.npz"""
import sys, numpy as np
sys.path.insert(0, 'ident'); from ident_lib import current_rule_vec_v2
tag, T = sys.argv[1], float(sys.argv[2]); src = sys.argv[3] if len(sys.argv) > 3 else f'ident/model_jp_pmax0.1{tag}.npz'
d = dict(np.load(src)); n = d['n']; ny = n.reshape(-1, 6).sum(1); assert ny[-1] == 0
counts = np.repeat(np.arange(len(ny)), ny.astype(int)); k = float(d['k'])
from ident_lib import rule_threshold
ystar, frac = rule_threshold(counts, k)
a_new = current_rule_vec_v2(d['al'], d['rate'], ystar, frac, T)
print(f'{tag}: y*={ystar} frac={frac:.4f}  max|a_new-a_old|={np.abs(a_new - d["a"]).max():.3e}')
d['a'] = a_new; out = src.replace('.npz', '_afix.npz'); np.savez(out, **d); print('saved', out)
