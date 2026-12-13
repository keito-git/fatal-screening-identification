"""Corrected current-rule vector for the aggregated-table model (13 injury-count classes).
The rule threshold y* and tie fraction depend only on the raw counts, so they are taken from the
full-table model of the same data; the vector is then rebuilt on the atoms of the aggregated model.
Usage: python ident/fix_a_agg.py PMAX  ->  ident/model_jp_pmax{PMAX}_afix.npz"""
import sys, numpy as np
sys.path.insert(0, 'ident'); from ident_lib import current_rule_vec_v2, rule_threshold
pmax = sys.argv[1]
f = np.load(f'ident/model_jp_pmax{pmax}_full.npz'); ny = f['n'].reshape(-1, 6).sum(1); assert ny[-1] == 0
counts = np.repeat(np.arange(len(ny)), ny.astype(int)); ystar, frac = rule_threshold(counts, float(f['k']))
d = dict(np.load(f'ident/model_jp_pmax{pmax}.npz'))
a_new = current_rule_vec_v2(d['al'], d['rate'], ystar, frac, 5.0)
print(f'y*={ystar} frac={frac:.4f} max|a_new-a_old|={np.abs(a_new - d["a"]).max():.3e}')
d['a'] = a_new; out = f'ident/model_jp_pmax{pmax}_afix.npz'; np.savez(out, **d); print('saved', out)
