"""Japan with the British design (external review 3, item 12): 2-km cells (4 x 4 blocks of 500-m meshes), history 2022-2023
(T=2), target 2024, universe = cells with at least one injury crash in 2020-2021 (fixed before the history window).
Saves the counts, the Robbins prediction and the bivariate model (pmax 0.1, full table) for the A-B-C analysis.
Usage: python3 jp2km/export_jp2km.py"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'ident'); sys.path.insert(0, 'theory')
from ident_lib import build, current_rule_vec, rule_threshold, current_rule_vec_v2
from robbins_fix_lib import robbins_capture, rule_shares, s_of
SRC = 'data_root/jp_mesh/'
cm = pd.read_parquet(SRC + 'crash_mesh_year.parquet'); cm['cx'] = cm.ix // 4; cm['cy'] = cm.iy // 4
units = cm[cm.year.between(2020, 2021) & (cm.n > 0)][['cy', 'cx']].drop_duplicates().set_index(['cy', 'cx']).index
cnt = lambda col, yrs: cm[cm.year.isin(yrs)].groupby(['cy', 'cx'])[col].sum().reindex(units, fill_value=0).to_numpy().astype(int)
T, k = 2, 0.10
Yn, Yf, Z = cnt('n', [2022, 2023]), cnt('fatal', [2022, 2023]), cnt('fatal', [2024])
fat24_all = int(cm[cm.year == 2024].fatal.sum())
ys, fr = rule_shares(Yn, k)
info = dict(units=len(units), fatal2024_total=fat24_all, fatal2024_in_universe=int(Z.sum()), Yn_max=int(Yn.max()),
            A_robbins=robbins_capture(Yn, Yf, k), A_realized=float((s_of(Yn, ys, fr) * Z).sum() / Z.sum()))
print(json.dumps(info), flush=True)
np.savez('jp2km/counts_jp2km.npz', Yn=Yn, Yf=Yf, Z=Z)
edges = list(range(0, int(Yn.max()) + 2)) + [10**6]
M = build(Yn, Yf, T, edges, YF=5, nlam=80, pmax=0.1)
ystar, frac = rule_threshold(Yn, k)
np.savez('ident/model_jp_pmax0.1_jp2km_afix.npz', P=M['cell'], n=np.round(M['f'] * M['N']), rate=M['rate'],
         a=current_rule_vec_v2(M['al'], M['rate'], ystar, frac, T), al=M['al'], ap=M['ap'], k=k)
json.dump(info, open('jp2km/info.json', 'w'), indent=1); print('saved', M['cell'].shape)
