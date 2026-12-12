"""Mesh-level counts used by the revision-2 analyses: Yn/Yf = 2019-2023 injury/fatal crashes, Zn/Z = 2024 injury/fatal,
pref = prefecture code (column jis of meshes.parquet). Writes bopt/jp_counts.npz."""
import numpy as np, pandas as pd
D = 'data_root/jp_mesh'
cm = pd.read_parquet(f'{D}/crash_mesh_year.parquet'); ms = pd.read_parquet(f'{D}/meshes.parquet', columns=['iy', 'ix', 'jis'])
key = ms.set_index(['iy', 'ix']).index
cnt = lambda col, yrs: cm[cm.year.isin(yrs)].groupby(['iy', 'ix'])[col].sum().reindex(key, fill_value=0).to_numpy()
np.savez('bopt/jp_counts.npz', Yn=cnt('n', range(2019, 2024)), Yf=cnt('fatal', range(2019, 2024)),
         Zn=cnt('n', [2024]), Z=cnt('fatal', [2024]), pref=ms.jis.astype(int).to_numpy())
