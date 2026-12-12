"""Aggregate GSI road centre lines (z16 vector tiles, geojson) to 500 m meshes.
Read-only on the source. Tiles duplicated across prefecture folders are processed once."""
import os, glob, sys
import numpy as np, pandas as pd, orjson
from multiprocessing import Pool
SRC = 'data_root/jp_raw/gsi_rdcl'
OUT = 'data_root/jp_mesh/roads_mesh.parquet'
COLS = ['len_all', 'len_w13', 'len_w55', 'len_natpref', 'len_hwy', 'n_seg', 'len_foot']

def proc(files):
    acc = {}
    for f in files:
        try:
            js = orjson.loads(open(f, 'rb').read())
        except Exception:
            continue
        for ft in js.get('features', []):
            g = ft['geometry']
            if g is None or g['type'] != 'LineString':
                continue
            c = np.asarray(g['coordinates'], dtype=float)
            if len(c) < 2:
                continue
            p = ft['properties']
            foot = p.get('type') == '徒歩道'
            w = p.get('rnkWidth', '')
            ctg = p.get('rdCtg', '')
            mid = (c[1:] + c[:-1]) / 2
            dx = (c[1:, 0] - c[:-1, 0]) * 111320 * np.cos(np.radians(mid[:, 1]))
            dy = (c[1:, 1] - c[:-1, 1]) * 110574
            L = np.hypot(dx, dy)
            iy = np.floor(mid[:, 1] * 240).astype(np.int64)
            ix = np.floor(mid[:, 0] * 160).astype(np.int64)
            key = iy * 100000 + ix
            uk, inv = np.unique(key, return_inverse=True)
            sums = np.bincount(inv, weights=L)
            for k, s in zip(uk.tolist(), sums.tolist()):
                a = acc.get(k)
                if a is None:
                    a = acc[k] = [0.0] * 7
                if foot:
                    a[6] += s
                    continue
                a[0] += s
                if w in ('13m-19.5m未満', '19.5m以上'):
                    a[1] += s
                elif w == '5.5m-13m未満':
                    a[2] += s
                if ctg in ('国道', '都道府県道'):
                    a[3] += s
                if '高速' in ctg:
                    a[4] += s
            # segment count: assign each feature to mesh of its first midpoint
            if not foot:
                k0 = int(key[0]); acc.setdefault(k0, [0.0] * 7)[5] += 1
    if not acc:
        return pd.DataFrame(columns=['key'] + COLS)
    df = pd.DataFrame.from_dict(acc, orient='index', columns=COLS)
    df.index.name = 'key'
    return df.reset_index()

if __name__ == '__main__':
    seen = {}
    for d in sorted(os.listdir(SRC)):
        if d.startswith('_corrupt'):
            continue
        for f in glob.glob(os.path.join(SRC, d, '*.geojson')):
            seen.setdefault(os.path.basename(f), f)
    files = sorted(seen.values())
    print('unique tiles', len(files), flush=True)
    chunks = [files[i:i + 2000] for i in range(0, len(files), 2000)]
    parts = []
    with Pool(14) as pool:
        for i, df in enumerate(pool.imap_unordered(proc, chunks)):
            parts.append(df)
            if i % 50 == 0:
                print(i, len(chunks), flush=True)
    df = pd.concat(parts).groupby('key', as_index=False).sum()
    df['iy'] = df.key // 100000; df['ix'] = df.key % 100000
    df.to_parquet(OUT)
    print(df.shape, df[COLS].sum().to_dict())
