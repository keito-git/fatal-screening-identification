"""Like load_accidents.py, plus collision-part and party-B fields needed to derive crash types.
Writes accidents_ext.parquet (accidents_all.parquet is left untouched)."""
import pandas as pd

import sys; sys.path.insert(0, "prep")
from load_accidents import COLS, DATA, dms

EXTRA = {"車両の衝突部位（当事者A）": "impact_a", "車両の衝突部位（当事者B）": "impact_b",
         "当事者種別（当事者B）": "party_b", "衝突地点": "collision_point"}
ALL = {**COLS, **EXTRA}

if __name__ == "__main__":
    frames = []
    for p in sorted((DATA / "npa").glob("honhyo_*.csv")):
        d = pd.read_csv(p, encoding="cp932", dtype=str, usecols=lambda c: c in ALL).rename(columns=ALL)
        d["lat"] = d["lat_raw"].map(lambda v: dms(v, 2))
        d["lon"] = d["lon_raw"].map(lambda v: dms(v, 3))
        frames.append(d.drop(columns=["lat_raw", "lon_raw"]))
        print(p.name, len(d), flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(DATA / "accidents_ext.parquet", index=False)
    print("total", len(out))
