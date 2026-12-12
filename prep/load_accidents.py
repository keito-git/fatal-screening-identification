"""Load NPA traffic-accident open data (honhyo) for all years into one parquet with decimal lat/lon."""
from pathlib import Path

import pandas as pd

DATA = Path("data_root/jp_raw")
COLS = {
    "都道府県コード": "pref", "事故内容": "severity", "死者数": "dead", "負傷者数": "injured",
    "発生日時　　年": "year", "発生日時　　月": "month", "発生日時　　日": "day", "発生日時　　時": "hour",
    "昼夜": "daynight", "天候": "weather", "路面状態": "surface", "道路形状": "road_shape",
    "信号機": "signal", "車道幅員": "width", "道路線形": "alignment", "事故類型": "acc_type",
    "年齢（当事者A）": "age_a", "当事者種別（当事者A）": "party_a", "速度規制（指定のみ）（当事者A）": "speed_a",
    "地点　緯度（北緯）": "lat_raw", "地点　経度（東経）": "lon_raw",
}


def dms(v: str, deg_digits: int) -> float:
    """ddmmss.sss (stored without the dot) -> decimal degrees."""
    v = str(v).strip()
    if not v.isdigit():
        return float("nan")
    d, m, s = int(v[:deg_digits]), int(v[deg_digits:deg_digits + 2]), int(v[deg_digits + 2:]) / 1000
    return d + m / 60 + s / 3600


def load_year(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="cp932", dtype=str, usecols=lambda c: c in COLS)
    df = df.rename(columns=COLS)
    df["lat"] = df["lat_raw"].map(lambda v: dms(v, 2))
    df["lon"] = df["lon_raw"].map(lambda v: dms(v, 3))
    return df.drop(columns=["lat_raw", "lon_raw"])


if __name__ == "__main__":
    frames = []
    for p in sorted((DATA / "npa").glob("honhyo_*.csv")):
        d = load_year(p)
        print(p.name, len(d), d["year"].value_counts().head(2).to_dict())
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(DATA / "accidents_all.parquet", index=False)
    print("total", len(out), "lat range", out.lat.min(), out.lat.max(), "lon range", out.lon.min(), out.lon.max())
