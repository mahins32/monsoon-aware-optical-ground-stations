"""Check the satellite clouds against people on the ground: hourly to 3-hourly reports of Bangladeshi weather stations."""
import argparse, glob, json, os
from datetime import datetime
import numpy as np, pandas as pd
from monsoonlink import clouds as C, geometry as G
from monsoonlink.data import START, STEP


def reports(folder):
    out = []
    for f in sorted(glob.glob(f"{folder}/*.csv")):
        d = pd.read_csv(f, dtype=str, low_memory=False)
        if "GF1" not in d:
            continue
        d = d[d.REPORT_TYPE.str.strip().eq("FM-12") & d.GF1.notna()]
        if d.empty:
            continue
        g = d.GF1.str.split(",", expand=True)
        out.append(pd.DataFrame({"id": d.STATION.str[:5], "name": d.NAME, "lat": d.LATITUDE.astype(float), "lon": d.LONGITUDE.astype(float),
                                 "time": pd.to_datetime(d.DATE), "total": g[0].astype(int), "low": g[3].astype(int)}))
    d = pd.concat(out)
    d["k"] = ((d.time - START).dt.total_seconds() / 60 / STEP).round().astype(int)
    return d[(d.total <= 8) & (d.k >= 0)]          # 9 means the sky was not visible, 99 not reported


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a = a.parse_args()
    d = reports(f"{a.work}/isd")
    la, lo = C.pixel_grid()
    keep = []
    for day, g in d.groupby(d.k // 72):
        f = f"{a.work}/raw/{(START + pd.Timedelta(days=int(day))).date()}a.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        ks = np.array([int(day) * 72 + (int(t[:2]) * 60 + int(t[2:])) // STEP for t in z["t"]])
        m, h = z["m"], z["h"]
        for r in g.itertuples():
            i = np.flatnonzero(ks == r.k)
            if not len(i):
                continue
            km = np.hypot((la - r.lat) * 111, (lo - r.lon) * 102)
            # cloud drawn at a shifted place: a cloud at 8 km appears about 3 columns to the west
            for name, dc in (("sat", 0), ("sat_shift", 3)):
                q = np.argwhere(km < 25) - [0, dc]
                v = m[i[0]][q[:, 0], q[:, 1]]
                share = (v >= 2)[v >= 0].mean() if (v >= 0).any() else np.nan
                keep.append((r.id, r.name, r.k, r.total, r.low, name, share, (h[i[0]][q[:, 0], q[:, 1]][v >= 2] < 80).mean() if (v >= 2).any() else 0))
    t = pd.DataFrame(keep, columns="id name k okta low view share lowtop".split())
    t.to_csv(f"{a.work}/ground.csv", index=False)
    for v, g in t.groupby("view"):
        print(v, len(g), "stations", g.id.nunique(), "corr", np.corrcoef(g.okta / 8, g.share)[0, 1].round(3), "bias", (g.share - g.okta / 8).mean().round(3))
        print(g.groupby("okta").share.describe()[["count", "25%", "50%", "mean", "75%"]].round(2))
