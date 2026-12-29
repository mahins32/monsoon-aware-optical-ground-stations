"""Tables from the saved runs. Uncertainty: whole weeks are drawn with replacement, because weather stays for days."""
import argparse, json, os
import numpy as np, pandas as pd
from monsoonlink import data as D

SEASONS = {"year": range(1, 13), "winter": (12, 1, 2), "pre-monsoon": (3, 4, 5), "monsoon": (6, 7, 8, 9), "post-monsoon": (10, 11)}


def weekly(v, week):
    ok = ~np.isnan(v)
    return np.bincount(week[ok], v[ok], week.max() + 1), np.bincount(week[ok], minlength=week.max() + 1)


def interval(a, week, b=None, draws=2000):
    """Mean of a (or of a minus b) with a 95% interval."""
    v = a if b is None else a - b
    s, n = weekly(v, week)
    use = n > 0
    s, n = s[use], n[use]
    i = np.random.default_rng(0).integers(0, len(s), (draws, len(s)))
    m = s[i].sum(1) / n[i].sum(1)
    return s.sum() / n.sum(), *np.percentile(m, [2.5, 97.5])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="results")
    a.add_argument("--part", default="test")
    a.add_argument("--main", default="joint")
    a = a.parse_args()
    t = np.load(f"{a.out}/truth_{a.part}.npz")
    j = t["k"] + D.FIRST
    month, week = np.array([D.when(i).month for i in j]), (j - j[0]) // 504
    x = np.where(t["x"] == 2, np.nan, t["x"]).astype("f4")
    place = np.where(np.isnan(t["cover"]), np.nan, t["cover"] > 0)
    any_free = np.where(np.isnan(x).any(1), np.nan, (x == 0).any(1))
    z = np.load(f"{a.out}/service_{a.part}_0.1.npz")
    rows = []
    for key in [q[:-2] for q in z if q.endswith("|s")]:
        for season, m in SEASONS.items():
            w = np.isin(month, m)
            if not w.any():
                continue
            s, mv = z[key + "|s"], z[key + "|m"]
            v, lo, hi = interval(s[w], week[w])
            row = dict(links=int(key[0]), method=key[2:], season=season, served=v, low=lo, high=hi, moves_per_day=mv[w].mean() * 72)
            if key[2:] != a.main:
                row["gain_of_ours"], row["gain_low"], row["gain_high"] = interval(z[f"{key[0]} {a.main}|s"][w], week[w], s[w])
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(f"{a.out}/summary_{a.part}.csv", index=False, float_format="%.5f")
    out = {}
    for season, m in SEASONS.items():
        w = np.isin(month, m)
        if w.any():
            out[season] = dict(any_station_free=float(np.nanmean(any_free[w])), any_place_free=float(np.nanmean(place[w])) if not np.isnan(place[w]).all() else None,
                               stations=[float(1 - v) for v in np.nanmean(x[w], 0)], share_of_country_free=float(np.nanmean(t["cover"][w])))
    monthly = []
    for i in range(1, 13):
        w = month == i
        if w.any():
            monthly.append(dict(month=i, any_station=float(np.nanmean(any_free[w])), any_place=float(np.nanmean(place[w])),
                                **{q[:-2]: float(np.nanmean(z[q][w])) for q in z if q.endswith("|s")}))
    pd.DataFrame(monthly).to_csv(f"{a.out}/monthly_{a.part}.csv", index=False, float_format="%.5f")
    # how related are two stations, before and after the forecast is known?
    f = np.load(f"{a.out}/first_{a.part}.npz")
    y, p = f["y"].astype("f8"), f[a.main].astype("f8")
    ok = ~np.isnan(y).any(1)
    off = ~np.eye(7, dtype=bool)
    mk = np.stack([month] * 7, 1)[ok]
    clim = np.stack([y[ok][mk[:, 0] == q].mean(0) for q in mk[:, 0]])
    out["correlation_of_states"] = float(np.corrcoef((y[ok] - clim).T)[off].mean())
    out["correlation_of_forecast_errors"] = float(np.corrcoef((y[ok] - p[ok]).T)[off].mean())
    # reliability of the forecast
    b = np.clip((p[ok] * 10).astype(int), 0, 9)
    out["reliability"] = [[float(p[ok][b == q].mean()), float(y[ok][b == q].mean()), int((b == q).sum())] for q in range(10) if (b == q).any()]
    json.dump(out, open(f"{a.out}/sky_{a.part}.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    for s in ("year", "monsoon"):
        print(d[d.season == s].drop(columns="season").round(4).to_string(index=False))
    print({k: v for k, v in out.items() if k != "reliability"})
