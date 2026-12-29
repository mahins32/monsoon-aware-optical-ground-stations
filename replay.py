"""Repeat the 2026 test for one link from the files in data/, without any download. Takes about a minute.

data/test_2026.npz holds, for every 20 minutes of 2026, the path state of the eight stations and the
forecast of the network for every station that could be on duty. The planner runs again on top of it.
"""
import argparse
import numpy as np, torch
from monsoonlink import data as D, policy as P

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--cost", type=float, default=0.1, help="share of a 20 minute step that a move costs")
    a.add_argument("--first", type=int, default=0, help="first day of the year to replay")
    a.add_argument("--days", type=int, default=400)
    a = a.parse_args()
    z = np.load("data/test_2026.npz")
    s = slice(a.first * 72, (a.first + a.days) * 72)
    x = np.where(z["x"][s] == 2, np.nan, z["x"][s]).astype("f4")
    p, start = z["p"][s], int(z["start"])
    month = np.array([D.when(k + D.FIRST).month for k in z["k"][s]])
    fore = lambda t, on: (torch.from_numpy(p[t, on[0]].astype("f4") / 255), None)
    runs = {"One fixed station": np.full(len(x), start), "Network and planner": P.follow(P.table(fore, len(x), a.cost, False), start), "Perfect foresight": P.oracle(x, a.cost, False)}
    wet = np.isin(month, (6, 7, 8, 9))
    print(f"{'':22s}{'served':>8s}{'monsoon':>9s}{'moves per day':>15s}")
    for n, act in runs.items():
        v, m = P.score(act, x, a.cost, False)
        print(f"{n:22s}{np.nanmean(v):8.1%}{np.nanmean(v[wet]) if wet.any() else float('nan'):9.1%}{m.sum() / len(x) * 72:15.1f}")
