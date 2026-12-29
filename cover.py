"""How much of Bangladesh has a free path at each moment, and how often each place in the window does."""
import argparse, json
import numpy as np
from matplotlib.path import Path
from monsoonlink import clouds as C, data as D

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a = a.parse_args()
    la, lo = C.pixel_grid()
    land = np.zeros(la.shape, bool)
    g = json.load(open("data/bangladesh.json"))
    for poly in g["coordinates"]:
        land |= Path(poly[0]).contains_points(np.c_[lo.ravel(), la.ravel()]).reshape(la.shape)
    d = D.load(a.work, fields=False, blocked=True)
    n = len(d["seen"])
    share, month = np.full(n, np.nan, "f4"), np.array([D.when(k).month for k in range(n)])
    clear = np.zeros((12, 400, 400), "f4")
    count = np.zeros(12)
    # one more station: how often it is free while the whole national network is blocked
    year = np.zeros((2, 400, 400), "f4")
    nc = np.zeros(2)
    x = np.where(np.isnan(d["loss"][:, 0]), np.nan, d["loss"][:, 0] > D.MARGIN)
    for k in np.flatnonzero(d["seen"]):
        free = np.unpackbits(d["blocked"][k], axis=-1) == 0
        share[k] = free[land].mean()
        clear[month[k] - 1] += free
        count[month[k] - 1] += 1
        if (x[k] == 1).all():
            m = int(6 <= month[k] <= 9)
            year[m] += free
            nc[m] += 1
    np.savez_compressed(f"{a.work}/cover.npz", share=share, clear=clear / count[:, None, None], rescue=year / nc[:, None, None], land=land, dark=nc)
    print("land pixels", land.sum(), "dark steps", nc)
