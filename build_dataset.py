"""Turn the downloaded cloud windows into the arrays used for training and testing.

Every step of 20 minutes gives
  loss    path loss in dB at the 8 stations (slanted path), and in 8 shifted copies of the network
  naive   the same when the pixel of the station itself is read
  near    share of blocked paths within 10, 25, 50, 100 and 200 km of each station
  field   three coarse maps of the whole window (100 x 100) for the convolutional network
"""
import argparse, glob, os
from datetime import datetime
from multiprocessing import Pool
import numpy as np
from monsoonlink import clouds as C, geometry as G
from monsoonlink.data import MARGIN, START, STEP

RADII = (10, 25, 50, 100, 200)             # km
SHIFTS = [(0, 0), (-45, 0), (40, 0), (0, -45), (0, 40), (-30, -35), (-30, 30), (28, -35), (28, 30)]
_c = {}


def setup():
    la, lo = C.pixel_grid()
    s = np.array([[a, b] for _, a, b in G.STATIONS])
    r, c = G.pixel(G.ecef(s[:, 0], s[:, 1]))
    rc = np.stack([np.rint(r) - C.ROWS[0], np.rint(c) - C.COLS[0]], -1).astype(int)
    pos = np.stack([rc + np.array(k) for k in SHIFTS])             # network, station, (row, col)
    assert (pos >= 0).all() and (pos < 400).all()
    _c.update(all=C.PathLoss(la, lo), naive=C.PathLoss(s[:, 0], s[:, 1], slant=False), own=C.PathLoss(s[:, 0], s[:, 1]),
              pos=pos, boxes=[(np.maximum(1, np.rint(k / 2.5).astype(int)), np.maximum(1, np.rint(k / 4.1).astype(int))) for k in RADII])


def box(cum, pos, hr, hc):
    r0, r1 = np.clip(pos[..., 0] - hr, 0, 400), np.clip(pos[..., 0] + hr + 1, 0, 400)
    c0, c1 = np.clip(pos[..., 1] - hc, 0, 400), np.clip(pos[..., 1] + hc + 1, 0, 400)
    return (cum[r1, c1] - cum[r0, c1] - cum[r1, c0] + cum[r0, c0]) / ((r1 - r0) * (c1 - c0))


def one_day(path):
    if not _c:
        setup()
    z = np.load(path)
    day = datetime.fromisoformat(os.path.basename(path)[:10])
    out = []
    for t, m, h, c in zip(z["t"], z["m"], z["h"], z["c"]):
        k = int(((day - START).total_seconds() / 60 + int(t[:2]) * 60 + int(t[2:])) // STEP)
        if (m < 0).mean() > 0.2:
            continue
        full = _c["all"](m, h, c)
        bad = m < 0
        blocked = (full > MARGIN).astype("f4")
        cum = np.zeros((401, 401), "f8")
        cum[1:, 1:] = blocked.cumsum(0).cumsum(1)
        p = _c["pos"]
        loss = full[p[..., 0], p[..., 1]]
        loss[0] = _c["own"](m, h, c)
        miss = bad[p[..., 0], p[..., 1]]
        near = np.stack([box(cum, p, a, b) for a, b in _c["boxes"]], -1)
        top = np.where((m >= 2) & (h != 255), h, 0).astype("f4") / 180
        thin = np.where((m >= 2) & (h != 255) & (c != 255), np.minimum(c, 80), 0).astype("f4") / 80
        f = np.stack([blocked, top, thin]).reshape(3, 100, 4, 100, 4).mean((2, 4))
        out.append((k, np.where(miss, np.nan, loss).astype("f4"), _c["naive"](m, h, c).astype("f4"),
                    np.rint(near * 255).astype("u1"), np.rint(np.clip(f, 0, 1) * 255).astype("u1"), blocked.astype(bool)))
    np.savez(path.replace("raw", "day").replace("a.npz", ".npz"), k=np.array([o[0] for o in out]), loss=np.stack([o[1] for o in out]),
             naive=np.stack([o[2] for o in out]), near=np.stack([o[3] for o in out]), field=np.stack([o[4] for o in out]),
             blocked=np.packbits(np.stack([o[5] for o in out]), axis=-1))
    return path


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--jobs", type=int, default=4)
    a = a.parse_args()
    os.makedirs(f"{a.work}/day", exist_ok=True)
    todo = [p for p in sorted(glob.glob(f"{a.work}/raw/*a.npz")) if not os.path.exists(p.replace("raw", "day").replace("a.npz", ".npz"))]
    with Pool(a.jobs) as pool:
        for i, p in enumerate(pool.imap_unordered(one_day, todo)):
            if i % 50 == 0:
                print(i, len(todo), p, flush=True)
