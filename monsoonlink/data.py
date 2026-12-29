"""One table of everything known about the stations, on a fixed 20 minute clock."""
import glob
import os
from datetime import datetime, timedelta
import numpy as np
from . import geometry as G

START, STEP = datetime.fromisoformat(os.environ.get("MONSOON_START", "2023-08-20")), 20      # first day of the table, minutes
MARGIN = 6.0
LAGS = 4                       # images used: the newest and the three before it
FIRST, LAST = 2, 9             # steps from the newest usable image to the first and last planned step
N = len(G.STATIONS)
SPLIT = {"train": ("2023-08-20", "2025-06-01"), "tune": ("2025-06-01", "2026-01-01"), "test": ("2026-01-01", "2027-01-01"),
         "2022": ("2022-01-01", "2022-12-13")}       # the last one was seen by Himawari-8 and needs MONSOON_START=2022-01-01


def steps_of(day0, day1):
    f = lambda d: int((datetime.fromisoformat(d) - START).total_seconds() // (60 * STEP))
    return f(day0), f(day1)


def when(k):
    return START + timedelta(minutes=STEP * int(k))


def load(work="work", fields=True, blocked=False):
    files = sorted(glob.glob(f"{work}/day/*.npz"))
    n = max(int(np.load(files[-1])["k"].max()) + 1, 1)
    d = {"loss": np.full((n, 9, N), np.nan, "f4"), "naive": np.full((n, N), np.nan, "f4"), "near": np.zeros((n, 9, N, 5), "u1")}
    if fields:
        d["field"] = np.zeros((n, 3, 100, 100), "u1")
    if blocked:
        d["blocked"] = np.zeros((n, 400, 50), "u1")
    seen = np.zeros(n, bool)
    for f in files:
        z = np.load(f)
        k = z["k"]
        seen[k] = True
        for name in d:
            d[name][k] = z[name]
    # an image that never came is replaced by the one before it, as a station would do
    last = np.maximum.accumulate(np.where(seen, np.arange(n), 0))
    d["src"] = last
    d["age"] = np.arange(n) - last
    d["seen"] = seen
    return d


def clock(k):
    """Hour of day and day of year as smooth features, local time UTC+6."""
    t = np.asarray(k) * STEP / 60.0
    h = 2 * np.pi * ((t + 6) % 24) / 24
    day0 = (START - datetime(START.year, 1, 1)).days
    y = 2 * np.pi * (day0 + t / 24) / 365.25
    return np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h), np.sin(y), np.cos(y), np.sin(2 * y), np.cos(2 * y)], -1).astype("f4")


def network_places():
    """Latitude, longitude and position in the picture (x, y in [-1, 1]) of the network and its shifted copies."""
    from build_dataset import SHIFTS
    from .clouds import COLS, ROWS, pixel_grid
    la, lo = pixel_grid()
    s = np.array([[a, b] for _, a, b in G.STATIONS])
    r, c = G.pixel(G.ecef(s[:, 0], s[:, 1]))
    rc = np.stack([np.rint(r) - ROWS[0], np.rint(c) - COLS[0]], -1).astype(int)
    p = np.stack([rc + np.array(k) for k in SHIFTS])
    i, j = p[..., 0], p[..., 1]
    return la[i, j], lo[i, j], np.stack([(j + 0.5) / 200 - 1, (i + 0.5) / 200 - 1], -1).astype("f4")


def gfs_table(work, n, lat, lon):
    """Newest official forecast (NOAA GFS) that was public when the newest image was.

    Returns cloud cover from 0 to 1, (step of the newest image, layer, hour, place...), for total, low
    and high cloud and for 1, 2 and 3 hours after the image. A cycle counts as public five hours after
    its start.
    """
    y, x = (28 - lat) / 0.25, (lon - 84) / 0.25
    i, j, u, v = y.astype(int), x.astype(int), y % 1, x % 1
    cyc = {}
    for f in sorted(glob.glob(f"{work}/gfs/*.npz")):
        z = np.load(f)
        val = z["z"].astype("f4") / 100
        at = (val[..., i, j] * (1 - u) * (1 - v) + val[..., i + 1, j] * u * (1 - v) + val[..., i, j + 1] * (1 - u) * v + val[..., i + 1, j + 1] * u * v)
        for (d, h, lead), a in zip(z["k"], at):
            t0 = int((datetime.fromisoformat(d) - START).total_seconds() // 3600) + int(h)
            cyc.setdefault(t0, {})[int(lead)] = a
    out = np.full((n, 3, 3) + lat.shape, np.nan, "f4")
    for k in range(n):
        now = k * STEP / 60.0 + 25 / 60.0
        c = int(np.floor((now - 5) / 6) * 6)
        for back in range(4):
            t0 = c - 6 * back
            if t0 in cyc and len(cyc[t0]) == 5:
                for q, hour in enumerate((1, 2, 3)):
                    lead = np.clip(k * STEP / 60.0 + hour - t0, 5, 13)
                    a = int(min(5 + 2 * ((lead - 5) // 2), 11))
                    w = (lead - a) / 2
                    out[k, :, q] = (1 - w) * cyc[t0][a] + w * cyc[t0][a + 2]
                break
    return out
