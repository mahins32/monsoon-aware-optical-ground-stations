"""Path loss at the stations under other assumptions about the clouds, for the stress tests."""
import argparse, glob, os
from datetime import datetime
from multiprocessing import Pool
import numpy as np
from monsoonlink import clouds as C, geometry as G
from monsoonlink.data import START, STEP

CASES = {"base": {}, "thin clouds (1 km)": dict(thickness=1.0), "deep clouds (4 km)": dict(thickness=4.0), "ice above 6 km": dict(ice_top=6.0),
         "ice above 10 km": dict(ice_top=10.0), "own pixel only": dict(slant=False)}
_p = {}


def day(f):
    if not _p:
        s = np.array([[a, b] for _, a, b in G.STATIONS])
        _p.update({n: C.PathLoss(s[:, 0], s[:, 1], **k) for n, k in CASES.items()})
    z, d = np.load(f), datetime.fromisoformat(os.path.basename(f)[:10])
    ks, out = [], []
    for t, m, h, c in zip(z["t"], z["m"], z["h"], z["c"]):
        if (m < 0).mean() <= 0.2:
            ks.append(int(((d - START).total_seconds() / 60 + int(t[:2]) * 60 + int(t[2:])) // STEP))
            out.append(np.stack([p(m, h, c) for p in _p.values()]))
    return ks, np.array(out, "f4")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--years", nargs="*", default=["2026"])
    a.add_argument("--jobs", type=int, default=2)
    a = a.parse_args()
    f = sorted(x for y in a.years for x in glob.glob(f"{a.work}/raw/{y}*a.npz"))
    with Pool(a.jobs) as p:
        r = p.map(day, f, chunksize=4)
    np.savez_compressed(f"{a.work}/truths.npz", k=np.concatenate([x[0] for x in r]), loss=np.concatenate([x[1] for x in r if len(x[1])]), cases=list(CASES))
