"""Build demo/index.html: a replay of real days on a map, in one file that opens without a server."""
import argparse, base64, io, json
from datetime import date, timedelta
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from monsoonlink import clouds as C, data as D, geometry as G, policy as P

BOX = (87.4, 93.4, 20.4, 26.9)                      # west, east, south, north
SIDE = {"Rajshahi": 1, "Rangpur": 1, "Jashore": 1, "Kuakata": 1, "Gazipur": 1, "Betbunia": -1, "Cox's Bazar": -1, "Sylhet": -1}

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="results")
    a.add_argument("--main", default="joint")
    a.add_argument("--days", nargs="*", default=["2026-06-20", "2026-07-15", "2026-08-12", "2026-09-10", "2026-01-15"])
    a = a.parse_args()
    la, lo = C.pixel_grid()
    h, w = 200, 170
    X, Y = np.meshgrid(np.linspace(BOX[0], BOX[1], 2 * w + 1)[1::2], np.linspace(BOX[3], BOX[2], 2 * h + 1)[1::2])
    pick = cKDTree(np.c_[lo.ravel(), la.ravel()]).query(np.c_[X.ravel(), Y.ravel()])[1]
    t, z = np.load(f"{a.out}/truth_test.npz"), np.load(f"{a.out}/service_test_0.1.npz")
    names = [("fixed", "One station"), ("rule", "Move when blocked"), ("ours", a.main), ("best", "Perfect foresight")]
    days = []
    for d in a.days:
        first = D.steps_of(d, d)[0] - 18               # local midnight, UTC+6
        k = np.arange(first, first + 72)
        i = k - D.FIRST - t["k"][0]
        x = t["x"][i]
        cols, sheet = 9, np.zeros((8 * h, 9 * w), "u1")
        for n, q in enumerate(k):
            f = np.load(f"{a.work}/day/{D.when(q).date()}.npz")
            m = np.flatnonzero(f["k"] == q)
            if len(m):
                b = np.unpackbits(f["blocked"][m[0]], axis=-1).ravel()[pick].reshape(h, w)
            sheet[n // cols * h:(n // cols + 1) * h, n % cols * w:(n % cols + 1) * w] = b
        im = Image.fromarray(np.where(sheet, 1, 0).astype("u1"), "P")
        im.putpalette([255, 255, 255, 143, 163, 184])
        s = io.BytesIO()
        im.save(s, "PNG", transparency=bytes([0, 165]), optimize=True)
        g = lambda v: [None if np.isnan(q) else round(float(q), 2) for q in v]
        day = date.fromisoformat(d)
        days.append(dict(label=f"{day.day} {day:%B %Y}", date=f"{day.day} {day:%b %Y}", time=[f"{n // 3:02d}:{n % 3 * 20:02d}" for n in range(72)], cols=cols,
                         sprite="data:image/png;base64," + base64.b64encode(s.getvalue()).decode(), blocked=[[None if v == 2 else int(v) for v in r] for r in x],
                         one=z[f"1 {a.main}|a"][i].tolist(), two=z[f"2 {a.main}|a"][i].tolist(),
                         service={f"{n}_{l}": g(z[f"{c} {m}|s"][i]) for n, m in names for l, c in (("one", 1), ("two", 2))},
                         moves={f"{n}_{l}": z[f"{c} {m}|m"][i].tolist() for n, m in names for l, c in (("one", 1), ("two", 2))}))
        print(d, {n: round(float(np.nanmean(z[f"1 {m}|s"][i])), 2) for n, m in names})
    border = [q for q in json.load(open("data/borders.json"))["Bangladesh"]]
    data = dict(box=BOX, w=w, h=h, days=days, border=border, pairs=P.PAIRS.tolist(), stations=[[n, x, y, SIDE[n]] for n, x, y in G.STATIONS],
                methods=[["fixed", "Fixed stations"], ["rule", "Move when blocked"], ["ours", "Our planner"], ["best", "Best possible"]])
    page = open("demo/template.html").read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    open("demo/index.html", "w").write(page)
    print("demo/index.html", len(page) // 1000, "kB")
