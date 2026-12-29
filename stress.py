"""Stress tests: costs, delays, missing images, a lost station, other cloud assumptions."""
import argparse
import numpy as np, pandas as pd, torch
from evaluate import COST, Net, climate, simple_pairs, simple_rules
from monsoonlink import data as D, geometry as G, policy as P
from train import Table

torch.set_grad_enabled(False)


class Late:
    """The same forecast made from an image `d` steps older, without any live state."""

    def __init__(self, net, d):
        self.net, self.d = net, d

    def __call__(self, s, on):
        n = self.net
        m = n.near[s]
        w, z = n.net.head(n.sky[s], m, torch.zeros(len(m), D.N, 2), n.clock[s], n.extra[s] if n.gfs else None)
        q, w = torch.sigmoid(z), w.exp()
        i = torch.clamp(torch.arange(q.shape[1]) + self.d, max=q.shape[1] - 1)
        q, w = q[:, i], w[:, i]
        return (w[..., None] * q).sum(2), torch.einsum("blw,blwi,blwj->blij", w, q, q)


class Without:
    def __init__(self, net, gone):
        self.net, self.gone = net, gone

    def __call__(self, s, on):
        p, both = self.net(s, on)
        p, both = p.clone(), both.clone()
        both[..., self.gone, :], both[..., :, self.gone] = p, p           # a lost station never helps its partner
        p[..., self.gone] = 1
        both[..., self.gone, self.gone] = 1
        return p, both


def run(g, x, start, cost=COST):
    out = {}
    for pair in (False, True):
        a = P.follow(P.table(g, len(x), cost, pair), start[pair])
        s, m = P.score(a, x, cost, pair)
        out["two" if pair else "one"] = s
        out["acts2" if pair else "acts1"] = a
        out["moves2" if pair else "moves1"] = m
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--net", default="joint")
    a.add_argument("--out", default="results")
    a = a.parse_args()
    tab = Table(a.work)
    lo, hi = D.steps_of(*D.SPLIT["test"])
    k = np.arange(lo, min(hi, tab.n) - D.LAST)
    x = tab.x[k + D.FIRST, 0]
    wet = np.array([6 <= D.when(i).month <= 9 for i in k + D.FIRST])
    rows = []

    def add(test, case, one, two):
        for season, w in (("year", wet | True), ("monsoon", wet)):
            rows.append(dict(test=test, case=case, season=season, one=float(np.nanmean(one[w])), two=float(np.nanmean(two[w]))))
        print(rows[-2], rows[-1], flush=True)

    net = Net(f"{a.out}/{a.net}.pt", tab, k)
    clim = climate(tab, a.out)
    f1, f2 = simple_rules(tab, k, clim)["One station"], simple_pairs(tab, k, clim)["One station"]
    start = {False: int(f1[0]), True: int(f2[0])}
    base = run(net, x, start)
    add("base", "network", base["one"], base["two"])
    add("base", "one station", P.score(f1, x, COST, False)[0], P.score(f2, x, COST, True)[0])

    for c in (0.0, 0.05, 0.25, 0.5):
        r = run(net, x, start, c)
        add("cost of a move", f"{c * D.STEP:.0f} min", r["one"], r["two"])
    for d in (0, 1, 2, 3):
        n = net if d == 0 else Net(f"{a.out}/{a.net}.pt", tab, k - d)
        r = run(Late(n, d), x, start)
        add("image age, no live state", f"{40 + 20 * d} min", r["one"], r["two"])
    rng = np.random.default_rng(0)
    keep = tab.src.copy()
    for share in (0.2, 0.5):
        gone = rng.random(tab.n) < share
        tab.src = np.maximum.accumulate(np.where((keep == np.arange(tab.n)) & ~gone, np.arange(tab.n), 0))
        r = run(Net(f"{a.out}/{a.net}.pt", tab, k), x, start)
        add("images missing", f"{share:.0%}", r["one"], r["two"])
    tab.src = keep
    for s, (name, *_) in enumerate(G.STATIONS):
        r = run(Without(net, s), np.where(np.arange(8) == s, np.where(np.isnan(x[:, [0]]), np.nan, 1), x).astype("f4"),
                {q: v if s not in np.atleast_1d(P.PAIRS[v] if q else v) else int((P.PAIRS != s).all(1).argmax()) if q else (s + 1) % 8 for q, v in start.items()})
        add("station lost", name, r["one"], r["two"])
    z = np.load(f"{a.work}/truths.npz")
    pos = {int(i): n for n, i in enumerate(z["k"])}
    sel = np.array([pos.get(int(i), -1) for i in k + D.FIRST])
    for m, margin in [(0, 0.5), (0, 3.0), (0, 10.0)] + [(c, 6.0) for c in range(1, len(z["cases"]))]:
        v = np.where(sel[:, None] >= 0, z["loss"][sel, m] > margin, np.nan).astype("f4")
        name = f"{margin:g} dB for ice cloud" if m == 0 else str(z["cases"][m])
        add("other truth", name, P.score(base["acts1"], v, COST, False)[0], P.score(base["acts2"], v, COST, True)[0])
        add("other truth, one station", name, P.score(f1, v, COST, False)[0], P.score(f2, v, COST, True)[0])
    pd.DataFrame(rows).to_csv(f"{a.out}/stress.csv", index=False, float_format="%.5f")
