"""What did weather observers see at the stations while the planner used them? June to August 2025.

Needs work/ground.csv from ground.py. Observers count thin ice cloud as cloud, and they see low cloud that
hides from the satellite under it. Both matter for reading the main result.
"""
import argparse, json
import numpy as np, pandas as pd, torch
from evaluate import COST, Net, climate, simple_rules
from monsoonlink import data as D, policy as P
from train import Table

torch.set_grad_enabled(False)
NEAR = [41923, 41966, 41992, 41984, 41936, 41895, 41859, 41891]            # weather station closest to each ground station

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="results")
    a = a.parse_args()
    tab = Table(a.work)
    lo, hi = D.steps_of("2025-06-01", "2025-08-25")
    k = np.arange(lo, hi)
    fixed = int(simple_rules(tab, k, climate(tab, a.out))["One station"][0])
    act = P.follow(P.table(Net(f"{a.out}/joint.pt", tab, k), len(k), COST, False), fixed)
    t = pd.read_csv(f"{a.work}/ground.csv")
    t = t[(t["view"] == "sat") & (t.low <= 8)]
    seen = {(int(r.id), int(r.k)): (r.okta / 8, r.low / 8, r.share) for r in t.itertuples()}
    rows = [(q == s, q == fixed, *seen[NEAR[q], int(i)], tab.x[i, 0, q]) for i, s in zip(k + D.FIRST, act) for q in range(8) if (NEAR[q], int(i)) in seen]
    g = pd.DataFrame(rows, columns="chosen fixed observers low satellite blocked".split()).dropna()
    out = {}
    for name, f in (("all stations", g), ("fixed station", g[g.fixed]), ("chosen station", g[g.chosen]), ("path free", g[g.blocked == 0]), ("path blocked", g[g.blocked == 1])):
        out[name] = dict(reports=len(f), cloud_seen_by_observers=f.observers.mean(), low_cloud_seen_by_observers=f.low.mean(), cloud_seen_by_satellite=f.satellite.mean(), path_free=1 - float(f.blocked.mean()))
        print(name, {q: round(float(v), 3) for q, v in out[name].items()})
    json.dump(out, open(f"{a.out}/ground_check.json", "w"), indent=1)
