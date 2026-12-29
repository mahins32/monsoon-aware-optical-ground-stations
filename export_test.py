"""Write data/test_2026.npz for replay.py from the full tables and the trained network."""
import argparse
import numpy as np, torch
from evaluate import Net, climate
from monsoonlink import data as D
from train import Table

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--net", default="joint")
    a.add_argument("--out", default="results")
    a = a.parse_args()
    tab = Table(a.work)
    lo, hi = D.steps_of(*D.SPLIT["test"])
    k = np.arange(lo, min(hi, tab.n) - D.LAST)
    net = Net(f"{a.out}/{a.net}.pt", tab, k)
    p = np.empty((len(k), D.N, 8, D.N), "u1")
    for on in range(D.N):
        for i in range(0, len(k), 2048):
            p[i:i + 2048, on] = np.rint(net(slice(i, i + 2048), [on])[0].numpy() * 255)
    x = np.nan_to_num(tab.x[k + D.FIRST, 0], nan=2).astype("u1")
    np.savez_compressed("data/test_2026.npz", k=k, x=x, p=p, start=climate(tab, a.out)["mean"].argmax())
