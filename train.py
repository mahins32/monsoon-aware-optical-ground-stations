"""Train the scenario network. Example: python train.py --name joint --scenarios 8"""
import argparse, copy, json, time
import numpy as np, torch
from monsoonlink import data as D
from monsoonlink.network import SkyNet, marginal, nll


class Table:
    """Everything the network needs, with the images that were really there at the time."""

    def __init__(self, work="work", margin=D.MARGIN, gfs=True, fields=True):
        d = D.load(work, fields=fields)
        self.n = len(d["loss"])
        self.x = np.where(np.isnan(d["loss"]), np.nan, d["loss"] > margin).astype("f4")
        self.near, self.field, self.src, self.age = d["near"], d.get("field"), d["src"], d["age"]
        self.lat, self.lon, self.pos = D.network_places()
        self.gfs = np.nan_to_num(D.gfs_table(work, self.n, self.lat, self.lon), nan=0.5) if gfs else None

    def times(self, part):
        """Steps of the newest image from which all planned steps fall into this part."""
        a, b = D.steps_of(*D.SPLIT[part])
        k = np.arange(max(a, D.LAGS + 1), min(b, self.n) - D.LAST)
        return k[self.age[k] <= 2]

    def inputs(self, k, net):
        s = self.src[k[:, None] - np.arange(D.LAGS)]
        own = np.nan_to_num(self.x[s, net[:, None]], nan=1.0).transpose(0, 2, 1)
        near = self.near[s, net[:, None]].transpose(0, 2, 1, 3).reshape(len(k), D.N, -1) / 255.0
        x = {"near": np.concatenate([own, near], -1).astype("f4"), "clock": D.clock(k), "pos": self.pos[net]}
        if self.field is not None:
            x["field"] = (self.field[s].reshape(len(k), 3 * D.LAGS, 100, 100) / 255.0).astype("f4")
        if self.gfs is not None:
            x["extra"] = np.moveaxis(self.gfs[k, :, :, net].reshape(len(k), 9, D.N), 1, 2)
        return {a: torch.from_numpy(np.ascontiguousarray(b)) for a, b in x.items()}

    def target(self, k, net):
        return torch.from_numpy(self.x[k[:, None] + np.arange(D.FIRST, D.LAST + 1), net[:, None]])

    def live(self, k, net):
        """State of every own link one step after the newest image."""
        return self.x[k + 1, net]


def reveal(v, count):
    """Hide the live state of all but `count` random stations."""
    r = torch.rand(v.shape).argsort(-1).argsort(-1) < count[:, None]
    r = r & ~torch.isnan(v)
    return torch.stack([torch.where(r, torch.nan_to_num(v) - 0.5, 0.0), r.float()], -1)


def validate(net, tab, ks, gfs, batch=256):
    net.eval()
    tot = np.zeros(3)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for i in range(0, len(ks), batch):
            k = ks[i:i + batch]
            z = np.zeros(len(k), int)
            x, y = tab.inputs(k, z), tab.target(k, z)
            v = torch.from_numpy(tab.live(k, z))
            r = (torch.arange(D.N)[None] == torch.randint(0, D.N, (len(k), 1), generator=g)) & ~torch.isnan(v)
            known = torch.stack([torch.where(r, torch.nan_to_num(v) - 0.5, 0.0), r.float()], -1)
            w, q = net(x.get("field"), x["pos"], x["near"], known, x["clock"], x.get("extra") if gfs else None)
            p, ok = marginal(w, q), ~torch.isnan(y)
            tot += [float(nll(w, q, y)) * int(ok.sum()), float(((p - y)[ok] ** 2).sum()), int(ok.sum())]
    return tot[0] / tot[2], tot[1] / tot[2]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--name", default="joint")
    a.add_argument("--scenarios", type=int, default=8)
    a.add_argument("--epochs", type=int, default=8)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--lr", type=float, default=1.5e-3)
    a.add_argument("--width", type=int, default=24)
    a.add_argument("--margin", type=float, default=D.MARGIN)
    a.add_argument("--no-gfs", action="store_true")
    a.add_argument("--no-field", action="store_true")
    a.add_argument("--shifted", type=float, default=0.5, help="share of training samples taken from shifted copies of the network")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--stride", type=int, default=1)
    a.add_argument("--out", default="results")
    a = a.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    gfs = not a.no_gfs
    tab = Table(a.work, a.margin, gfs, not a.no_field)
    tr, va = tab.times("train"), tab.times("tune")[::3]
    net = SkyNet(a.scenarios, a.width, extra=9 * gfs, use_field=not a.no_field)
    ema = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02)
    per = len(tr) // a.batch // a.stride
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=per * a.epochs, pct_start=0.15)
    print(a.name, "parameters", sum(p.numel() for p in net.parameters()), "train", len(tr), "tune", len(va), flush=True)
    log, best, t0, step = [], 9e9, time.time(), 0
    for e in range(a.epochs):
        net.train()
        order, run = rng.permutation(tr), 0.0
        for b in range(per):
            k = order[b * a.batch:(b + 1) * a.batch]
            m = np.where(rng.random(len(k)) < a.shifted, rng.integers(1, 9, len(k)), 0)
            x, y = tab.inputs(k, m), tab.target(k, m)
            known = reveal(torch.from_numpy(tab.live(k, m)), torch.from_numpy(rng.choice(3, len(k), p=[0.2, 0.5, 0.3])))
            loss = nll(*net(x.get("field"), x["pos"], x["near"], known, x["clock"], x.get("extra")), y)
            opt.zero_grad()
            loss.backward()
            nn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            decay = min(0.998, (step + 1) / (step + 20))
            with torch.no_grad():
                for u, v in zip(ema.state_dict().values(), net.state_dict().values()):
                    u.lerp_(v, 1 - decay) if u.is_floating_point() else u.copy_(v)
            run += float(loss)
            if b % 100 == 99:
                print(f"  {e} {b + 1}/{per} {run / (b + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        j, br = validate(ema, tab, va, gfs)
        log.append(dict(epoch=e + 1, train=run / per, tune_nll=j, tune_brier=br, seconds=round(time.time() - t0)))
        print(log[-1], flush=True)
        if j < best:
            best = j
            torch.save({"state": ema.state_dict(), "args": vars(a)}, f"{a.out}/{a.name}.pt")
    json.dump(log, open(f"{a.out}/{a.name}_log.json", "w"), indent=1)
