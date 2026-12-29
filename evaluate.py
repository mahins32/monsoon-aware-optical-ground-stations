"""Run every method over the test year and save its service, step by step."""
import argparse, json, os, pickle, time
import numpy as np, torch
from monsoonlink import baselines as B, data as D, policy as P
from monsoonlink.network import SkyNet, both_blocked
from train import Table

COST = 0.1            # a move costs 2 of the 20 minutes


def features(tab, work, k):
    """Tabular inputs of the comparison forecasts for the newest images k."""
    f = f"{work}/motion.npz"
    if os.path.exists(f) and len(np.load(f)["up"]) == tab.n:
        up = np.load(f)["up"]
    else:
        motion, rc = B.flow(tab.field, tab.src)
        up = B.upstream(tab.field, tab.src, motion, rc).astype("f4")
        np.savez(f, up=up, motion=motion)
    s = tab.src[k[:, None] - np.arange(D.LAGS)]
    now = np.nan_to_num(tab.x[s, 0], nan=1.0).transpose(0, 2, 1)                  # sample, station, lag
    near = tab.near[s, 0].transpose(0, 2, 1, 3) / np.float32(255)                 # sample, station, lag, radius
    clock = np.repeat(D.clock(k)[:, None], D.N, 1)
    g = np.moveaxis(tab.gfs[k, :, :, 0], 3, 1).reshape(len(k), D.N, 3, 3)          # sample, station, layer, hour
    hour = lambda l: np.clip((B.LEADS[l] / 3 - 1), 0, 2)
    def gfs(l):
        h = hour(l); a = min(int(h), 1); w = h - a
        return (1 - w) * g[..., a] + w * g[..., a + 1]
    season = clock[..., 4:]
    return {"Last image": lambda l: np.concatenate([now[..., :1], season], -1),
            "Moving clouds": lambda l: np.concatenate([now[..., :1], near[..., 0, :], up[tab.src[k], l], season], -1),
            "Weather model": lambda l: np.concatenate([gfs(l), clock], -1),
            "Boosted trees": lambda l: np.concatenate([now, near.reshape(len(k), D.N, -1), up[tab.src[k], l], gfs(l), clock, np.repeat(now[..., 0][:, None], D.N, 1)], -1)}


def fit_baselines(tab, work):
    k = tab.times("train")[::2]                 # neighbours are nearly the same picture
    y, live = tab.target(k, np.zeros(len(k), int)).numpy(), tab.live(k, 0)
    f, out = features(tab, work, k), {}
    for name in f:
        t = time.time()
        out[name] = (B.Trees() if name == "Boosted trees" else B.Logistic()).fit(f[name], live, y)
        print(name, "fitted in", round(time.time() - t), "s", flush=True)
    return out


class Known:
    """Forecast made for single stations: only the link on duty uses its live state."""

    def __init__(self, p):
        self.p = torch.from_numpy(p)

    def __call__(self, s, on):
        q = self.p[0, s].clone()
        q[..., on] = self.p[1, s][..., on]
        return q, None


class Net:
    """The scenario network, run once per picture and once per station that may be on duty."""

    def __init__(self, path, tab, k, joint=True):
        c = torch.load(path, weights_only=False)
        a = c["args"]
        self.net = SkyNet(a["scenarios"], a["width"], extra=9 * (not a["no_gfs"]), use_field=not a["no_field"])
        self.net.load_state_dict(c["state"])
        self.net.eval()
        self.joint, self.gfs = joint, not a["no_gfs"]
        z, sky, self.near, self.clock, self.extra = np.zeros(len(k), int), [], [], [], []
        with torch.no_grad():
            for i in range(0, len(k), 256):
                x = tab.inputs(k[i:i + 256], z[i:i + 256])
                sky.append(self.net.look(x["field"], x["pos"]) if self.net.use_field else torch.zeros(len(x["near"]), D.N, 0))
                self.near.append(x["near"]), self.clock.append(x["clock"]), self.extra.append(x["extra"])
        self.sky, self.near, self.clock, self.extra = (torch.cat(v) for v in (sky, self.near, self.clock, self.extra))
        self.live = torch.from_numpy(tab.live(k, 0))

    def raw(self, s, on):
        v = self.live[s]
        r = torch.zeros_like(v, dtype=torch.bool)
        r[:, on] = True
        r = r & ~torch.isnan(v)
        known = torch.stack([torch.where(r, torch.nan_to_num(v) - 0.5, 0.0), r.float()], -1)
        return self.net.head(self.sky[s], self.near[s], known, self.clock[s], self.extra[s] if self.gfs else None)

    def __call__(self, s, on):
        w, z = self.raw(s, on)
        q, w = torch.sigmoid(z), w.exp()
        p = (w[..., None] * q).sum(2)
        return p, torch.einsum("blw,blwi,blwj->blij", w, q, q) if self.joint else None


def climate(tab, out):
    """Statistics of the training period that the simple rules may use."""
    f = f"{out}/climate.npz"
    if not os.path.exists(f):
        s = np.arange(*D.steps_of(*D.SPLIT["train"]))
        x = tab.x[s, 0]
        clear, month, part = 1 - x, np.array([D.when(i).month for i in s]), three_hours(s)
        ok = ~np.isnan(x).any(1)
        table = np.empty((12, 8, D.N))
        for i in range(12):
            m = np.nanmean(clear[month == i + 1], 0)
            for j in range(8):
                c = clear[(month == i + 1) & (part == j)]
                table[i, j] = (np.nansum(c, 0) + 20 * m) / ((~np.isnan(c)).sum(0) + 20)
        np.savez(f, mean=np.nanmean(clear, 0), table=table, both=(x[ok].T @ x[ok]) / ok.sum())
    return np.load(f)


def three_hours(s):
    return ((s * D.STEP // 60 + 6) % 24) // 3


def simple_rules(tab, k, clim):
    """Schedules that need no forecast, for the steps k + FIRST and one link."""
    j = k + D.FIRST
    month = np.array([D.when(i).month for i in j]) - 1
    rank = clim["table"][month, three_hours(j)]                               # step, station
    img = np.nan_to_num(tab.x[tab.src[k], 0], nan=1.0)
    live = np.nan_to_num(tab.x[np.minimum(k + 1, tab.n - 1), 0], nan=1.0)
    best = int(clim["mean"].argmax())
    react, c = np.empty(len(k), int), best
    for t in range(len(k)):
        if live[t, c] == 1 and (img[t] == 0).any():
            c = int(np.where(img[t] == 0, rank[t], -1).argmax())
        react[t] = c
    return {"One station": np.full(len(k), best), "Station of the month": clim["table"].mean(1).argmax(1)[month], "Move when blocked": react}


def simple_pairs(tab, k, clim):
    """The same for two links: the best fixed pair, and moving a link when it is blocked."""
    i, j = P.PAIRS.T
    best = int(clim["both"][i, j].argmin())
    img = np.nan_to_num(tab.x[tab.src[k], 0], nan=1.0)
    live = np.nan_to_num(tab.x[np.minimum(k + 1, tab.n - 1), 0], nan=1.0)
    out, c, find = np.empty(len(k), int), list(P.PAIRS[best]), {tuple(p): n for n, p in enumerate(P.PAIRS)}
    for t in range(len(k)):
        for s in (0, 1):
            free = [n for n in range(D.N) if img[t, n] == 0 and n not in c]
            if live[t, c[s]] == 1 and free:
                c[s] = max(free, key=lambda n: clim["mean"][n])
        out[t] = find[tuple(sorted(c))]
    return {"One station": np.full(len(k), best), "Move when blocked": out}


def cover(tab, work, k):
    """Share of Bangladesh with a free path at every step."""
    f = f"{work}/cover.npz"
    return np.load(f)["share"][k + D.FIRST] if os.path.exists(f) else np.full(len(k), np.nan)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--part", default="test")
    a.add_argument("--nets", nargs="*", default=["single", "joint"])
    a.add_argument("--costs", type=float, nargs="*", default=[COST])
    a.add_argument("--out", default="results")
    a.add_argument("--models", default="results", help="folder with the trained networks and climate.npz")
    a = a.parse_args()
    tab = Table(a.work)
    f = "work/baselines.pkl"
    if not os.path.exists(f):
        pickle.dump(fit_baselines(tab, a.work), open(f, "wb"))
    models = pickle.load(open(f, "rb"))
    lo, hi = D.steps_of(*D.SPLIT[a.part])
    k = np.arange(lo, min(hi, tab.n) - D.LAST)
    x = tab.x[k + D.FIRST, 0]
    y = tab.target(k, np.zeros(len(k), int)).numpy()
    feats, live = features(tab, a.work, k), tab.live(k, 0)
    fore = {n: Known(m.predict(feats[n], live)) for n, m in models.items()}
    for n in a.nets:
        fore[n] = Net(f"{a.models}/{n}.pt", tab, k, joint=True)
    skill, first = [], {}
    for n, g in fore.items():                                                 # forecast quality for stations that are not on duty
        p = torch.cat([g(slice(i, i + 2048), [0])[0] for i in range(0, len(k), 2048)]).numpy()
        first[n] = p[:, 0, 1:].astype("f2")
        ok = ~np.isnan(y[..., 1:])
        for l in range(y.shape[1]):
            o, q, t = ok[:, l], p[:, l, 1:], y[:, l, 1:]
            skill.append(dict(method=n, minutes=int(B.LEADS[l] * D.STEP), brier=float(((q - t)[o] ** 2).mean()), logloss=float(-(np.log(np.clip(np.where(t == 1, q, 1 - q), 1e-6, 1))[o]).mean())))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(f"{a.out}/first_{a.part}.npz", y=y[:, 0, 1:].astype("f2"), **first)
    json.dump(skill, open(f"{a.out}/skill_{a.part}.json", "w"), indent=0)
    np.savez_compressed(f"{a.out}/truth_{a.part}.npz", k=k, x=np.nan_to_num(x, nan=2).astype("u1"), cover=cover(tab, a.work, k))
    clim = climate(tab, a.models)
    for cost in a.costs:
        out = {}
        for pair in (False, True):
            tag = "2 " if pair else "1 "
            acts = simple_pairs(tab, k, clim) if pair else simple_rules(tab, k, clim)
            acts["Perfect foresight"] = P.oracle(x, cost, pair)
            for n, g in fore.items():
                t = time.time()
                acts[n] = P.follow(P.table(g, len(k), cost, pair), int(acts["One station"][0]))
                print(cost, tag, n, round(time.time() - t), "s", flush=True)
            for n, act in acts.items():
                s, moved = P.score(act, x, cost, pair)
                out[f"{tag}{n}|a"], out[f"{tag}{n}|s"], out[f"{tag}{n}|m"] = act.astype("i1"), s.astype("f4"), moved.astype("i1")
                print(f"{cost} {tag}{n:22s} served {np.nanmean(s):.4f}  moves per day {moved.sum() / len(k) * 72:.2f}", flush=True)
        np.savez_compressed(f"{a.out}/service_{a.part}_{cost:g}.npz", **out)
