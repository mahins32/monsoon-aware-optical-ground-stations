"""Station choice: planning over a forecast, simple rules, and the best possible schedule."""
from itertools import combinations
import numpy as np
import torch

PAIRS = np.array(list(combinations(range(8), 2)))
SINGLE = np.arange(8)[:, None]


def _moves():
    """For every old and new pair: number of links kept (0, 1, 2) and which one is kept."""
    kept, which = np.zeros((28, 28), int), np.zeros((28, 28), int)
    for a, x in enumerate(PAIRS):
        for b, y in enumerate(PAIRS):
            c = set(x) & set(y)
            kept[a, b], which[a, b] = len(c), min(c) if c else 0
    return kept, which


KEPT, WHICH = _moves()


def gains(p, both, cost, pair):
    """Expected service of every move, shape (..., old, new).

    p: chance that a station is blocked (..., 8). both: chance that two are blocked together
    (..., 8, 8), or None for independent stations. A link that moves is dark for the share `cost` of
    the step. With two links, the one that stays carries the data alone in the meantime.
    """
    if not pair:
        return (1 - p)[..., None, :] * (torch.eye(8) * cost + 1 - cost)
    i, j = PAIRS.T
    up = 1 - (p[..., i] * p[..., j] if both is None else both[..., i, j])
    k = torch.from_numpy(KEPT)
    alone = torch.where(k == 1, (1 - p)[..., WHICH], 0.0)
    return torch.where(k == 2, up[..., None, :], (1 - cost) * up[..., None, :] + cost * alone)


def plan(p, both, cost, pair):
    """Best first move for every old choice. p: (time, horizon, 8). Returns (time, old, new) values.

    The clouds do not react to the choice, so the best plan for a given forecast follows from one
    backward pass over the horizon. Only the first move is used. Then a new image arrives.
    """
    n = 28 if pair else 8
    v = torch.zeros(len(p), n)
    for l in range(p.shape[1] - 1, -1, -1):
        q = gains(p[:, l], None if both is None else both[:, l], cost, pair) + v[:, None]
        v = q.max(-1).values
    return q + 1e-6 * torch.eye(n)          # no move without a reason


def table(forecast, steps, cost, pair, chunk=2048):
    """Moves (time, old) -> new. forecast(slice, old stations) returns p and both."""
    old = PAIRS if pair else SINGLE
    out = np.empty((steps, len(old)), int)
    with torch.no_grad():
        for a in range(0, steps, chunk):
            s = slice(a, min(a + chunk, steps))
            for o, on in enumerate(old):
                p, both = forecast(s, on)
                out[s, o] = plan(p, both, cost, pair)[:, o].argmax(-1).numpy()
    return out


def follow(tab, start=0):
    a, out = start, np.empty(len(tab), int)
    for t in range(len(tab)):
        a = tab[t, a]
        out[t] = a
    return out


def oracle(x, cost, pair):
    """Best schedule when the whole future is known. x: (time, 8), 1 blocked, nan not observed."""
    y = torch.nan_to_num(torch.from_numpy(np.asarray(x, "f4")), nan=1.0)
    n = 28 if pair else 8
    v, arg = torch.zeros(n, dtype=torch.float64), np.empty((len(y), n), "i2")
    g = torch.cat([gains(c, None, cost, pair) for c in y.split(2000)]).double()
    for t in range(len(y) - 1, -1, -1):
        q = g[t] + v + 1e-9 * torch.eye(n)
        v, i = q.max(-1)
        arg[t] = i.numpy()
    return follow(arg, int(v.argmax()))


def score(a, x, cost, pair):
    """Served share of every step (nan where the sky was not observed) and links moved."""
    prev, t = np.concatenate([a[:1], a[:-1]]), np.arange(len(a))
    if not pair:
        return (1 - x[t, a]) * np.where(a != prev, 1 - cost, 1.0), (a != prev).astype(int)
    i, j = PAIRS[a].T
    up, k = 1 - x[t, i] * x[t, j], KEPT[prev, a]
    alone = np.where(k == 1, 1 - x[t, WHICH[prev, a]], 0)
    return np.where(k == 2, up, (1 - cost) * up + cost * alone), 2 - k
