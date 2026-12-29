"""Forecasts to compare with: simple statistics, moving clouds, the official weather model, boosted trees.

Each one gives, for every planned step and station, the chance of a blocked path twice: without and
with the state of the own link, which a station on duty sees live.
"""
import numpy as np
from .data import FIRST, LAST, N

LEADS = np.arange(FIRST, LAST + 1)


def flow(field, src, reach=6):
    """Cloud motion between images 40 minutes apart, in coarse cells per 20 minutes, one vector per station area.

    Classic block matching: the shift of the older picture that fits the newer one best.
    """
    from .geometry import STATIONS, ecef, pixel
    s = np.array([[a, b] for _, a, b in STATIONS])
    r, c = pixel(ecef(s[:, 0], s[:, 1]))
    rc = np.stack([(r - 1400) / 4, (c - 400) / 4], -1)
    ctr = rc.mean(0).round().astype(int)
    half = 22
    out = np.zeros((len(src), 2), "f4")
    img = lambda k: field[k, :2].astype("f4").sum(0) / 255
    r0, c0 = np.clip(ctr - half, reach, 100 - reach - 2 * half)
    for k in range(2, len(src)):
        new, old = img(src[k]), img(src[k - 2])
        a = new[r0:r0 + 2 * half, c0:c0 + 2 * half]
        if src[k] == src[k - 2] or a.std() < 0.03:
            out[k] = out[k - 1] * 0.9
            continue
        a = a - a.mean()
        best = np.empty((2 * reach + 1, 2 * reach + 1), "f4")
        for i in range(-reach, reach + 1):
            for j in range(-reach, reach + 1):
                b = old[r0 - i:r0 - i + 2 * half, c0 - j:c0 - j + 2 * half]
                best[i + reach, j + reach] = ((b - b.mean()) * a).mean() / (b.std() + 1e-3)
        i, j = np.unravel_index(best.argmax(), best.shape)
        d = np.array([i, j], float)
        for ax, m in ((0, i), (1, j)):                                    # sub-cell peak
            if 0 < m < 2 * reach:
                l, h = (best[m - 1, j], best[m + 1, j]) if ax == 0 else (best[i, m - 1], best[i, m + 1])
                d[ax] += 0.5 * (l - h) / (l - 2 * best[i, j] + h - 1e-9)
        out[k] = 0.5 * out[k - 1] + 0.5 * (d - reach) / 2                 # smooth in time
    return out, rc


def upstream(field, src, motion, rc):
    """Blocked share of the cloud picture that will be over each station, for every planned step."""
    from scipy.ndimage import uniform_filter
    out = np.empty((len(src), len(LEADS), N, 2), "f4")
    for k in range(len(src)):
        f = field[src[k], 0].astype("f4") / 255
        g = [uniform_filter(f, w, mode="nearest") for w in (3, 9)]
        p = rc[None] - motion[k] * LEADS[:, None, None]
        i, j = np.clip(np.rint(p[..., 0]), 0, 99).astype(int), np.clip(np.rint(p[..., 1]), 0, 99).astype(int)
        out[k] = np.stack([a[i, j] for a in g], -1)
    return out


def logit(p, e=0.02):
    p = np.clip(p, e, 1 - e)
    return np.log(p / (1 - p))


class Logistic:
    """One small logistic model per planned step, with an offset per station."""

    def fit(self, feats, known, y):
        """feats(l) -> (sample, station, feature). known: (sample, station) state of the own link."""
        from sklearn.linear_model import LogisticRegression
        self.m = []
        for l in range(len(LEADS)):
            pair = []
            for use in (0, 1):
                x, t = self.table(feats(l), known, use), y[:, l].reshape(-1)
                ok = ~np.isnan(t) & ~np.isnan(x).any(1)
                pair.append(LogisticRegression(C=1.0, max_iter=300).fit(x[ok], t[ok]))
            self.m.append(pair)
        return self

    @staticmethod
    def table(f, known, use):
        n = len(f)
        one = np.broadcast_to(np.eye(N), (n, N, N))
        parts = [f, one[..., 1:]] + ([known[..., None]] if use else [])
        return np.concatenate(parts, -1).reshape(n * N, -1).astype("f4")

    def predict(self, feats, known):
        n = len(known)
        out = np.empty((2, n, len(LEADS), N), "f4")
        for l, pair in enumerate(self.m):
            for use in (0, 1):
                x = np.nan_to_num(self.table(feats(l), known, use), nan=0.5)
                out[use, :, l] = pair[use].predict_proba(x)[:, 1].reshape(n, N)
        return out


class Trees(Logistic):
    """Gradient boosted trees on all tabular inputs, one model per planned step."""

    def fit(self, feats, known, y):
        import lightgbm as lgb
        self.m = []
        for l in range(len(LEADS)):
            pair = []
            for use in (0, 1):
                x, t = self.table(feats(l), known, use), y[:, l].reshape(-1)
                ok = ~np.isnan(t)
                pair.append(lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=400, subsample=0.5,
                                               subsample_freq=1, colsample_bytree=0.6, n_jobs=2, verbose=-1, random_state=0).fit(x[ok], t[ok]))
            self.m.append(pair)
        return self


def with_known(p, prev_pairs=None):
    """(2, time, lead, station) -> (time, old, lead, station): the old station uses its live state."""
    old = np.arange(N)[:, None] if prev_pairs is None else prev_pairs
    out = np.repeat(p[0][:, None], len(old), 1)
    for a, on in enumerate(old):
        out[:, a][..., on] = p[1][..., on]
    return out
