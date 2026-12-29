"""Joint cloud forecast for all stations: a mixture of sky scenarios."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import FIRST, LAGS, LAST, N

LEADS = LAST - FIRST + 1


def block(a, b, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, dil, dil, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class SkyNet(nn.Module):
    """P(all stations at lead l) = sum over scenarios w of weight(w, l) * product over stations q(w, l, n).

    One scenario may be "overcast in the south", another "breaks everywhere". Inside a scenario the
    stations are independent, so the chance that a pair is blocked together has a closed form.
    `scenarios=1` gives the usual independent forecast.
    """

    def __init__(self, scenarios=8, width=32, hidden=192, extra=0, use_field=True):
        super().__init__()
        self.w, self.use_field = scenarios, use_field
        self.a = nn.Sequential(block(3 * LAGS, width, 2), block(width, width))
        self.b = nn.Sequential(block(width, 2 * width, 2), block(2 * width, 2 * width))
        self.c = nn.Sequential(block(2 * width, 3 * width, 2), block(3 * width, 3 * width, 1, 2))
        site = 6 * width * use_field + LAGS * 6 + 2 + extra
        self.site = nn.Sequential(nn.Linear(site, 96), nn.SiLU(), nn.Dropout(0.1), nn.Linear(96, 48))
        self.name = nn.Parameter(torch.zeros(N, 48))
        self.mix = nn.Sequential(nn.SiLU(), nn.Linear(N * 48 + 8, hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.SiLU())
        self.weight = nn.Linear(hidden, LEADS * scenarios)
        self.shift = nn.Linear(hidden, LEADS * scenarios * N)
        self.local = nn.Linear(48, LEADS * scenarios)
        nn.init.normal_(self.shift.weight, std=0.01)

    def look(self, field, pos):
        """field: (batch, 3 * LAGS, 100, 100). pos: (batch, station, 2) as (x, y) in [-1, 1]."""
        a = self.a(field)
        b = self.b(a)
        c = self.c(b)
        g = pos[:, :, None]
        return torch.cat([F.grid_sample(m, g, align_corners=False)[..., 0].transpose(1, 2) for m in (a, b, c)], -1)

    def head(self, sky, near, known, clock, extra=None):
        """known: (batch, station, 2): own link seen last (1 blocked, 0 clear) and whether it was seen."""
        x = [near.flatten(2), known] + ([sky] if self.use_field else []) + ([extra] if extra is not None else [])
        s = self.site(torch.cat(x, -1)) + self.name
        h = self.mix(torch.cat([s.flatten(1), clock], -1))
        B = len(s)
        logw = self.weight(h).view(B, LEADS, self.w).log_softmax(-1)
        z = self.shift(h).view(B, LEADS, self.w, N) + self.local(F.silu(s)).view(B, N, LEADS, self.w).permute(0, 2, 3, 1)
        return logw, z                      # z: logit of "blocked"

    def forward(self, field, pos, near, known, clock, extra=None):
        return self.head(self.look(field, pos) if self.use_field else None, near, known, clock, extra)


def nll(logw, z, y):
    """Joint negative log likelihood per station. y: (batch, lead, station), nan where not observed."""
    ok = ~torch.isnan(y)
    t = torch.nan_to_num(y)[:, :, None]
    lp = -(F.binary_cross_entropy_with_logits(z, t.expand_as(z), reduction="none") * ok[:, :, None]).sum(-1)
    return -torch.logsumexp(logw + lp, -1).sum() / ok.sum()


def marginal(logw, z):
    return (logw.exp()[..., None] * torch.sigmoid(z)).sum(2)          # (batch, lead, station)


def both_blocked(logw, z):
    q = torch.sigmoid(z)
    return torch.einsum("blw,blwi,blwj->blij", logw.exp(), q, q)      # diagonal is not used
