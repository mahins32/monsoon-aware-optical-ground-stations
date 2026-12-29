from itertools import product
import numpy as np, pytest, torch
from monsoonlink import clouds as C, data as D, geometry as G, policy as P
from monsoonlink.network import SkyNet, both_blocked, marginal, nll


def test_look_angles():
    el, az = G.elevation_azimuth(0.0, 100.0, 100.0)
    assert el == pytest.approx(90, abs=1e-3)
    el, az = G.elevation_azimuth(0.0, 80.0, 100.0)
    assert az == pytest.approx(90) and 60 < el < 70
    el, az = G.elevation_azimuth(23.99, 90.38, G.BSAT)
    assert el == pytest.approx(47.4, abs=0.1) and az == pytest.approx(126.5, abs=0.1)


def test_height_is_kept_on_the_path():
    h = np.array([0.5, 3.0, 12.0, 18.0])
    assert np.allclose(G.height(G.path_points(23.0, 90.0, h)), h, atol=1e-6)


def test_pixel_grid_and_projection_are_inverse():
    la, lo = C.pixel_grid()
    r, c = G.pixel(G.ecef(la[::50, ::50], lo[::50, ::50]))
    rr, cc = np.meshgrid(np.arange(1400, 1800, 50), np.arange(400, 800, 50), indexing="ij")
    assert np.abs(r - rr).max() < 1e-6 and np.abs(c - cc).max() < 1e-6


def test_path_stays_on_one_image_row():
    """Both satellites sit in the plane of the equator, so the path is drawn along a row."""
    r, c = G.path_pixels(23.99, 90.38, [0, 6, 12, 18])
    assert np.ptp(r) < 0.2 and np.all(np.diff(c) < 0) and 3 < c[0] - c[2] < 4


def sky(top_km, depth, where):
    m, h, c = np.zeros((400, 400), "i1"), np.zeros((400, 400), "u1"), np.zeros((400, 400), "u1")
    m[where], h[where], c[where] = 3, int(top_km * 10), int(depth * 10)
    return m, h, c


def test_high_cloud_blocks_where_the_path_crosses_it():
    p = C.PathLoss([23.99], [90.38])
    r, c = np.rint(G.path_pixels(23.99, 90.38, [0.0, 12.0])).astype(int)
    r, c = r - 1400, c - 400
    here = sky(12, 5, (slice(r[0] - 1, r[0] + 2), slice(c[0], c[0] + 1)))          # drawn at the station
    there = sky(12, 5, (slice(r[1] - 1, r[1] + 2), slice(c[1], c[1] + 1)))         # drawn where the path is at 12 km
    assert p(*here)[0] == 0 and p(*there)[0] > 25
    n = C.PathLoss([23.99], [90.38], slant=False)
    assert n(*here)[0] > 25 and n(*there)[0] == 0


def test_thin_ice_passes_and_low_cloud_blocks():
    p = C.PathLoss([23.99], [90.38])
    everywhere = (slice(None), slice(None))
    assert p(*sky(13, 0.5, everywhere))[0] == pytest.approx(0.5 * 4.343 / np.sin(np.radians(47.4)), rel=0.01)
    assert p(*sky(2, 0.5, everywhere))[0] == C.MAX_DB
    m, h, c = sky(13, 0.5, everywhere)
    h[:] = 255                                                                     # cloudy without a height
    assert p(m, h, c)[0] == C.MAX_DB


def test_scenario_forecast_is_a_probability():
    torch.manual_seed(0)
    logw, z = torch.randn(3, 8, 4).log_softmax(-1), torch.randn(3, 8, 4, 8)
    total = 0
    for y in product((0.0, 1.0), repeat=8):
        t = torch.full((3, 8, 8), float("nan"))
        t[:, 2] = torch.tensor(y)
        for b in range(1):
            total += torch.exp(-nll(logw[:1], z[:1], t[:1]) * 8)
    assert float(total) == pytest.approx(1, abs=1e-4)
    p, both = marginal(logw, z), both_blocked(logw, z)
    assert (both <= p[..., None] + 1e-6).all() and torch.allclose(both, both.transpose(-1, -2))
    q = torch.sigmoid(z)
    assert float(both[0, 0, 1, 2]) == pytest.approx(float((logw[0, 0].exp() * q[0, 0, :, 1] * q[0, 0, :, 2]).sum()), abs=1e-6)


@pytest.mark.parametrize("pair", [False, True])
def test_plan_is_the_best_of_all_plans(pair):
    torch.manual_seed(1)
    p, cost, n = torch.rand(2, 3, 8), 0.3, 28 if pair else 8
    q = P.plan(p, None, cost, pair)
    g = P.gains(p, None, cost, pair)
    old = 5
    best = max((float(g[0, 0, old, a] + g[0, 1, a, b] + g[0, 2, b, c]), a) for a in range(n) for b in range(n) for c in range(n))
    assert int(q[0, old].argmax()) == best[1] and float(q[0, old].max()) == pytest.approx(best[0], abs=1e-4)


@pytest.mark.parametrize("pair", [False, True])
def test_oracle_and_score_agree(pair):
    rng = np.random.default_rng(0)
    x, n = (rng.random((4, 8)) < 0.8).astype("f4"), 28 if pair else 8
    a = P.oracle(x, 0.3, pair)
    got = P.score(a, x, 0.3, pair)[0].sum()
    if not pair:
        assert got == pytest.approx(max(P.score(np.array(s), x, 0.3, False)[0].sum() for s in product(range(8), repeat=4)))
    for _ in range(3000):
        assert got >= P.score(rng.integers(0, n, 4), x, 0.3, pair)[0].sum() - 1e-6


def test_second_link_carries_the_move():
    x = np.zeros((2, 8), "f4")
    a = np.array([P.PAIRS.tolist().index([0, 1]), P.PAIRS.tolist().index([0, 2])])
    s, moved = P.score(a, x, 0.5, True)
    assert s.tolist() == [1, 1] and moved.tolist() == [0, 1]
    s, moved = P.score(np.array([0, 1]), x, 0.5, False)
    assert s.tolist() == [1, 0.5]


def test_network_shapes_and_live_state():
    net = SkyNet(4, 8, extra=9).eval()
    f, pos = torch.rand(2, 12, 100, 100), torch.zeros(2, 8, 2)
    a = net(f, pos, torch.rand(2, 8, 24), torch.zeros(2, 8, 2), torch.zeros(2, 8), torch.zeros(2, 8, 9))
    assert a[0].shape == (2, 8, 4) and a[1].shape == (2, 8, 4, 8)
    assert torch.allclose(a[0].exp().sum(-1), torch.ones(2, 8))


def test_split_has_no_overlap():
    a, b, c = (D.steps_of(*D.SPLIT[s]) for s in ("train", "tune", "test"))
    assert a[1] == b[0] and b[1] == c[0] and D.when(c[0]).year == 2026
