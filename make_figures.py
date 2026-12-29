"""All plots of the README and the report, from the files in results/."""
import argparse, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from monsoonlink import clouds as C, geometry as G

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.8, "xtick.color": "#444", "ytick.color": "#444",
                     "axes.titlesize": 10, "figure.dpi": 200, "savefig.dpi": 260, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
BLUE, ORANGE, TEAL, VIOLET, GREY = "#2f6db3", "#d9601a", "#1b8a6b", "#6b4fb8", "#8a8a8a"
MONTHS = list("JFMAMJJASOND")
NAMES = {"One station": "Fixed", "Station of the month": "Station of the month", "Move when blocked": "Move when blocked", "Last image": "Last image",
         "Weather model": "Weather model (GFS)", "Moving clouds": "Moving clouds", "Boosted trees": "Boosted trees", "single": "Network, independent",
         "joint": "Network, joint", "Perfect foresight": "Perfect foresight"}


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e4e4e4", lw=0.7)
    ax.set_axisbelow(True)


def year(o, m):
    t = pd.read_csv(f"{o}/monthly_test.csv")
    f, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.axvspan(6 - 0.5, 9 + 0.5, color="#f1f4f8", lw=0)
    ax.text(7.5, 0.985, "monsoon", ha="center", va="top", color="#666", transform=ax.get_xaxis_transform())
    for col, c, ls, lab, dy in ((t["any_station"], GREY, "--", "any of the 8 stations free", 0.055), (t[f"2 {m}"], TEAL, "-", "two links, planned", 0.0), (t[f"1 {m}"], ORANGE, "-", "one link, planned", -0.03),
                                (t["1 One station"], BLUE, "-", "one fixed station", 0)):
        ax.plot(t.month, 100 * col, ls, color=c, lw=2, marker="o", ms=3.5)
        ax.text(12.2, 100 * (col.iloc[-1] + dy), lab, color="#222", va="center", fontsize=9)
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_xlim(0.6, 12.4), ax.set_ylim(0, 103)
    ax.set_ylabel("Time in service, 2026 (%)")
    grid(ax)
    f.savefig("figures/year.png")


def methods(o, m):
    d = pd.read_csv(f"{o}/summary_test.csv")
    order = ["One station", "Station of the month", "Weather model", "Move when blocked", "Last image", "Moving clouds", "Boosted trees", m, "Perfect foresight"]
    f, axs = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, n in zip(axs, (1, 2)):
        for y, k in enumerate(order[::-1]):
            q = d[(d.links == n) & (d.method == k) & (d.season == "monsoon")]
            if q.empty:
                continue
            q = q.iloc[0]
            c = {m: ORANGE, "Perfect foresight": "#c9ced6"}.get(k, BLUE)
            ax.barh(y, 100 * q.served, 0.66, color=c)
            ax.plot([100 * q.low, 100 * q.high], [y, y], color="#222", lw=1)
            ax.text(100 * q.high + 1.5, y, f"{100 * q.served:.0f}", va="center", fontsize=9)
        ax.set_title(f"({'ab'[n - 1]}) {'One link' if n == 1 else 'Two links'}", loc="left")
        ax.set_xlim(0, 105), ax.set_xlabel("Time in service, June to September (%)")
        grid(ax, "x")
    axs[0].set_yticks(range(len(order)), [("Proposed network" if k == m else NAMES[k]) for k in order[::-1]])
    axs[1].tick_params(axis="y", length=0)
    f.savefig("figures/methods.png")


def forecast(o, m):
    s = pd.DataFrame(json.load(open(f"{o}/skill_test.json")))
    sky = json.load(open(f"{o}/sky_test.json"))
    f, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.5, "width_ratios": [1.25, 1, 0.8]})
    for k, col, lab in (("Weather model", GREY, "weather model"), ("Last image", BLUE, "last image"), ("Moving clouds", VIOLET, "moving clouds"), ("Boosted trees", TEAL, "boosted trees"), (m, ORANGE, "network")):
        q = s[s.method == k]
        a.plot(q.minutes, q.brier, color=col, lw=1.8, marker="o", ms=2.5, label=lab)
    a.set_ylim(0.08, None), a.set_xticks([40, 80, 120, 160])
    a.set_xlabel("Minutes after the image"), a.set_ylabel("Brier score"), f.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.09), columnspacing=1.4, handlelength=1.6)
    a.set_title("(a)", loc="left")
    r = np.array(sky["reliability"])
    b.plot([0, 1], [0, 1], color="#bbb", lw=1)
    b.plot(r[:, 0], r[:, 1], color=ORANGE, lw=1.8, marker="o", ms=3.5)
    b.set_xlabel("Forecast chance"), b.set_ylabel("Blocked in reality"), b.set_title("(b)", loc="left"), b.set_xlim(-0.03, 1.03), b.set_ylim(-0.03, 1.03)
    v = [sky["correlation_of_states"], sky["correlation_of_forecast_errors"]]
    c.bar([0, 1], v, 0.6, color=[BLUE, ORANGE])
    for i, q in enumerate(v):
        c.text(i, q + 0.003, f"{q:.2f}", ha="center")
    c.set_ylim(0, 0.18)
    c.set_xticks([0, 1], ["sky\nstates", "forecast\nerrors"]), c.set_ylabel("Correlation between stations"), c.set_title("(c)", loc="left")
    [grid(x) for x in (a, b, c)]
    f.savefig("figures/forecast.png")


def places(o, work):
    z = np.load(f"{work}/cover.npz")
    la, lo = C.pixel_grid()
    d = json.load(open("data/borders.json"))
    wet = z["clear"][5:9].mean(0)
    f, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True, gridspec_kw={"wspace": 0.05})
    cm1 = LinearSegmentedColormap.from_list("a", ["#f4f7fa", "#9cbfe6", "#2f6db3", "#123a66"])
    cm2 = LinearSegmentedColormap.from_list("b", ["#fdf6f1", "#f3b48c", "#d9601a", "#7a2f05"])
    for ax, v, cm, t in ((axs[0], 100 * wet, cm1, "(a) Free path in the monsoon (% of time)"), (axs[1], 100 * z["rescue"][1], cm2, "(b) Free while all 8 stations are blocked (%)")):
        p = ax.pcolormesh(lo[::2, ::2], la[::2, ::2], v[::2, ::2], cmap=cm, vmin=0, vmax=70, shading="nearest", rasterized=True)
        for g in d.values():
            for poly in g:
                q = np.array(poly)
                ax.plot(q[:, 0], q[:, 1], color="#444", lw=0.5)
        s = np.array([[x[2], x[1]] for x in G.STATIONS])
        ax.scatter(*s.T, s=9, c="#fff", edgecolors="#111", linewidths=0.8, zorder=5)
        ax.set_xlim(80, 95.5), ax.set_ylim(20.3, 27.6), ax.set_aspect(1.09)
        ax.set_title(t, loc="left"), ax.set_xticks([82, 86, 90, 94], ["82° E", "86°", "90°", "94°"]), ax.set_yticks([21, 24, 27], ["21° N", "24°", "27°"])
        for e in ax.spines.values():
            e.set_visible(True)
        b = f.colorbar(p, ax=ax, orientation="horizontal", pad=0.13, aspect=40, fraction=0.05)
        b.outline.set_linewidth(0)
    f.savefig("figures/places.png")


def stress(o):
    s = pd.read_csv(f"{o}/stress.csv")
    s = s[s.season == "monsoon"]
    base = s[(s.test == "base") & (s.case == "network")].iloc[0]
    fixed = s[(s.test == "base") & (s.case == "one station")].iloc[0]
    f, axs = plt.subplots(1, 4, figsize=(7.1, 2.3), sharey=True, gridspec_kw={"wspace": 0.1, "width_ratios": [1.1, 1, 0.8, 1.2]})
    sets = [("cost of a move", "(a) Price of a move", ["0 min", "1 min", "2 min", "5 min", "10 min"], ["0", "1", "2", "5", "10\nmin"]),
            ("image age, no live state", "(b) Age of the image", ["40 min", "60 min", "80 min", "100 min"], ["40", "60", "80", "100\nmin"]),
            ("images missing", "(c) Missing images", ["0%", "20%", "50%"], ["0", "20", "50\n%"]), ("other truth", "(d) Cloud rules", None, None)]
    for ax, (t, title, cases, lab) in zip(axs, sets):
        q = s[s.test == t].set_index("case")
        if cases is None:
            cases, lab = ["0.5 dB for ice cloud", "3 dB for ice cloud", "6 dB (base)", "10 dB for ice cloud", "thin clouds (1 km)", "deep clouds (4 km)"], ["0.5", "3", "6", "10\ndB", "1", "4\nkm"]
        for col, c in (("two", TEAL), ("one", ORANGE)):
            v = [100 * (q.loc[k, col] if k in q.index else base[col]) for k in cases]
            ax.plot(range(len(v)), v, color=c, lw=1.8 if t != "other truth" else 0, marker="o", ms=4)
        if t == "other truth":
            r = s[s.test == "other truth, one station"].set_index("case")
            ax.plot(range(len(cases)), [100 * (r.loc[k, "one"] if k in r.index else fixed.one) for k in cases], "o", color=BLUE, ms=4)
        ax.set_xticks(range(len(cases)), lab), ax.set_title(title, loc="left", fontsize=9), ax.set_xlim(-0.4, len(cases) - 0.6)
        grid(ax)
    axs[0].set_ylim(0, 100), axs[0].set_ylabel("Time in service,\nmonsoon (%)")
    h = [plt.Line2D([], [], color=c, marker="o", ms=4, lw=1.8 if c != BLUE else 0, label=l) for c, l in ((TEAL, "two links"), (ORANGE, "one link"), (BLUE, "one fixed station"))]
    f.legend(handles=h, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=9)
    f.savefig("figures/stress.png")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="results")
    a.add_argument("--work", default="work")
    a.add_argument("--main", default="joint")
    a = a.parse_args()
    year(a.out, a.main), methods(a.out, a.main), forecast(a.out, a.main), places(a.out, a.work), stress(a.out)
