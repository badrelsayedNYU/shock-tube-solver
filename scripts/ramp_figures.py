"""Figures for the laminar compression ramps (in progress), from the committed CSVs.

    python scripts/ramp_from_fluent.py     # writes summary.csv and the *_wall_nondim.csv
    python scripts/ramp_figures.py         # writes the PNGs next to them

carter_wall.png         Mach 3, 10 deg: wall pressure and skin friction against Carter's computation
holden_wall.png         Mach 14.1, 18 deg: wall pressure, skin friction and heat flux against the measurements
carter_plate_check.png  Mach 3 plate ahead of the ramp: Fluent's skin friction against two theories
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

import house_style as hs
from ramp_from_fluent import CARTER_PUBLISHED, FOLDER, LEVELS

BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
MAIN = hs.SERIES[0]


def read(name):
    return np.genfromtxt(FOLDER / name, delimiter=",", names=True)


def published(name, quantity, x):
    with open(FOLDER / name) as fh:
        return np.array([(float(r[x]), float(r["value"])) for r in csv.DictReader(fh) if r["quantity"] == quantity]).T


def summary(case):
    with open(FOLDER / "summary.csv") as fh:
        return {r["mesh"]: r for r in csv.DictReader(fh) if r["case"] == case}


def carter_wall():
    row, runs = summary("carter")["fine"], {m: read(f"carter_{m}_wall_nondim.csv") for m in LEVELS}
    xs, xr = float(row["separation"]), float(row["reattachment"])
    bold = 1.6 * plt.rcParams["lines.linewidth"]
    fig, (ax, bx) = plt.subplots(2, 1, sharex=True, figsize=hs.figsize("web", aspect=0.95))
    hs.title(fig, f"Mach 3, 10° ramp: Fluent separates at {xs:.3f} and reattaches at {xr:.3f} of the plate length,\n"
                  "inside the published ranges (in progress)")
    for a, key, scale in ((ax, "p_over_pinf", 1), (bx, "cf", 1e3)):
        x, v = published("carter_10deg_published.csv", key, "x_over_L")
        for part in (x < 1, x > 1):
            a.plot(x[part], scale * v[part], color=hs.GREY, ls="--")
        for m in LEVELS:                                       # the three meshes lie on top of each other
            a.plot(runs[m]["x_over_L"], scale * runs[m][key], color=MAIN, lw=bold if m == "fine" else 0.8)
        a.axvline(1, color=hs.GREY, lw=0.6, ls=":")
    ax.set_ylim(1.0, 2.4)
    ax.set_ylabel(hs.axis_label("Wall pressure", r"p/p_\infty", "dimensionless"))
    ax.text(1.42, 1.82, "Fluent, three meshes\non top of each other", color=MAIN, ha="left", va="top", bbox=BOX)
    ax.text(1.32, 2.04, "Carter (1972), computed", color=hs.GREY, ha="right", va="bottom", bbox=BOX)
    ax.text(0.985, 1.08, "ramp starts", color=hs.GREY, ha="right", va="bottom", bbox=BOX)
    bx.axhline(0, color=hs.GREY, lw=0.6)
    for (key, (lo, hi)), v in zip(CARTER_PUBLISHED.items(), (xs, xr)):
        bx.axvspan(lo, hi, color=hs.GREY, alpha=0.18, lw=0)
        bx.plot(v, 0, "o", color=MAIN, ms=1.3 * plt.rcParams["lines.markersize"], zorder=5)
        bx.annotate(f"{key}\n{v:.3f}", (v, 0), (v, 5.2), color=MAIN, ha="center", va="bottom", bbox=BOX,
                    arrowprops=dict(arrowstyle="-", color=MAIN, lw=0.6))
    bx.text(1.96, 9.5, "grey bands: range of\nsix published computations", color=hs.GREY, ha="right", va="center", bbox=BOX)
    fine = runs["fine"]
    ax.text(0.03, 2.3, f"rises to {fine['p_over_pinf'].max():.1f} at the leading edge", color=MAIN, ha="left",
            va="center", bbox=BOX)
    bx.text(0.27, 11.2, f"rises to {1e3 * fine['cf'].max():.0f} at the leading edge", color=MAIN, ha="left",
            va="center", bbox=BOX)
    bx.set_xlim(0, 2)
    bx.set_ylim(-2.5, 12)
    bx.set_yticks(range(-2, 13, 2))
    bx.set_ylabel(hs.axis_label("Skin friction", r"10^3\,c_f", "dimensionless"))
    bx.set_xlabel(hs.axis_label("Distance from the leading edge", "x/L", "dimensionless"))
    hs.save(fig, FOLDER / "carter_wall", "web")


def holden_wall():
    row, runs = summary("holden")["fine"], {m: read(f"holden_{m}_wall_nondim.csv") for m in LEVELS}
    angle = np.radians(json.loads((FOLDER / "ramp_cases.json").read_text())["holden"]["angle_deg"])
    along = lambda x: np.where(x > 1, 1 + (x - 1) / np.cos(angle), x)      # the data are plotted along the wall
    x, v = published("holden_18deg_measured.csv", "cf", "x_wall_over_L")
    i = np.flatnonzero(v < 0)[0]
    measured = x[i] - v[i] * (x[i] - x[i - 1]) / (v[i] - v[i - 1])
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=hs.figsize("web", aspect=1.3))
    hs.title(fig, "Mach 14.1, 18° ramp: Fluent follows the measured rise on the ramp but separates earlier,\n"
                  f"at {float(row['separation']):.2f} of the plate length against about {measured:.2f} measured (in progress)")
    names = (("p_over_pinf", 1, hs.axis_label("Wall pressure", r"p/p_\infty", "dimensionless")),
             ("cf", 1e3, hs.axis_label("Skin friction", r"10^3\,c_f", "dimensionless")),
             ("ch", 1e3, hs.axis_label("Heat flux", r"10^3\,C_H", "dimensionless")))
    for ax, (key, scale, label) in zip(axes, names):
        for m in LEVELS:
            ax.plot(along(runs[m]["x_over_L"]), scale * runs[m][key], color=MAIN if m == "fine" else hs.GREY,
                    lw=(1.6 if m == "fine" else 0.6) * plt.rcParams["lines.linewidth"], zorder=3 if m == "fine" else 2)
        x, v = published("holden_18deg_measured.csv", key, "x_wall_over_L")
        ax.plot(x, scale * v, "o", mfc="white", mec=hs.REFERENCE, zorder=4)
        ax.axvline(1, color=hs.GREY, lw=0.6, ls=":")
        ax.set_ylabel(label)
    top, mid, low = axes
    for ax, ticks in ((top, (2, 5, 10, 20, 50)), (low, (0.5, 1, 2, 5, 10))):
        ax.set_yscale("log")
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    top.set_ylim(1.5, 90)
    top.text(1.30, 12, "Fluent, fine mesh\n(thin grey: coarse and medium)", color=MAIN, ha="left", va="top", bbox=BOX)
    top.text(1.02, 19, "Holden and Moselle,\nmeasured", color=hs.REFERENCE, ha="right", va="bottom", bbox=BOX)
    mid.axhline(0, color=hs.GREY, lw=0.6)
    mid.set_ylim(-3, 17)
    mid.text(0.99, 14, "ramp starts", color=hs.GREY, ha="right", va="center", bbox=BOX)
    low.set_ylim(0.3, 16)
    low.set_xlim(0.4, 1.9)
    low.set_xlabel(hs.axis_label("Distance along the wall from the leading edge", "s/L", "dimensionless"))
    hs.save(fig, FOLDER / "holden_wall", "web")


def carter_plate_check():
    row, a = summary("carter")["fine"], read("carter_fine_wall_nondim.csv")
    x, end = a["x_over_L"], 0.6 * float(row["separation"])
    k = (x > 0.05) & (x < end)
    fig, ax = plt.subplots(figsize=hs.figsize("web", aspect=0.55))
    hs.title(fig, "Flat-plate theory misses Fluent's skin friction by up to "
                  f"{float(row['cf_vs_plate_pct']):.0f}% because it leaves out the falling pressure;\n"
                  f"with that pressure in the theory they agree within {float(row['cf_vs_layer_pct']):.1f}% (in progress)")
    ax.axvspan(0.3, end, color=hs.GREY, alpha=0.15, lw=0)
    ax.text((0.3 + end) / 2, 21.5, "window for the check", color=hs.GREY, ha="center", va="center")
    ax.axhline(0, color=hs.GREY, lw=0.6)
    flat, layer = (100 * (a["cf"][k] / a[c][k] - 1) for c in ("cf_flat_plate", "cf_boundary_layer"))
    ax.plot(x[k], flat, color=hs.GREY)
    ax.plot(x[k], layer, color=MAIN, lw=1.6 * plt.rcParams["lines.linewidth"])
    ax.text(0.17, np.interp(0.17, x[k], flat) + 0.9, "against flat-plate theory", color=hs.GREY, ha="left", va="bottom")
    ax.text(0.07, np.interp(0.07, x[k], layer) - 0.9, "against the boundary-layer\nequations with Fluent's\nwall pressure",
            color=MAIN, ha="left", va="top")
    ax.set_xlim(0.05, 0.55)
    ax.set_ylim(-9, 24)
    ax.set_xlabel(hs.axis_label("Distance from the leading edge", "x/L", "dimensionless"))
    ax.set_ylabel("Fluent's skin friction over theory − 1, %")
    hs.save(fig, FOLDER / "carter_plate_check", "web")


if __name__ == "__main__":
    hs.use("web")
    carter_wall()
    holden_wall()
    carter_plate_check()
