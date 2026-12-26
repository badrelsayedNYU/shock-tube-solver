"""Figures for the 300 K wall cylinder runs (Mach 4, Re_D = 1000), from the committed CSVs.

    python scripts/heat_flux_from_fluent.py     # writes heat_flux_<run>.csv and summary.csv
    python scripts/heat_flux_figures.py         # writes the PNGs next to them

heat_flux_vs_lees.png      q/q0 round the cylinder against Lees' distribution, and their difference
heat_flux_roe_vs_ausm.png  nose heat flux on the medium mesh with the two flux schemes
heat_flux_grid.png         stagnation heat flux on the three meshes with the two flux schemes
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import house_style as hs
from heat_flux_from_fluent import DATA, HERE, RUNS, read

BOX = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
MESH_NAME = {"coarse": "coarse", "medium": "medium", "fine": "fine"}


def summary():
    return {r["run"]: r for r in csv.DictReader(open(HERE / "summary.csv"))}


def best_run(rows):
    """The finest usable AUSM mesh; Roe-FDS only if no AUSM run is usable."""
    for run in ("fine_ausm", "medium_ausm", "coarse_ausm", "fine_roe", "coarse_roe"):
        if run in rows and rows[run]["usable"] == "True":
            return run
    raise SystemExit("no usable run")


def vs_lees(rows):
    run = best_run(rows)
    a = read(HERE / f"heat_flux_{run}.csv")
    th, q, lees = a["theta_deg"], a["q_over_q0"], a["lees_2d"]
    fore = th <= 90
    diff = 100 * (q[fore] / lees[fore] - 1)
    at = lambda t: float(np.interp(t, th[fore], diff))
    within = float(np.abs(diff[th[fore] <= 45]).max())
    hs.use("web")
    fig, (ax, bx) = plt.subplots(2, 1, sharex=True, figsize=hs.figsize("web", aspect=0.78),
                                 gridspec_kw=dict(height_ratios=[3, 1.5]))
    hs.title(fig, f"Laminar heat flux follows Lees' distribution within {within:.1f}% to 45° "
                  f"and is {at(75):.1f}% above it at 75°")
    ax.plot(th[fore], lees[fore], color=hs.REFERENCE, ls="--")
    ax.plot(th, q, color=hs.SERIES[0], lw=1.6 * plt.rcParams["lines.linewidth"])
    mesh, scheme = RUNS[run][2], RUNS[run][3]
    ax.text(58, float(np.interp(58, th, q)) + 0.10, f"Fluent, {MESH_NAME[mesh]} mesh ({scheme})",
            color=hs.SERIES[0], ha="left", va="bottom", bbox=BOX)
    ax.text(70, float(np.interp(70, th, lees)) - 0.07, "Lees, from the same wall pressure",
            color=hs.REFERENCE, ha="right", va="top", bbox=BOX)
    ax.set_ylabel(hs.axis_label("Heat flux over its stagnation value", "q/q_0", "dimensionless"))
    ax.set_ylim(0, 1.05)
    bx.axhline(0, color=hs.GREY, lw=0.6)
    for other in ("coarse_ausm", "medium_ausm"):
        if other != run and other in rows and rows[other]["usable"] == "True":
            b = read(HERE / f"heat_flux_{other}.csv")
            k = b["theta_deg"] <= 90
            bx.plot(b["theta_deg"][k], 100 * (b["q_over_q0"][k] / b["lees_2d"][k] - 1), color=hs.GREY, lw=0.8)
    bx.plot(th[fore], diff, color=hs.SERIES[0])
    bx.set_ylabel("Fluent over Lees − 1, %")
    bx.set_xlabel(hs.axis_label("Angle from the stagnation point", r"\theta", "deg"))
    bx.set_xlim(0, 180)
    bx.set_xticks(np.arange(0, 181, 30))
    bx.set_ylim(-1, 8)
    bx.text(94, 5.5, "Lees is shown to 90°", color=hs.GREY, ha="left", va="center", bbox=BOX)
    bx.text(94, 2.5, "grey: coarse and medium meshes", color=hs.GREY, ha="left", va="center", bbox=BOX)
    hs.save(fig, HERE / "heat_flux_vs_lees", "web")


def roe_vs_ausm(rows):
    def curve(run):
        folder, prefix = RUNS[run][:2]
        a = read(DATA / folder / f"{prefix}_wall_mean.csv", skip=2)
        return a["theta_deg"], -a["heat_flux_mean"] / 1e3
    hs.use("web")
    fig, ax = plt.subplots(figsize=hs.figsize("web", aspect=0.55))
    asym = float(rows["medium_roe"]["asymmetry_pct_of_peak"])
    hs.title(fig, f"Roe-FDS on the medium mesh gives a lopsided nose heat flux, {asym:.0f}% of the peak\n"
                  "between top and bottom; AUSM on the same mesh is symmetric")
    th, q = curve("medium_ausm")
    ax.plot(th, q, color=hs.GREY)
    ax.text(0, q[np.abs(th).argmin()] + 1.2, "AUSM", color=hs.GREY, ha="center", va="bottom", bbox=BOX)
    th, q = curve("medium_roe")
    ax.plot(th, q, color=hs.SERIES[2], lw=1.6 * plt.rcParams["lines.linewidth"])
    k = np.abs(th - 9).argmin()
    ax.text(th[k] + 3, q[k] - 3, "Roe-FDS", color=hs.SERIES[2], ha="left", va="top", bbox=BOX)
    ax.set_xlim(-60, 60)
    ax.set_xticks(np.arange(-60, 61, 15))
    ax.set_ylim(30, 90)
    ax.set_xlabel(hs.axis_label("Angle from the stagnation point", r"\theta", "deg"))
    ax.set_ylabel(hs.axis_label("Heat flux into the wall", "q", "kW/m²"))
    hs.save(fig, HERE / "heat_flux_roe_vs_ausm", "web")


def grid(rows):
    meshes = ("coarse", "medium", "fine")
    cells = [int(rows[f"{m}_ausm"]["cells"]) for m in meshes]
    q = {s: [float(rows[f"{m}_{s}"]["q0_W_m2"]) / 1e3 if rows[f"{m}_{s}"]["usable"] == "True" else np.nan
             for m in meshes] for s in ("ausm", "roe")}
    above = 100 * (q["ausm"][1] / q["ausm"][2] - 1)
    hs.use("web")
    fig, ax = plt.subplots(figsize=hs.figsize("web", aspect=0.5))
    hs.title(fig, f"Stagnation heat flux does not converge in one direction: with AUSM the medium mesh is\n"
                  f"{above:.1f}% above the fine one, so no grid uncertainty is quoted")
    x = np.arange(3)
    ax.plot(x, q["roe"], color=hs.GREY, marker="s", ls="none", ms=1.6 * plt.rcParams["lines.markersize"])
    ax.plot(x, q["ausm"], color=hs.SERIES[0], marker="o", ls="-", ms=1.6 * plt.rcParams["lines.markersize"])
    ax.text(1.06, q["ausm"][1], "AUSM", color=hs.SERIES[0], ha="left", va="center", bbox=BOX)
    ax.text(0.06, q["roe"][0], "Roe-FDS", color=hs.GREY, ha="left", va="center", bbox=BOX)
    ax.annotate("Roe-FDS on the medium mesh:\nlopsided, not usable", xy=(1, 79.72), xytext=(1, 79.95),
                color=hs.GREY, ha="center", va="bottom", arrowprops=dict(arrowstyle="->", color=hs.GREY, lw=0.6))
    ax.set_xticks(x, [f"{m}\n{c:,} cells" for m, c in zip(meshes, cells)])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(79.7, 81.9)
    ax.set_ylabel(hs.axis_label("Stagnation heat flux", "q_0", "kW/m²"))
    hs.save(fig, HERE / "heat_flux_grid", "web")


if __name__ == "__main__":
    rows = summary()
    vs_lees(rows)
    roe_vs_ausm(rows)
    grid(rows)
