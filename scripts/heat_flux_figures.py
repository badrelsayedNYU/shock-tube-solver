"""Figures for the 300 K wall cylinder runs (Mach 4, Re_D = 1000), from the committed CSVs.

    python scripts/heat_flux_from_fluent.py     # writes heat_flux_<run>.csv and summary.csv
    python scripts/heat_flux_figures.py         # writes the PNGs next to them

heat_flux_vs_lees.png      q/q0 round the cylinder against Lees' distribution, and their difference
heat_flux_roe_vs_ausm.png  nose heat flux on the medium mesh with the two flux schemes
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
    bx.plot(th[fore], diff, color=hs.SERIES[0])
    bx.set_ylabel("Fluent over Lees − 1, %")
    bx.set_xlabel(hs.axis_label("Angle from the stagnation point", r"\theta", "deg"))
    bx.set_xlim(0, 180)
    bx.set_xticks(np.arange(0, 181, 30))
    bx.set_ylim(-1, 8)
    bx.text(94, 4, "Lees is shown to 90°", color=hs.GREY, ha="left", va="center", bbox=BOX)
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


if __name__ == "__main__":
    rows = summary()
    vs_lees(rows)
    roe_vs_ausm(rows)
