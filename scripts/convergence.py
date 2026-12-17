"""Grid convergence study.

Left panel: L1(rho) vs. N on Sod for N = 50 ... 1600.
Right panel: the same schemes on a smooth periodic density wave, where the formal
order is attainable, for contrast.

Writes figures/convergence.png and results/convergence_sod.csv.
Usage: python scripts/convergence.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import house_style as hs

from shocktube.analysis import l1_error, observed_order
from shocktube.cases import CASES, RiemannCase
from shocktube.solver import solve

ROOT = Path(__file__).resolve().parent.parent
N_LIST = np.array([50, 100, 200, 400, 800, 1600])
FLUXES = ("rusanov", "roe", "hllc")
LIMITERS = ("none", "minmod", "vanleer", "superbee")

# (flux, limiter, label, color, marker) for the plotted subset
# Okabe-Ito colours; first-order schemes dashed, second-order solid.
OI = hs.OKABE_ITO
PLOTTED = (
    ("rusanov", "none", "Rusanov, 1st order", OI["green"], "o"),
    ("roe", "none", "Roe, 1st order", OI["orange"], "D"),
    ("hllc", "none", "HLLC, 1st order", OI["black"], "s"),
    ("hllc", "minmod", "HLLC + minmod", OI["purple"], "v"),
    ("hllc", "vanleer", "HLLC + van Leer", OI["blue"], "^"),
    ("hllc", "superbee", "HLLC + superbee", OI["vermillion"], "P"),
)

WAVE = RiemannCase("wave", "smooth density wave", (1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
                   x0=0.5, t_end=1.0)


def wave_init(x):
    """rho = 1 + 0.2 sin(2 pi x), u = 1, p = 1: exact solution is rho(x - t) (pure advection)."""
    return np.array([1.0 + 0.2 * np.sin(2 * np.pi * x), np.ones_like(x), np.ones_like(x)])


def sod_errors(flux, limiter):
    case = CASES["sod"]
    return np.array([l1_error(solve(case, N=N, flux=flux, limiter=limiter), case) for N in N_LIST])


def wave_errors(flux, limiter):
    errs = []
    for N in N_LIST:
        res = solve(WAVE, N=N, flux=flux, limiter=limiter, bc="periodic", W_init=wave_init)
        errs.append(np.sum(np.abs(res.W[0] - wave_init(res.x - WAVE.t_end)[0])) * res.dx)
    return np.array(errs)


def add_reference_slopes(ax, orders, x_anchor, y_anchor):
    for p in orders:
        N = np.array([x_anchor, x_anchor * 4])
        ax.plot(N, y_anchor * (N / x_anchor) ** -p, color=hs.GREY, ls=":", lw=1.2)
        ax.text(N[1] * 1.08, y_anchor * 4.0**-p, f"slope {p:g}", color=hs.GREY, va="center")


def label_line_ends(ax, ends, min_gap=0.045):
    """Write each curve's observed order just right of its last point, nudged apart vertically."""
    lo, hi = (np.log10(v) for v in ax.get_ylim())
    items = sorted(((np.log10(y) - lo) / (hi - lo), txt, c) for y, txt, c in ends)
    pos = [it[0] for it in items]
    for _ in range(50):                      # simple 1D repel in axes-fraction units
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap:
                mid = 0.5 * (pos[i] + pos[i - 1])
                pos[i - 1], pos[i] = mid - min_gap / 2, mid + min_gap / 2
    for (y0, txt, c), yf in zip(items, pos):
        ax.annotate(txt, xy=(N_LIST[-1], 10 ** (lo + y0 * (hi - lo))), xycoords="data",
                    xytext=(1650 * 1.12, 10 ** (lo + yf * (hi - lo))), textcoords="data",
                    color=c, va="center", ha="left", fontweight="bold",
                    fontsize=hs.current().font_pt - 1)


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    sod = {(f, l): sod_errors(f, l) for f in FLUXES for l in LIMITERS}
    with open(ROOT / "results" / "convergence_sod.csv", "w") as fh:
        fh.write("flux,limiter," + ",".join(f"N={N}" for N in N_LIST) + ",observed_order\n")
        for (f, l), e in sod.items():
            fh.write(f"{f},{l}," + ",".join(f"{v:.6e}" for v in e) +
                     f",{observed_order(N_LIST, e):.3f}\n")
            print(f"Sod  {f:8s} {l:9s} order = {observed_order(N_LIST, e):.2f}")

    hs.use("web")
    fig, (ax_sod, ax_wave) = plt.subplots(1, 2, figsize=hs.figsize("web", 0.56))
    ends = {ax_sod: [], ax_wave: []}
    for flux, limiter, label, color, marker in PLOTTED:
        ls = "--" if limiter == "none" else "-"
        e = sod[(flux, limiter)]
        ax_sod.loglog(N_LIST, e, marker=marker, color=color, mfc="white", ls=ls, label=label)
        ends[ax_sod].append((e[-1], f"{observed_order(N_LIST, e):.2f}", color))
        ew = wave_errors(flux, limiter)
        print(f"wave {flux:8s} {limiter:9s} order = {observed_order(N_LIST, ew):.2f}")
        ax_wave.loglog(N_LIST, ew, marker=marker, color=color, mfc="white", ls=ls, label=label)
        ends[ax_wave].append((ew[-1], f"{observed_order(N_LIST, ew):.2f}", color))

    add_reference_slopes(ax_sod, (0.5, 1.0), 60, 8e-4)
    add_reference_slopes(ax_wave, (1.0, 2.0), 60, 3e-5)
    for ax, title in ((ax_sod, "a) Sod shock tube (discontinuous), $t$ = 0.25"),
                      (ax_wave, "b) Smooth density wave, periodic, $t$ = 1")):
        ax.set_xlabel(hs.axis_label("Number of cells", "N"))
        ax.set_ylabel(r"$L_1$ error in density $\rho$")
        ax.set_title(title, loc="left", fontsize=hs.current().font_pt)
        ax.set_xlim(40, 4200)
        label_line_ends(ax, ends[ax])
    hs.title(fig, "Grid convergence; numbers at line ends: observed order "
                  "(least-squares fit, N = 50-1600)")
    handles, labels = ax_sod.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False,
               columnspacing=1.6, handletextpad=0.4)
    out = ROOT / "figures" / "convergence.png"
    hs.save(fig, out)


if __name__ == "__main__":
    main()
