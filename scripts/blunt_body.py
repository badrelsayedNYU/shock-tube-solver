"""Supersonic flow over a cylinder: Mach sweep, grid study and figures for the 2D blunt-body extension.

    python scripts/blunt_body.py            # full run: grid study at M = 3 and Mach sweep (~25 min)
    python scripts/blunt_body.py --quick    # coarse grid only (~3 min)
    python scripts/blunt_body.py --figures-only   # redraw figures from the cached sweep

Writes results/blunt_body.md and figures/blunt_*.png.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shocktube import blunt2d as b

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
CACHE = RES / "cache" / "blunt_sweep.npz"   # git-ignored; lets figures be redrawn without the 25 min run


def run(M, Ni, Nj, flux="hll"):
    grid = b.make_grid(Ni, Nj, b.outer_radius(M), 1.03 ** (64 / Ni))
    t0 = time.perf_counter()
    r = b.solve(M, grid=grid, flux=flux, max_iters=9000, first_order_iters=1500, tol=1e-4)
    return r, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw figures from results/cache/blunt_sweep.npz")
    args = ap.parse_args()
    if args.figures_only:
        make_figures()
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    lines = ["# Supersonic flow over a circular cylinder", ""]

    # ---- grid study at M = 3
    grids = [(32, 48), (64, 96)] if args.quick else [(32, 48), (64, 96), (128, 192)]
    lines += ["## Grid study, M = 3, HLL + van Leer", "",
              "| Grid (radial x angular) | Standoff Δ/R | Billig | Difference | p₀/p∞ | Pitot (exact) | Difference |",
              "|---|---|---|---|---|---|---|"]
    for Ni, Nj in grids:
        r, _ = run(3.0, Ni, Nj)
        d, p0 = b.shock_standoff(r), b.stagnation_pressure(r)
        dB, pP = b.billig_standoff(3.0), b.pitot_pressure_ratio(3.0)
        lines.append(f"| {Ni} x {Nj} | {d:.3f} | {dB:.3f} | {100 * (d / dB - 1):+.1f}% | {p0:.3f} | {pP:.3f} | {100 * (p0 / pP - 1):+.2f}% |")
        print(lines[-1], flush=True)

    # ---- Mach sweep
    Ni, Nj = (64, 96) if args.quick else (96, 144)
    lines += ["", f"## Mach sweep, {Ni} x {Nj} grid, HLL + van Leer", "",
              "| M∞ | Standoff Δ/R | Billig | Difference | p₀/p∞ | Pitot (exact) | Difference | Iterations | Time (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
    sweep, keep = [], {}
    for M in [2.0, 3.0, 4.0, 6.0, 8.0]:
        r, sec = run(M, Ni, Nj)
        d, p0 = b.shock_standoff(r), b.stagnation_pressure(r)
        sweep.append((M, d))
        keep[M] = r
        lines.append(f"| {M:g} | {d:.3f} | {b.billig_standoff(M):.3f} | {100 * (d / b.billig_standoff(M) - 1):+.1f}% | "
                     f"{p0:.2f} | {b.pitot_pressure_ratio(M):.2f} | {100 * (p0 / b.pitot_pressure_ratio(M) - 1):+.2f}% | "
                     f"{r.iterations} | {sec:.0f} |")
        print(lines[-1], flush=True)
    (RES / "blunt_body.md").write_text("\n".join(lines) + "\n")

    np.savez_compressed(CACHE, Ni=Ni, Nj=Nj, sweep=np.array(sweep),
                        **{f"{k}_M{M:g}": v for M, r in keep.items()
                           for k, v in (("xc", r.grid.xc), ("yc", r.grid.yc),
                                        ("mach", b.mach_field(r)), ("u", r.W[1]), ("v", r.W[2]),
                                        ("res", r.residuals))})
    make_figures()


def make_figures():
    """Draw figures/blunt_*.png from the cached Mach sweep (no re-run needed)."""
    import house_style as hs

    c = np.load(CACHE)
    Ni, Nj, sweep = int(c["Ni"]), int(c["Nj"]), c["sweep"]
    Ms_run = sweep[:, 0]
    hs.use("web")
    blunt_mach_figure(c, "web", FIG / "blunt_mach_M4")
    hs.use("linkedin")
    blunt_mach_figure(c, "linkedin", FIG / "social" / "linkedin_blunt_mach_M4")
    hs.use("web")

    fig, ax = plt.subplots(figsize=hs.figsize("web", 0.62, width=5.0))
    Ms = np.linspace(1.8, 9, 200)
    ax.plot(Ms, b.billig_standoff(Ms), color=hs.REFERENCE, label="Billig (1967) correlation")
    ax.plot(sweep[:, 0], sweep[:, 1], "o", color=hs.OKABE_ITO["blue"], mfc="white", mew=1.4, ms=6,
            label=f"This solver, {Ni} $\\times$ {Nj} cells")
    ax.set_xlabel(hs.axis_label("Free-stream Mach number", r"M_\infty"))
    ax.set_ylabel(hs.axis_label("Shock standoff", r"\Delta / R"))
    ax.legend(loc="upper right")
    hs.title(ax, "Bow-shock standoff on a circular cylinder")
    hs.save(fig, FIG / "blunt_standoff")

    fig, ax = plt.subplots(figsize=hs.figsize("web", 0.55, width=6.0))
    colors = [hs.OKABE_ITO[k] for k in ("blue", "vermillion", "green", "purple", "orange")]
    for M, col in zip(Ms_run, colors):      # solid lines: dashes break up on noisy residuals
        res = c[f"res_M{M:g}"]
        ax.semilogy(np.arange(1, res.size + 1), res, color=col, lw=0.9, label=f"$M_\\infty$ = {M:g}")
    ax.axvline(1500, color=hs.GREY, lw=0.8, ls=":")
    ax.text(1600, 1, "second order on", color=hs.GREY, va="top")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Density residual (relative to first)")
    ax.legend(ncol=3, loc="upper right")
    hs.title(ax, "Convergence history, HLL + van Leer")
    hs.save(fig, FIG / "blunt_residuals")


def draw_mach_field(ax, c):
    """Mach-number field at M = 4 with streamlines, M = 1 line, Billig shock and the cylinder. Returns the mappable."""
    import flow_field as ff
    import house_style as hs

    s = hs.current().line_scale
    # the last cell centres sit just upstream of the outflow plane x = 0, so stop the axes there
    m = ff.draw(ax, c["xc_M4"], c["yc_M4"], c["mach_M4"], c["u_M4"], c["v_M4"], 1.0,
                ff.seeds(-3.18, (0.05, 0.25, 0.5, 0.8, 1.15, 1.55, 2.0, 2.5)), (-3.2, -0.03), (-3.2, 3.2))
    yy = np.linspace(-3, 3, 200)
    ax.plot(b.billig_shock_shape(4.0, yy), yy, color="black", ls=(0, (4, 2)), lw=1.2 * s,
            label="Billig (1967) shock shape", zorder=3)
    ff.label(ax, m, "$\\mathbf{M = 1}$", (-2.6, 2.25), 4.0, point=(-1.15, 1.27), color="black")
    ax.set_xlabel("$x/R$")
    ax.set_ylabel("$y/R$")
    ax.legend(loc="lower left", framealpha=0.0, borderaxespad=0.4)
    return m


def blunt_mach_figure(c, preset, out):
    import flow_field as ff
    import house_style as hs

    if preset.startswith("linkedin"):
        fig = plt.figure(figsize=hs.figsize(preset))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[1.0, 1.0])
        ax = fig.add_subplot(gs[:, 0])
        m = draw_mach_field(ax, c)
        ax.get_legend().remove()
        ax.plot([], [], color="black", ls=(0, (4, 2)), label="Billig (1967)")
        ff.colorbar(fig, m, ax, location="bottom", fraction=0.05, pad=0.02, aspect=18)
        a2 = fig.add_subplot(gs[0, 1])
        sweep = c["sweep"]
        Ms = np.linspace(1.8, 9, 200)
        a2.plot(Ms, b.billig_standoff(Ms), color=hs.REFERENCE, label="Billig (1967)")
        a2.plot(sweep[:, 0], sweep[:, 1], "o", color=hs.OKABE_ITO["vermillion"], mfc="white",
                mew=2.2, ms=9, label="This solver")
        a2.set_xlabel("Free-stream Mach $M_\\infty$")
        a2.set_ylabel("Standoff $\\Delta/R$")
        a2.set_xticks([2, 4, 6, 8])
        a2.legend(loc="upper right", handlelength=1.2)
        a2.set_title("Bow-shock standoff", fontsize=hs.current().font_pt)
        a3 = fig.add_subplot(gs[1, 1])
        a3.axis("off")
        a3.text(0.02, 0.95, "Finite-volume Euler solver\nHLL flux + MUSCL (van Leer)\n"
                f"{int(c['Ni'])} $\\times$ {int(c['Nj'])} cells\n\n"
                "Dashed line: Billig (1967)\nshock-shape correlation",
                transform=a3.transAxes, va="top", ha="left", linespacing=1.35,
                fontsize=hs.current().font_pt - 1)
        fig.suptitle("Mach 4 flow over a cylinder:\n2D Euler solver vs. Billig correlation")
        fig.text(0.99, 0.003, "github.com/badrelsayedNYU/shock-tube-solver", ha="right",
                 va="bottom", color=hs.GREY, fontsize=hs.current().font_pt - 4)
    else:
        fig, ax = plt.subplots(figsize=hs.figsize(preset, 1.4, width=4.4))
        m = draw_mach_field(ax, c)
        ff.colorbar(fig, m, ax, fraction=0.08, pad=0.03, aspect=30)
        hs.title(ax, "Mach number field, $M_\\infty$ = 4")
    hs.save(fig, out, preset)


if __name__ == "__main__":
    main()
