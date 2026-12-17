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
                                        ("mach", b.mach_field(r)), ("res", r.residuals))})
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
    """Mach-number field at M = 4 with sonic line, Billig shock and the cylinder. Returns the mappable.

    Colormap: turbo. With a Mach 4 free stream the house sonic-split map leaves the shock layer in
    one pale band, so this figure uses turbo, which spreads 0 to 4 over many distinct hues. The sonic
    line is white on a black casing because turbo itself is cyan near M = 1.
    """
    import house_style as hs

    s = hs.current().line_scale
    xc, yc, mach = c["xc_M4"], c["yc_M4"], c["mach_M4"]
    from matplotlib.colors import Normalize
    cmap, norm = hs.cmap("turbo"), Normalize(0.0, 4.04)
    # Upstream of the outer (inflow) boundary the flow is the undisturbed free stream, so the axes
    # background takes the free-stream colour instead of leaving blank corners outside the grid arc.
    ax.set_facecolor(cmap(norm(4.0)))
    m = ax.pcolormesh(xc, yc, mach, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
    # Sonic line traced on a 4x bilinear refinement of the cell-centre grid with a half-cell smoothing,
    # so it is smooth rather than following each cell edge (shifts it by well under one cell); the
    # plotted field itself is the raw cell data.
    from scipy.ndimage import gaussian_filter, zoom
    mf = gaussian_filter(zoom(mach, 4, order=1), 2.0, mode="nearest")
    xf, yf = zoom(xc, 4, order=1), zoom(yc, 4, order=1)
    cs = ax.contour(xf, yf, mf, levels=[1.0], colors=hs.KEY_LINE_TURBO, linewidths=1.2 * s)
    cs.set_path_effects(hs.key_line(1.2 * s))
    yy = np.linspace(-3, 3, 200)
    ax.plot(b.billig_shock_shape(4.0, yy), yy, color="black", ls=(0, (4, 2)), lw=1.2 * s,
            label="Billig (1967) shock shape", path_effects=hs.halo(2.8 * s, "white"))
    th = np.linspace(-np.pi / 2, np.pi / 2, 200)
    ax.fill(-np.cos(th), np.sin(th), color="#BDBDBD", ec="black", lw=0.8 * s)
    j = np.argmin(np.abs(mach[:, :] - 1.0) + 10 * (np.abs(yc - 1.2) > 0.08) + 10 * (xc > -0.6))
    xs, ys = xc.flat[j], yc.flat[j]
    ax.annotate("$M$ = 1", xy=(xs, ys), xytext=(-3.05, 2.05), ha="left", va="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=1.4 * s),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8 * s,
                                shrinkA=2, shrinkB=1, mutation_scale=8 * s))
    ax.set_aspect("equal")
    ax.set_xlim(-3.2, 0.0)
    ax.set_ylim(-3.2, 3.2)
    ax.grid(False)
    ax.set_xlabel("$x/R$")
    ax.set_ylabel("$y/R$")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, facecolor="white", edgecolor="0.3", borderaxespad=0.4)
    return m


def mach_colorbar(fig, m, ax, **kw):
    import house_style as hs

    cb = fig.colorbar(m, ax=ax, ticks=np.arange(0, 4.5, 1.0), **kw)
    cb.set_label("Mach number $M$")
    cb.ax.tick_params(direction="out", which="both")
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.6 * hs.current().line_scale)
    return cb


def blunt_mach_figure(c, preset, out):
    import house_style as hs

    if preset.startswith("linkedin"):
        fig = plt.figure(figsize=hs.figsize(preset))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[1.0, 1.0])
        ax = fig.add_subplot(gs[:, 0])
        m = draw_mach_field(ax, c)
        ax.get_legend().remove()
        ax.plot([], [], color="black", ls=(0, (4, 2)), label="Billig (1967)")
        mach_colorbar(fig, m, ax, location="bottom", fraction=0.05, pad=0.02, aspect=18)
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
        mach_colorbar(fig, m, ax, fraction=0.08, pad=0.03, aspect=30)
        hs.title(ax, "Mach number field, $M_\\infty$ = 4")
    hs.save(fig, out, preset)


if __name__ == "__main__":
    main()
