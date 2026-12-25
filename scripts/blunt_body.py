"""Supersonic flow over a cylinder: Mach sweep, grid study and figures for the 2D blunt-body extension.

    python scripts/blunt_body.py            # full run: grid study at M = 3 and Mach sweep
    python scripts/blunt_body.py --quick    # coarse grid only
    python scripts/blunt_body.py --figures-only   # redraw figures from the cached sweep
    python scripts/blunt_body.py --jobs 6   # number of runs in parallel (default 6)

Every run marches to the residual target (MAX_ITERS is only a safety cap). Writes
results/blunt_body.md, the raw values in results/blunt_grid_study.csv and results/blunt_sweep.csv,
and figures/blunt_*.png.
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shocktube import blunt2d as b

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
CACHE = RES / "cache" / "blunt_sweep.npz"   # git-ignored; lets figures be redrawn without the 25 min run


MAX_ITERS = 15000
MONITOR = 50  # the standoff is recorded this often, for the convergence figure
WINDOW = 10   # monitor points (500 iterations apart) for the iterative spread of the standoff


def run(M, Ni, Nj, flux="hll"):
    grid = b.make_grid(Ni, Nj, b.outer_radius(M), 1.03 ** (64 / Ni))
    t0 = time.perf_counter()
    r = b.solve(M, grid=grid, flux=flux, max_iters=MAX_ITERS, first_order_iters=1500, tol=1e-4, monitor_every=MONITOR)
    return r, time.perf_counter() - t0


def _run(case):
    return run(*case)


def spread(r):
    """max - min of the standoff over the last WINDOW monitor points (iterative uncertainty), for
    runs that stopped at the cap; NaN for runs that reached the residual target."""
    h = [d for it, d in r.history if it % 500 == 0][-WINDOW:]
    return float(np.ptp(h)) if not r.converged and len(h) == WINDOW else float("nan")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw figures from results/cache/blunt_sweep.npz")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    if args.figures_only:
        make_figures()
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    lines = ["# Supersonic flow over a circular cylinder", ""]

    grids = [(32, 48), (64, 96)] if args.quick else [(32, 48), (64, 96), (128, 192)]
    Ni, Nj = (64, 96) if args.quick else (96, 144)
    machs = [2.0, 3.0, 4.0, 6.0, 8.0]
    cases = [(3.0, gi, gj) for gi, gj in grids] + [(M, Ni, Nj) for M in machs]
    with Pool(min(args.jobs, len(cases))) as pool:      # largest runs first
        order = sorted(range(len(cases)), key=lambda k: -cases[k][1] * cases[k][2])
        done = dict(zip(order, pool.map(_run, [cases[k] for k in order])))
    results = [done[k] for k in range(len(cases))]

    # ---- grid study at M = 3
    lines += ["## Grid study, M = 3, HLL + van Leer", "",
              "| Grid (radial x angular) | Standoff Δ/R | Billig | Difference | p₀/p∞ | Pitot (exact) | Difference | Iterations | Final residual | Standoff spread, last 5000 it. |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    raw = []
    for (_, gi, gj), (r, sec) in zip(cases[:len(grids)], results[:len(grids)]):
        d, p0 = b.shock_standoff(r), b.stagnation_pressure(r)
        dB, pP = b.billig_standoff(3.0), b.pitot_pressure_ratio(3.0)
        lines.append(f"| {gi} x {gj} | {d:.3f} | {dB:.3f} | {100 * (d / dB - 1):+.1f}% | {p0:.3f} | {pP:.3f} | "
                     f"{100 * (p0 / pP - 1):+.2f}% | {r.iterations} | {r.residuals[-1]:.1e} | {spread(r):.1e} |")
        raw.append(dict(M=3.0, Ni=gi, Nj=gj, standoff=f"{d:.6f}", p0=f"{p0:.6f}", iterations=r.iterations,
                        converged=r.converged, residual=f"{r.residuals[-1]:.3e}", spread=f"{spread(r):.2e}",
                        seconds=f"{sec:.0f}"))
    write_csv(RES / "blunt_grid_study.csv", raw)

    # ---- Mach sweep
    lines += ["", f"## Mach sweep, {Ni} x {Nj} grid, HLL + van Leer", "",
              "| M∞ | Standoff Δ/R | Billig | Difference | p₀/p∞ | Pitot (exact) | Difference | Iterations | Final residual | Standoff spread, last 5000 it. | Time (s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    sweep, keep, raw = [], {}, []
    for M, (r, sec) in zip(machs, results[len(grids):]):
        d, p0 = b.shock_standoff(r), b.stagnation_pressure(r)
        sweep.append((M, d))
        keep[M] = r
        lines.append(f"| {M:g} | {d:.3f} | {b.billig_standoff(M):.3f} | {100 * (d / b.billig_standoff(M) - 1):+.1f}% | "
                     f"{p0:.2f} | {b.pitot_pressure_ratio(M):.2f} | {100 * (p0 / b.pitot_pressure_ratio(M) - 1):+.2f}% | "
                     f"{r.iterations} | {r.residuals[-1]:.1e} | {spread(r):.1e} | {sec:.0f} |")
        raw.append(dict(M=M, Ni=Ni, Nj=Nj, r_outer=f"{b.outer_radius(M):.4f}", standoff=f"{d:.6f}",
                        p0=f"{p0:.6f}", iterations=r.iterations, converged=r.converged,
                        residual=f"{r.residuals[-1]:.3e}", spread=f"{spread(r):.2e}", seconds=f"{sec:.0f}"))
    write_csv(RES / "blunt_sweep.csv", raw)
    lines += ["", f"Residual target: density residual 1e-4 of its first value; a run that shows "
              f"{MAX_ITERS} iterations stopped at the cap. Where the residual stalls (a limit cycle of the van "
              f"Leer limiter), the last column bounds how much the standoff still moves. Times are wall-clock "
              f"with {min(args.jobs, len(cases))} runs in parallel."]
    print("\n".join(lines), flush=True)
    (RES / "blunt_body.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    np.savez_compressed(CACHE, Ni=Ni, Nj=Nj, sweep=np.array(sweep),
                        **{f"{k}_M{M:g}": v for M, r in keep.items()
                           for k, v in (("xc", r.grid.xc), ("yc", r.grid.yc),
                                        ("mach", b.mach_field(r)), ("u", r.W[1]), ("v", r.W[2]),
                                        ("res", r.residuals), ("hist", np.array(r.history)))})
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

    # standoff against Billig (top) and the difference in percent (bottom)
    import json

    from gci import gci

    indigo, teal, wine = (hs.TOL_MUTED[k] for k in ("indigo", "teal", "wine"))
    pct = lambda M, d: 100 * (np.asarray(d) / b.billig_standoff(np.asarray(M)) - 1)
    fig, (ax, a2) = plt.subplots(2, 1, sharex=True, height_ratios=[1.65, 1], layout="constrained",
                                 figsize=hs.figsize("web", 0.92, width=5.0))
    Ms = np.linspace(1.8, 9, 200)
    ax.plot(Ms, b.billig_standoff(Ms), color=hs.REFERENCE, label="Billig (1967) empirical correlation")
    for a in (ax, a2):
        a.plot(sweep[:, 0], sweep[:, 1] if a is ax else pct(sweep[:, 0], sweep[:, 1]), "o", color=indigo,
               mfc="white", mew=1.4, ms=6, zorder=3, label=f"blunt2d Euler, {Ni} $\\times$ {Nj} cells")
    # second code path: ns2d in Euler mode, from scripts/standoff_check.py (drawn when its cache is there)
    ns = sorted((json.loads(f.read_text()) for f in CACHE.parent.glob("standoff_ns2d_M*.json")),
                key=lambda r: r["M"])
    if ns:
        assert all(r["cells"] == 160 * 256 for r in ns), "legend names the 160 x 256 grid"
        nM, nd = [r["M"] for r in ns], [r["pressure"] for r in ns]
        for a in (ax, a2):
            a.plot(nM, nd if a is ax else pct(nM, nd), "s", color=wine, mfc="none", mew=1.4, ms=9,
                   label="ns2d in Euler mode, full O-grid (160 $\\times$ 256)")
    ax.set_ylabel(hs.axis_label("Shock standoff", r"\Delta / R"))
    ax.legend(loc="upper right")
    # fine grid of the M = 3 grid study with its GCI band (Celik 2008), drawn just right of M = 3
    with open(RES / "blunt_grid_study.csv") as f:
        rows = list(csv.DictReader(f))
    if len(rows) == 3:
        phi = [float(r["standoff"]) for r in rows]
        g = gci(phi, [int(r["Ni"]) * int(r["Nj"]) for r in rows])
        band = 100 * g["gci"] * phi[-1] / b.billig_standoff(3.0)
        h = a2.errorbar(3.15, pct(3.0, phi[-1]), yerr=band, fmt="D", color=teal, ms=6, capsize=3,
                        label=f"{rows[-1]['Ni']} $\\times$ {rows[-1]['Nj']} grid with GCI band\n($M_\\infty$ = 3, shifted right for clarity)")
        a2.legend(handles=[h], loc="upper right", fontsize="small")
    a2.axhline(0, color="black", lw=0.8)
    a2.set_xlabel(hs.axis_label("Free-stream Mach number", r"M_\infty"))
    a2.set_ylabel("vs. Billig (%)")
    hs.title(ax, "Inviscid bow-shock standoff on a circular cylinder, $\\gamma$ = 1.4")
    hs.save(fig, FIG / "blunt_standoff")

    # Convergence evidence in two parts: the residual history, and the quantity the study reports
    # (the shock standoff) against iteration, with how much it still moves at the end.
    fig, (ax, ax2) = plt.subplots(2, 1, sharex=True, figsize=hs.figsize("web", 1.12, width=6.0),
                                  height_ratios=[1.25, 1])
    colors = [hs.TOL_MUTED[k] for k in ("indigo", "teal", "wine", "green", "olive")]
    # The cases that do not converge settle into a fast limit cycle. The raw history is drawn as usual
    # (over 15,000 iterations the cycle fills in as a band); the inset shows the cycle over a short window.
    Z0, ZN = 12000, 150
    inset = ax.inset_axes([0.47, 0.53, 0.5, 0.23])
    for M, col in zip(Ms_run, colors):      # solid lines: dashes break up on noisy residuals
        res = c[f"res_M{M:g}"]
        it = np.arange(1, res.size + 1)
        ax.semilogy(it, res, color=col, lw=0.6, label=f"$M_\\infty$ = {M:g}")
        if res.size > Z0 + ZN:
            inset.semilogy(it[Z0:Z0 + ZN], res[Z0:Z0 + ZN], color=col, lw=0.9)
        if f"hist_M{M:g}" in c:
            hi, d = c[f"hist_M{M:g}"].T
            capped = res.size >= MAX_ITERS
            tail = d[hi > hi[-1] - 5000]
            ref = tail.mean() if capped else d[-1]
            dev = 100 * np.abs(d / ref - 1)
            ax2.semilogy(hi[dev > 0], dev[dev > 0], color=col, lw=1.0)
            if capped:      # how much the standoff still moves, written next to its curve
                sw = 100 * np.ptp(tail) / ref
                e = int(np.floor(np.log10(sw)))
                txt = f"{sw:.1g}%" if e >= -4 else f"{sw / 10 ** e:.0f} × $10^{{{e}}}$%"
                ax2.text(14900, dev[hi > 12000].max() * 6,
                         f"$M_\\infty$ = {M:g}: still moves by {txt}", color=col, ha="right",
                         va="bottom", fontsize="small")
    inset.set_title(f"The limit cycle, iterations {Z0:,} to {Z0 + ZN:,}", fontsize="small")
    inset.tick_params(labelsize="x-small")
    inset.set_xlim(Z0, Z0 + ZN)
    for a in (ax, ax2):
        a.axvline(1500, color=hs.GREY, lw=0.8, ls=":")
    ax.text(1600, 3, "second order on", color=hs.GREY, va="top")
    ax.set_ylim(top=20)
    ax.set_ylabel("Density residual (relative to first)")
    leg = ax.legend(ncol=5, loc="upper right")
    for h in leg.get_lines():
        h.set_linewidth(1.6)
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Standoff, distance from\nits final value (%)")
    ax2.text(1750, 2e-5, "$M_\\infty$ = 4 and 6 stop early:\nresidual target reached", color=hs.GREY,
             va="top", fontsize="small")
    ax2.set_ylim(1e-10, 3e2)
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
