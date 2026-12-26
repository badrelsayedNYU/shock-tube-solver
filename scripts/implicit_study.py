"""Backward Euler against SSP-RK2 on Sod: largest stable CFL, accuracy, shock width, run time.

Both use the same spatial scheme (HLLC, MUSCL van Leer, N = 400), so only the time integration
differs. Writes results/implicit_sod_N400.{md,csv}, results/implicit_all_cases.md,
figures/implicit_sod_profiles.png and figures/implicit_cost_error.png.
Usage: python scripts/implicit_study.py [--figures-only]   (about 1.5 min on one core)
"""

import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one core, like the other timings

import matplotlib.pyplot as plt
import numpy as np

import house_style as hs
from legend_check import finalize
from shocktube.analysis import l1_error, sod_resolution, sod_wave_positions
from shocktube.cases import CASES
from shocktube.exact import exact_solution, star_state
from shocktube.solver import PositivityError, cfl_time_step, solve

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results" / "implicit_sod_N400.csv"
SOD = CASES["sod"]
N = 400
SCHEME = dict(N=N, flux="hllc", limiter="vanleer")
TV_LIMIT = 1.05   # "stable": the run completes and the total variation of rho stays within 5% of exact
EXPLICIT_CFL = (0.25, 0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5)
IMPLICIT_CFL = (0.5, 1, 2, 5, 10, 20, 50, np.inf)   # inf: one step to t_end


def variation(res):
    """Total variation of rho relative to the exact solution's (rho falls monotonically on Sod)."""
    return np.abs(np.diff(res.W[0])).sum() / (SOD.WL[0] - SOD.WR[0])


def widths(res):
    """Cells across shock and contact, or None where the wave has spread past the window that
    sod_resolution counts in, so that it can no longer be told apart from its neighbour."""
    pos = sod_wave_positions(SOD, res.t)
    mid = 0.5 * (pos["contact"] + pos["shock"])
    p_star, _ = star_state(SOD.WL, SOD.WR, SOD.gamma)
    rho_L, rho_R = exact_solution(pos["contact"] + np.array([-1e-9, 1e-9]), res.t,
                                  SOD.WL, SOD.WR, SOD.x0, SOD.gamma)[0]

    def reached(q, q_a, q_b, x_a, x_b):
        """q is within 5% of the jump of its exact plateau values q_a at x_a and q_b at x_b."""
        s = (np.interp([x_a, x_b], res.x, q) - q_a) / (q_b - q_a)
        return abs(s[0]) <= 0.05 and abs(s[1] - 1.0) <= 0.05

    n = sod_resolution(res, SOD)
    shock_ok = reached(res.W[2], p_star, SOD.WR[2], mid, 1.0)
    contact_ok = reached(res.W[0], rho_L, rho_R, pos["tail"], mid)
    return n["shock"] if shock_ok else None, n["contact"] if contact_ok else None


def run(integrator, cfl):
    row = dict(integrator=integrator, cfl=cfl, stable=False)
    kw = dict(SCHEME, time_integrator=integrator, cfl=cfl if np.isfinite(cfl) else 1e9)
    times = []
    for _ in range(7 if integrator == "ssprk2" else 3):
        t0 = time.perf_counter()
        try:
            res = solve(SOD, **kw)
        except PositivityError:
            return row
        times.append(time.perf_counter() - t0)
    if not np.isfinite(cfl):
        row["cfl"] = SOD.t_end / cfl_time_step(res.U0, res.dx, 1.0)
    shock, contact = widths(res)
    row.update(stable=bool(variation(res) <= TV_LIMIT), steps=res.n_steps,
               newton_per_step=res.n_newton / res.n_steps, l1=l1_error(res, SOD),
               tv=variation(res), runtime_ms=1e3 * float(np.median(times)),
               shock_cells=shock, contact_cells=contact)
    return row


KEYS = ("integrator", "cfl", "stable", "steps", "newton_per_step", "l1", "tv", "runtime_ms",
        "shock_cells", "contact_cells")


def sweep():
    rows = [run("ssprk2", c) for c in EXPLICIT_CFL] + [run("backward-euler", c) for c in IMPLICIT_CFL]
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(KEYS)
        for r in rows:
            w.writerow("" if r.get(k) is None else f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]
                       for k in KEYS)


def load():
    with open(CSV) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["stable"] = r["stable"] == "True"
        for k in KEYS[3:] + ("cfl",):
            r[k] = float(r[k]) if r[k] else None
    return rows


def write_table(rows):
    limit = max(r["cfl"] for r in rows if r["integrator"] == "ssprk2" and r["stable"])
    lines = [f"Sod, HLLC + van Leer, N = {N}, t = {SOD.t_end}. Runtime: median of repeated runs on one CPU "
             "core. Widths: cells inside the 5-95% band of the jump (shock in p, contact in rho); "
             "'merged' means the wave has spread into its neighbour or the boundary.",
             "",
             f"Largest stable CFL for SSP-RK2: {limit:g} (tested in steps of 0.05 near the limit; stable = "
             "the run completes and the total variation of density stays within 5% of the exact value). "
             "Backward Euler: no limit found, up to one step for the whole run.",
             "",
             "| Time integration | CFL | Steps | Newton iterations per step | L1 error (rho) | Runtime (ms) "
             "| Cells across shock | Cells across contact | Total variation / exact |",
             "|---|---|---|---|---|---|---|---|---|"]
    names = {"ssprk2": "SSP-RK2", "backward-euler": "Backward Euler"}
    for r in rows:
        name = names[r["integrator"]]
        if r["steps"] is None:
            lines.append(f"| {name} | {r['cfl']:g} | fails (negative pressure) | | | | | | |")
            continue
        newton = f"{r['newton_per_step']:.1f}" if r["integrator"] != "ssprk2" else "-"
        w = [f"{r[k]:.0f}" if r[k] is not None else "merged" for k in ("shock_cells", "contact_cells")]
        note = "" if r["stable"] else " (oscillates)"
        lines.append(f"| {name} | {r['cfl']:.4g}{note} | {r['steps']:.0f} | {newton} | {r['l1']:.2e} "
                     f"| {r['runtime_ms']:.0f} | {w[0]} | {w[1]} | {r['tv']:.3f} |")
    CSV.with_suffix(".md").write_text("\n".join(lines) + "\n")


def all_cases():
    """Backward Euler on the four test cases: does every step size complete?"""
    lines = [f"Backward Euler, HLLC + van Leer, N = {N}. Steps / Newton iterations in total / L1 error (rho).",
             "", "| Case | CFL 1 | CFL 10 | CFL 100 | One step |", "|---|---|---|---|---|"]
    for case in CASES.values():
        cells = []
        for cfl in (1, 10, 100, 1e9):
            res = solve(case, time_integrator="backward-euler", cfl=cfl, **SCHEME)
            cells.append(f"{res.n_steps} / {res.n_newton} / {l1_error(res, case):.2e}")
        lines.append(f"| {case.description} | " + " | ".join(cells) + " |")
    (ROOT / "results" / "implicit_all_cases.md").write_text("\n".join(lines) + "\n")


# Backward Euler is the result: indigo, darker and more solid as the CFL number grows.
BE = hs.TOL_MUTED["indigo"]


def fig_profiles():
    """Backward Euler stays smooth at CFL 20 but smears every wave."""
    x = np.linspace(0, 1, 4001)
    exact = exact_solution(x, SOD.t_end, SOD.WL, SOD.WR, SOD.x0, SOD.gamma)
    fig, axes = plt.subplots(1, 2, figsize=hs.figsize("web", 0.5), width_ratios=(1.25, 1))
    lw = hs.current().line_scale
    runs = [("ssprk2", 0.5, dict(color="#A0A0A0", lw=2.6 * lw)),
            ("backward-euler", 5, dict(color=BE, lw=1.0 * lw, ls="--")),
            ("backward-euler", 20, dict(color=BE, lw=1.4 * lw))]
    for ax, var in zip(axes, (0, 2)):
        for integrator, cfl, style in runs:
            res = solve(SOD, time_integrator=integrator, cfl=cfl, **SCHEME)
            ax.plot(res.x, res.W[var], **style)
        ax.plot(x, exact[var], color=hs.REFERENCE, lw=0.7 * lw)
        ax.set_xlabel(hs.axis_label("Position", "x"))
    axes[0].set(xlim=(0, 1), ylim=(0.08, 1.05), ylabel=hs.axis_label("Density", r"\rho"))
    axes[1].set(xlim=(0.8, 1), ylim=(0.08, 0.34), ylabel=hs.axis_label("Pressure", "p"),
                xticks=(0.8, 0.85, 0.9, 0.95, 1.0))
    axes[0].set_title("a) Whole tube", loc="left")
    axes[1].set_title("b) Shock", loc="left")

    def tag(ax, text, xy, xytext, color):
        """Name a curve next to it, with a thin leader to the point xy."""
        ax.annotate(text, xy, xytext, color=color, va="center",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=1, shrinkB=0))

    a, b = axes
    tag(a, "Backward Euler, CFL 20", (0.30, 0.806), (0.40, 0.95), BE)
    tag(a, "Exact", (0.62, 0.426), (0.66, 0.56), hs.REFERENCE)
    tag(b, "SSP-RK2, CFL 0.5", (0.9385, 0.2), (0.835, 0.17), hs.GREY)
    b.text(0.876, 0.265, "CFL 5", color=BE)
    b.text(0.966, 0.204, "CFL 20", color=BE)
    return fig


def fig_cost_error(rows):
    """By the CFL number where backward Euler gets as cheap as SSP-RK2, its error is far larger."""
    ex = [r for r in rows if r["integrator"] == "ssprk2" and r["stable"]]
    im = [r for r in rows if r["integrator"] == "backward-euler"]
    fig, axes = plt.subplots(1, 2, figsize=hs.figsize("web", 0.5), sharex=True)
    for ax, key, label in zip(axes, ("l1", "runtime_ms"),
                              (r"$L_1$ error in density $\rho$", "Run time, ms")):
        ax.loglog([r["cfl"] for r in ex], [r[key] for r in ex], color=hs.GREY, marker="s", mfc="white")
        ax.loglog([r["cfl"] for r in im], [r[key] for r in im], color=BE, marker="o", mfc="white")
        ax.set(xlabel="CFL number", ylabel=label, xlim=(0.18, 200))
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.axvline(ex[-1]["cfl"], color=hs.GREY, ls=":", lw=0.9, zorder=1)
    axes[0].set_title("a) Error", loc="left")
    axes[1].set_title("b) Cost", loc="left")
    axes[0].text(0.9, 1.45e-3, "SSP-RK2", color=hs.GREY, ha="right", va="top")
    axes[0].text(1.25, 2.4e-3, "SSP-RK2 oscillates\nabove CFL 1", color=hs.GREY, va="top")
    axes[0].text(9, 1.6e-2, "Backward Euler", color=BE)
    axes[1].text(0.9, 90, "SSP-RK2", color=hs.GREY, ha="right", va="top")
    axes[1].text(3.5, 1700, "Backward Euler", color=BE)
    axes[0].set_ylim(9e-4, 0.13)
    axes[1].set_ylim(50, 9000)
    return fig


def main():
    if "--figures-only" not in sys.argv:
        sweep()
        all_cases()
    rows = load()
    write_table(rows)
    hs.use("web")

    fig = fig_profiles()
    finalize(fig)
    hs.save(fig, ROOT / "figures" / "implicit_sod_profiles")

    fig = fig_cost_error(rows)
    finalize(fig)
    hs.save(fig, ROOT / "figures" / "implicit_cost_error")


if __name__ == "__main__":
    main()
