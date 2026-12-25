"""Laminar Mach 4 flow round a whole cylinder (Re_D = 1000): runs, grid study, Fluent cross-check, figures.

    python scripts/cylinder_ns.py --run medium     # one grid (coarse ~3.5 h, medium ~8 h, fine ~23 h on one core)
    python scripts/cylinder_ns.py --run euler      # inviscid solution on the medium grid, for comparison
    python scripts/cylinder_ns.py --figures        # tables and figures from the saved results

Each run starts from an inviscid solution on the same grid (so the bow shock is already in place),
then marches the Navier-Stokes equations to steady state. Results are saved, compressed, under
results/ns_cylinder/ so the figures can be redrawn without rerunning. The Fluent cross-check data
are in verification/fluent_cylinder_M4/.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shocktube import blunt2d as b
from shocktube import ns2d as n

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results" / "ns_cylinder"
FLUENT = ROOT / "verification" / "fluent_cylinder_M4"
M_INF, RE_D = 4.0, 1000.0

# Grid family with refinement ratio sqrt(2) in each direction (wall spacing, growth and cap scaled
# to match). Lengths in units of R.
GRIDS = {
    "coarse": dict(Ni=113, Nj=181, h1=0.00566, growth=1.0859, hmax=0.170),
    "medium": dict(Ni=160, Nj=256, h1=0.00400, growth=1.0600, hmax=0.120),
    "fine": dict(Ni=226, Nj=362, h1=0.00283, growth=1.0421, hmax=0.085),
}
MAX_ITERS = {"coarse": 200000, "medium": 300000, "fine": 400000}
# Steady-state test on the quantities of interest: over the last WINDOW iterations, drag, separation
# angle and recirculation length must each vary by less than these amounts. (The near wake is slow
# to settle with explicit local time stepping, long after the forebody has converged.)
WINDOW = 10000
STEADY = dict(cd=2e-4, separation=0.2, Lr=0.005)


def run(name):
    """Run one case. Saves results/ns_cylinder/<name>_partial.npz every 2000 iterations and resumes
    from it if present, so a long run can be stopped and continued."""
    RES.mkdir(parents=True, exist_ok=True)
    key = "medium" if name == "euler" else name
    grid = n.make_full_grid(**GRIDS[key])
    partial = RES / f"{name}_partial.npz"
    t0 = time.perf_counter()
    done_before, W0, prev_res = 0, None, np.array([])
    if partial.exists() and name != "euler":
        with np.load(partial) as c:   # closed before the end-of-run unlink (Windows locks open files)
            W0, done_before, prev_res = c["W"].astype(float), int(c["iterations"]), c["residuals"].copy()
            t0 -= float(c["seconds"])
        print(f"resuming {name} from iteration {done_before}", flush=True)
    else:
        e = n.solve(n.Gas(M_INF, None), grid, max_iters=4000, tol=1e-6, first_order_iters=1500,
                    verbose=True, monitor_every=500)
        if name == "euler":
            save(e, name, time.perf_counter() - t0)
            return
        W0 = e.W

    track = {"cd": [], "separation": [], "Lr": []}
    log = open(RES / f"{name}_monitor.csv", "a")

    def checkpoint(r):
        cd = n.drag_coefficient(r)[0]
        sep, Lr = n.separation_angle(r), n.recirculation_length(r)
        rho, u, v, p = r.W
        H = (r.gas.g / (r.gas.g - 1)) * p / rho + 0.5 * (u * u + v * v)
        H_inf = 1.0 / (r.gas.g - 1) + 0.5 * M_INF**2
        it = r.iterations + done_before
        log.write(f"{it},{cd:.6f},{sep:.3f},{Lr:.4f},{n.shock_standoff(r):.4f},{H.max() / H_inf:.4f},"
                  f"{r.residuals[-1]:.3e}\n")
        log.flush()
        for k, val in (("cd", cd), ("separation", sep), ("Lr", Lr)):
            track[k].append(val)
        if r.iterations % 2000 == 0:
            r.iterations += done_before
            r.residuals = np.concatenate([prev_res, r.residuals])
            save(r, f"{name}_partial", time.perf_counter() - t0, key)
            r.iterations -= done_before
        m = WINDOW // 500
        if len(track["cd"]) > m:
            return all(np.ptp(track[k][-m:]) < STEADY[k] for k in STEADY)
        return False

    r = n.solve(n.Gas(M_INF, RE_D), grid, W0=W0, max_iters=MAX_ITERS[key] - done_before, tol=1e-7,
                verbose=True, monitor_every=500, callback=checkpoint)
    r.iterations += done_before
    r.residuals = np.concatenate([prev_res, r.residuals])
    save(r, name, time.perf_counter() - t0)
    partial.unlink(missing_ok=True)


def save(r, name, seconds, key=None):
    h = r.history
    key = key or ("medium" if name == "euler" else name)
    np.savez_compressed(RES / f"{name}.npz", W=r.W.astype(np.float32), grid=np.array(
        [GRIDS[key][k] for k in ("Ni", "Nj", "h1", "growth", "hmax")]),
        Re=np.nan if r.gas.Re_D is None else r.gas.Re_D, iterations=r.iterations,
        residuals=r.residuals.astype(np.float32), hist_it=np.array(h.get("it", [])), hist_cd=np.array(h.get("cd", [])),
        hist_standoff=np.array(h.get("standoff", [])), seconds=seconds)


def load(name):
    """Rebuild an NSResult from results/ns_cylinder/<name>.npz."""
    c = np.load(RES / f"{name}.npz")
    Ni, Nj, h1, growth, hmax = c["grid"]
    grid = n.make_full_grid(int(Ni), int(Nj), h1=h1, growth=growth, hmax=hmax)
    Re = float(c["Re"])
    gas = n.Gas(M_INF, None if np.isnan(Re) else Re)
    r = n.NSResult(grid, c["W"].astype(float), gas, int(c["iterations"]), c["residuals"], True,
                   {"it": c["hist_it"], "cd": c["hist_cd"], "standoff": c["hist_standoff"]})
    r.seconds = float(c["seconds"])
    return r


# ---------------------------------------------------------------- Fluent data

def fluent():
    """Fluent cross-check data, nondimensionalized like the solver (lengths in R, Cp, Cf, u/U)."""
    R, q, U, p_inf = 0.005, 856.246, 1189.259, 76.45
    w = np.genfromtxt(FLUENT / "fluent_wall.csv", delimiter=",", names=True)
    x, y = w["xcoordinate"] / R, w["ycoordinate"] / R
    th = np.degrees(np.arctan2(y, -x))
    o = np.argsort(th)
    # signed skin friction: positive when the wall shear points round the body from the nose
    # (towards increasing theta); t = (sin th, cos th)
    tr = np.radians(th)
    tau = w["xwallshear"] * np.sin(tr) + w["ywallshear"] * np.cos(tr)
    # Fluent's wall shear is the stress on the wall from the fluid (along the near-wall flow)
    wall = dict(theta=th[o], Cp=((w["pressure"] - p_inf) / q)[o], Cf=(tau / q)[o],
                Tw=(w["temperature"] / 220.0)[o])
    a = np.genfromtxt(FLUENT / "fluent_axis.csv", delimiter=",", names=True)
    o = np.argsort(a["xcoordinate"])
    axis = dict(x=a["xcoordinate"][o] / R, p=a["pressure"][o] / p_inf, u=a["xvelocity"][o] / U,
                M=a["machnumber"][o])
    f = np.genfromtxt(FLUENT / "fluent_field.csv", delimiter=",", names=True)
    field = dict(x=f["x"] / R, y=f["y"] / R, M=f["mach"])
    drag = {}
    for line in (FLUENT / "fluent_drag.txt").read_text().splitlines():
        if line.strip().startswith("Cd:"):
            parts = line.split()
            drag = dict(pressure=float(parts[2]), friction=float(parts[4]), total=float(parts[6]))
    return wall, axis, field, drag


def fluent_metrics(wall, axis):
    """Standoff, separation angle and recirculation length from the Fluent data, with the same
    definitions as ns2d."""
    p_mid = 0.5 * (1.0 + b.normal_shock_pressure_ratio(M_INF))
    x, p = axis["x"], axis["p"]
    up = x < -1.0
    xs, ps = x[up], p[up]
    k = np.where((ps[:-1] < p_mid) & (ps[1:] >= p_mid))[0][0]
    xsh = xs[k] + (p_mid - ps[k]) * (xs[k + 1] - xs[k]) / (ps[k + 1] - ps[k])
    standoff = -xsh - 1.0
    th, Cf = wall["theta"], wall["Cf"]
    seps = []
    for sgn in (1, -1):
        t = sgn * th
        sel = t > 0
        tt, cc = t[sel], sgn * Cf[sel]
        o = np.argsort(tt)
        tt, cc = tt[o], cc[o]
        j = np.where((cc[:-1] > 0) & (cc[1:] <= 0))[0]
        if len(j):
            i = j[0]
            seps.append(tt[i] + (tt[i + 1] - tt[i]) * cc[i] / (cc[i] - cc[i + 1]))
    dn = x > 1.0
    xd, ud = x[dn], axis["u"][dn]
    j = np.where((ud[:-1] < 0) & (ud[1:] >= 0))[0]
    Lr = xd[j[0]] - ud[j[0]] * (xd[j[0] + 1] - xd[j[0]]) / (ud[j[0] + 1] - ud[j[0]]) - 1.0 if len(j) else 0.0
    return dict(standoff=standoff, separation=float(np.mean(seps)), Lr=float(Lr))


def metrics(r):
    cd = n.drag_coefficient(r)
    return dict(standoff=n.shock_standoff(r), separation=n.separation_angle(r),
                Lr=n.recirculation_length(r), cd=cd[0], cd_p=cd[1], cd_f=cd[2],
                p0=n.stagnation_pressure(r), cells=r.grid.shape[0] * r.grid.shape[1])


# ---------------------------------------------------------------- figures

SEEDS = (0.02, 0.08, 0.16, 0.26, 0.38, 0.52, 0.68, 0.86, 1.05, 1.22)


def equal_mass_offsets(xc, yc, W, x0, ymax, n_lines):
    """Seed heights y > 0 (units of D) on the line x = x0 (units of D) that split the mass flow
    integral of rho u dy over 0..ymax into n_lines equal tubes (one seed at the middle of each)."""
    from scipy.interpolate import griddata

    y = np.linspace(0.0, ymax, 400)
    q = griddata(np.c_[xc.ravel() / 2, yc.ravel() / 2], (W[0] * W[1]).ravel(), (np.full_like(y, x0), y))
    q = np.where(np.isnan(q), M_INF, q)          # outside the grid: free stream, rho u = M_inf
    m = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(y))])
    return tuple(np.interp((np.arange(n_lines) + 0.5) / n_lines * m[-1], m, y))


def draw_mach(ax, xc, yc, M, W, separation=None, loops=True, xlim=(-1.6, 3.0), ylim=(-1.3, 1.3),
              offsets=SEEDS, bow_y=0.95, sonic_label=False):
    """Mach field on an O-grid (xc, yc in units of R, W = rho, u, v, ...), drawn in units of D.
    `separation` (deg from the nose) turns the feature labels on."""
    import flow_field as ff

    x, y = xc / 2.0, yc / 2.0
    if isinstance(offsets, str) and offsets == "mass":   # equal mass flow between neighbouring streamlines
        offsets = equal_mass_offsets(xc, yc, W, xlim[0] + 0.02, ylim[1], 10)
    m = ff.draw(ax, x, y, M, W[1], W[2], 0.5, ff.seeds(xlim[0] + 0.02, offsets), xlim, ylim, M_INF, wrap=True)
    if loops:
        ff.vortex_loops(ax, x, y, W[0], W[1], 0.5)
    ax.set_xlabel("$x/D$")
    ax.set_ylabel("$y/D$")
    if sonic_label:   # leader to the sonic line on the 50 deg ray, half-way out in the shock layer
        ray = np.argmin(np.abs(np.degrees(np.arctan2(yc[0], -xc[0])) - 50.0))
        k = np.flatnonzero(M[:, ray] > 1.0)[0]
        ff.label(ax, m, "$\\mathbf{M = 1}$", (-1.1, 0.95), M_INF, point=(x[k, ray], y[k, ray]), color="black")
    if separation is not None:
        th = np.radians(separation)
        # leader to the shock itself: the Mach-number jump on the nearest grid ray
        ray = np.argmin(np.abs(np.degrees(np.arctan2(yc[0], -xc[0])) - 50.0))
        k = np.flatnonzero(M[:, ray] > 0.75 * M_INF)[0]
        ff.label(ax, m, "Bow shock", (-1.15, bow_y), M_INF, point=(x[k, ray], y[k, ray]), color="black")
        ff.label(ax, m, "Separation", (1.28, 0.72), 2.7, point=(-0.5 * np.cos(th), 0.5 * np.sin(th)))
        ff.label(ax, m, "Recirculation", (1.28, -0.72), 2.7, point=(0.68, -0.09))
        ff.label(ax, m, "Wake", (1.6, 0.0), 0.5)
        ff.label(ax, m, "$\\mathbf{M = 1}$", (2.45, 0.27), 1.3)
    return m


def solver_field(r):
    return r.grid.xc, r.grid.yc, n.mach_field(r), r.W


def fluent_field(grid):
    """Fluent's cell data in the order of the solver grid it was run on (the medium mesh)."""
    from scipy.spatial import cKDTree

    R = 0.005
    f = np.genfromtxt(FLUENT / "fluent_field.csv", delimiter=",", names=True)
    gap, i = cKDTree(np.c_[f["x"], f["y"]] / R).query(np.c_[grid.xc.ravel(), grid.yc.ravel()])
    if len(np.unique(i)) != f.size or gap.max() > 1e-3:
        raise ValueError("fluent_field.csv is not on this grid")
    col = lambda k: f[k][i].reshape(grid.xc.shape)
    return grid.xc, grid.yc, col("mach"), [col(k) for k in ("density", "x_velocity", "y_velocity")]


def make_figures():
    import flow_field as ff
    import house_style as hs
    import legend_check

    names = [k for k in ("coarse", "medium", "fine") if (RES / f"{k}.npz").exists()]
    res = {k: load(k) for k in names}
    euler = load("euler") if (RES / "euler.npz").exists() else None
    wall, axis, field, drag = fluent()
    fm = fluent_metrics(wall, axis)
    main = res["fine"] if "fine" in res else res["medium"]

    # ---- table
    lines = ["# Laminar Mach 4 flow round a circular cylinder, Re_D = 1000", "",
             "Navier-Stokes solver `shocktube.ns2d` on three grids, the Euler solution on the medium grid, and "
             "Ansys Fluent 2026 R1 (laminar, density-based, Roe-FDS) on the medium grid. Lengths in units of the "
             "cylinder radius R; angles from the stagnation point.", "",
             "| Case | Cells | Standoff Δ/R | Separation (deg) | Recirculation L/R | C_d | C_d pressure | C_d friction | Iterations | Time (min) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in [("Euler, medium", euler)] + [(f"Navier-Stokes, {k}", res[k]) for k in names]:
        if r is None:
            continue
        mt = metrics(r)
        sep = "-" if np.isnan(mt["separation"]) else f"{mt['separation']:.1f}"
        lines.append(f"| {k} | {mt['cells']} | {mt['standoff']:.3f} | {sep} | {mt['Lr']:.3f} | {mt['cd']:.3f} | "
                     f"{mt['cd_p']:.3f} | {mt['cd_f']:.3f} | {r.iterations} | {r.seconds / 60:.0f} |")
    lines.append(f"| Fluent, medium mesh | 40960 | {fm['standoff']:.3f} | {fm['separation']:.1f} | {fm['Lr']:.3f} | "
                 f"{drag['total']:.3f} | {drag['pressure']:.3f} | {drag['friction']:.3f} | 9000 | 15 |")
    lines += ["", f"Billig (1967) standoff correlation (inviscid): {b.billig_standoff(M_INF):.3f}."]
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    hs.use("web")
    # ---- 1. Mach field
    fig, ax = plt.subplots(figsize=hs.fs(9.0, 5.4))
    m = draw_mach(ax, *solver_field(main), separation=n.separation_angle(main), offsets="mass", bow_y=0.91)
    ff.colorbar(fig, m, None, cax=ax.inset_axes([1.02, 0, 0.022, 1]))
    gi, gj = main.grid.shape
    hs.title(ax, f"$M_\\infty$ = 4, $Re_D$ = 1000, laminar Navier-Stokes, {gi} $\\times$ {gj} O-grid "
             f"(separation {n.separation_angle(main):.1f}$^\\circ$, $C_d$ = {n.drag_coefficient(main)[0]:.3f})")
    legend_check.finalize(fig)
    hs.save(fig, FIG / "ns_cylinder_mach_M4")

    # ---- 1b. the same field without axes or case numbers, evenly spaced streamlines: posts and slides
    fig, ax = plt.subplots(figsize=hs.fs(9.0, 5.9))
    m = draw_mach(ax, *solver_field(main), separation=n.separation_angle(main),
                  offsets=tuple(0.065 + 0.13 * np.arange(10)), bow_y=0.91)
    ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
    ff.colorbar(fig, m, None, cax=ax.inset_axes([0.2, -0.045, 0.6, 0.022]), orientation="horizontal")
    hs.title(ax, "Mach 4 flow past a cylinder, laminar Navier-Stokes, $Re_D$ = 1000")
    legend_check.finalize(fig)
    hs.save(fig, FIG / "social" / "hero_ns_cylinder_M4")

    # ---- 2. Euler vs Navier-Stokes
    if euler is not None:
        fig, axes = plt.subplots(2, 1, figsize=hs.fs(8.0, 8.4), layout="constrained")
        draw_mach(axes[0], *solver_field(euler), loops=False, sonic_label=True)
        axes[0].set_title("Euler (inviscid): slip wall; the rear separation comes only from numerical dissipation", fontsize="medium")
        m = draw_mach(axes[1], *solver_field(main), sonic_label=True)
        axes[1].set_title("Navier-Stokes, $Re_D$ = 1000: separation and a recirculating wake",
                          fontsize="medium")
        # the Euler flow expands past M = 4 just behind the cylinder: the arrow marks values off the scale
        ff.colorbar(fig, m, axes, extend="max", fraction=0.03, pad=0.02, aspect=40)
        legend_check.finalize(fig)
        hs.save(fig, FIG / "ns_cylinder_euler_vs_ns")

    # ---- Fluent field, drawn the same way as the solver's
    if "medium" in res:
        fig, ax = plt.subplots(figsize=hs.fs(9.0, 5.4))
        m = draw_mach(ax, *fluent_field(res["medium"].grid), separation=fm["separation"])
        ff.colorbar(fig, m, None, cax=ax.inset_axes([1.02, 0, 0.025, 1]))
        hs.title(ax, "Ansys Fluent, laminar Mach 4 flow past a cylinder, $Re_D$ = 1000")
        legend_check.finalize(fig)
        hs.save(fig, FLUENT / "fluent_mach")

    # ---- 3. verification panels
    fig, axs = plt.subplots(2, 2, figsize=hs.fs(11, 8.0), layout="constrained")
    cols = {"coarse": hs.TOL_MUTED["teal"], "medium": hs.TOL_MUTED["indigo"], "fine": hs.TOL_MUTED["wine"]}
    dash = {"coarse": (0, (5, 3)), "medium": "-", "fine": (0, (1.5, 2.5))}
    for k, r in res.items():
        th, Cp, Cf, Tw = n.wall_distributions(r)
        up = th >= 0
        axs[0, 0].plot(th[up], Cp[up], color=cols[k], ls=dash[k], label=f"this solver, {k}")
        axs[0, 1].plot(th[up], Cf[up], color=cols[k], ls=dash[k], label=f"this solver, {k}")
        x, u = n.wake_axis(r)
        axs[1, 1].plot(x / 2, u / M_INF, color=cols[k], ls=dash[k], label=f"this solver, {k}")
        xs, ys, W = n._ray(r, 0.0)
        axs[1, 0].plot(xs / 2, W[3] * r.gas.g, color=cols[k], ls=dash[k], label=f"this solver, {k}")
    up = wall["theta"] >= 0
    kw = dict(ls="none", marker="o", ms=3.2, mfc="white", mec="black", mew=0.8, markevery=2,
              label="Fluent (medium mesh)")
    axs[0, 0].plot(wall["theta"][up], wall["Cp"][up], **kw)
    axs[0, 1].plot(wall["theta"][up], wall["Cf"][up], **dict(kw, label="Fluent, as reported"))
    # the same Fluent solution with this solver's wall-shear formula (scripts/cf_from_fluent_field.py)
    cff = np.genfromtxt(FLUENT / "cf_from_fluent_field.csv", delimiter=",", names=True)
    cff = np.sort(cff[cff["theta_deg"] >= 0], order="theta_deg")
    axs[0, 1].plot(cff["theta_deg"], cff["Cf_from_Fluent_velocity_field"], ls="none", marker="x", ms=4,
                   mew=1.0, color="black", markevery=6, label="Fluent, from its velocity field")
    sel = axis["x"] < -1.0
    axs[1, 0].plot(axis["x"][sel] / 2, axis["p"][sel], **dict(kw, markevery=3))
    if euler is not None:
        xs, ys, W = n._ray(euler, 0.0)
        axs[1, 0].plot(xs / 2, W[3] * euler.gas.g, color=hs.GREY, ls="--", label="Euler (inviscid)")
    sel = axis["x"] > 1.0
    axs[1, 1].plot(axis["x"][sel] / 2, axis["u"][sel], **dict(kw, markevery=3))
    axs[0, 0].set(xlabel="Angle from stagnation point (deg)", ylabel="$C_p$", xlim=(0, 180))
    axs[0, 1].set(xlabel="Angle from stagnation point (deg)", ylabel="$C_f$", xlim=(0, 180))
    axs[0, 1].axhline(0, color="black", lw=0.6)
    axs[1, 0].set(xlabel="$x/D$ (stagnation line)", ylabel="$p/p_\\infty$", xlim=(-1.2, -0.5))
    axs[1, 1].set(xlabel="$x/D$ (wake axis)", ylabel="$u/U_\\infty$", xlim=(0.5, 4.0))
    axs[1, 1].axhline(0, color="black", lw=0.6)
    axs[0, 0].set_title("Wall pressure", fontsize="medium")
    axs[0, 1].set_title("Skin friction (negative: reversed flow)", fontsize="medium")
    axs[1, 0].set_title("Pressure through the bow shock", fontsize="medium")
    axs[1, 1].set_title("Velocity on the wake axis", fontsize="medium")
    for a in axs.flat:
        a.legend(fontsize="small")
    fig.suptitle("Verification: grid convergence and Ansys Fluent, $M_\\infty$ = 4, $Re_D$ = 1000")
    legend_check.finalize(fig)
    hs.save(fig, FIG / "ns_cylinder_verification")

    # ---- 4. convergence history
    fig, ax = plt.subplots(figsize=hs.fs(7, 3.6))
    for k, r in res.items():
        res_k = np.asarray(r.residuals, float).copy()
        # A resumed run normalizes its residual by its own first iteration, so the curve jumps at the
        # restart. Rescale the resumed part to continue from the last value before it, and mark it.
        jump = np.flatnonzero(res_k[1:] / np.maximum(res_k[:-1], 1e-300) > 50.0)
        for j in jump[::-1]:
            if j > 1000:
                res_k[j + 1:] *= res_k[j] / res_k[j + 1]
                ax.axvline(j + 1, color=hs.GREY, lw=0.6, ls=":")
                ax.annotate(f"{k} restarted\n(rescaled to join)", xy=(j + 1, res_k[j] * 3), xytext=(-6, 0),
                            textcoords="offset points", ha="right", va="bottom", color=hs.GREY,
                            fontsize="small")
        ax.semilogy(np.arange(1, res_k.size + 1), res_k, color=cols[k], ls=dash[k], lw=0.8, label=k)
    ax.set(xlabel="Iteration (Navier-Stokes phase)", ylabel="Density residual (relative)")
    ax.legend()
    hs.title(ax, "Convergence history")
    legend_check.finalize(fig)
    hs.save(fig, FIG / "ns_cylinder_residuals")

    # ---- 5. LinkedIn
    hs.use("linkedin")
    fig = plt.figure(figsize=hs.figsize("linkedin"))
    fig.set_layout_engine("none")   # fixed 1080 x 1350 canvas: margins set on the gridspec below
    gs = fig.add_gridspec(2, 1, height_ratios=[0.9, 0.8], hspace=0.3, top=0.9, bottom=0.1, left=0.13, right=0.88)
    ax = fig.add_subplot(gs[0])
    m = draw_mach(ax, *solver_field(main), xlim=(-1.5, 3.0), ylim=(-1.25, 1.25), offsets=SEEDS[1::2])
    ax.set_title("Mach number field (white line: $M$ = 1)", fontsize=hs.current().font_pt)
    ff.colorbar(fig, m, ax, location="right", fraction=0.03, pad=0.02, aspect=20)
    a2 = fig.add_subplot(gs[1])
    r = main
    th, Cp, Cf, Tw = n.wall_distributions(r)
    up = th >= 0
    a2.plot(th[up], Cf[up], color=hs.TOL_MUTED["indigo"], lw=2.2, label="This solver")
    fu = wall["theta"] >= 0
    a2.plot(wall["theta"][fu], wall["Cf"][fu], ls="none", marker="o", ms=6, mfc="white", mec="black",
            mew=1.2, markevery=4, label="Fluent, as reported")
    a2.plot(cff["theta_deg"], cff["Cf_from_Fluent_velocity_field"], ls="none", marker="x", ms=7, mew=1.6,
            color="black", markevery=6, label="Fluent, from its\nvelocity field")
    a2.axhline(0, color="black", lw=0.8)
    a2.set(xlabel="Angle from stagnation point (deg)", ylabel="Skin friction $C_f$", xlim=(0, 180))
    a2.legend(loc="upper right", fontsize=hs.current().font_pt - 3, handlelength=1.2, borderaxespad=0.3)
    a2.set_title("Wall shear: separation where $C_f$ crosses zero", fontsize=hs.current().font_pt)
    fig.suptitle("Mach 4 flow past a cylinder:\nmy Navier-Stokes solver vs. Ansys Fluent")
    fig.text(0.99, 0.006, "github.com/badrelsayedNYU/shock-tube-solver", ha="right", va="bottom",
             color=hs.GREY, fontsize=hs.current().font_pt - 4)
    legend_check.finalize(fig)
    hs.save(fig, FIG / "social" / "linkedin_ns_cylinder_M4", "linkedin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["coarse", "medium", "fine", "euler"])
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    if a.run:
        run(a.run)
    if a.figures:
        make_figures()


if __name__ == "__main__":
    main()
