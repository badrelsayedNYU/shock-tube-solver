"""Laminar Mach 4 flow round a whole cylinder (Re_D = 1000): runs, grid study, Fluent cross-check, figures.

    python scripts/cylinder_ns.py --run medium     # one grid (coarse ~40 min, medium ~2 h, fine ~6 h)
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

def _wrap(a):
    return np.concatenate([a, a[:, :1]], axis=1)


SCHEME = "B"   # "B": house sonic split; "turbo": CFD-style one-sided map for comparison
MACH_TICKS = [0, 0.1, 0.25, 0.5, 1, 2, 3, 4]


def mach_scheme():
    """(cmap, norm) for the Mach fields. M = 1 sits in the middle of the colour bar and the subsonic
    half is stretched toward low speed (square root), so the slow wake is not one flat navy; the
    supersonic half is linear up to the free stream. Colours only: the data are not changed."""
    import house_style as hs
    from matplotlib.colors import FuncNorm
    import matplotlib as mpl

    vmax = M_INF + 0.04

    def fwd(m):
        m = np.asarray(m, float)
        return np.where(m < 1, 0.5 * np.sqrt(np.clip(m, 0, 1)), 0.5 + 0.5 * (m - 1) / (vmax - 1))

    def inv(t):
        t = np.asarray(t, float)
        return np.where(t < 0.5, (2 * t) ** 2, 1 + (2 * t - 1) * (vmax - 1))

    norm = FuncNorm((fwd, inv), vmin=0, vmax=vmax)
    if SCHEME == "turbo":
        return mpl.colormaps["turbo"], norm
    cmap, _ = hs.mach_split(2.0, free_stream=2.0, threshold=1.0)   # split at the middle of the map
    return cmap, norm


def draw_mach(ax, r, labels=True, xlim=(-1.6, 3.0), ylim=(-1.3, 1.3)):
    """Mach field in units of D, house 'sonic split' map, cyan sonic line, bow shock line, labels."""
    import house_style as hs
    from scipy.ndimage import gaussian_filter, zoom

    s = hs.current().line_scale
    M = n.mach_field(r)
    xc, yc = r.grid.xc / 2.0, r.grid.yc / 2.0
    cmap, norm = mach_scheme()
    ax.set_facecolor(cmap(norm(M_INF)))
    m = ax.pcolormesh(_wrap(xc), _wrap(yc), _wrap(M), shading="gouraud", cmap=cmap, norm=norm,
                      rasterized=True)
    # sonic line on a 3x bilinear refinement with light smoothing (well under a cell)
    mf = gaussian_filter(zoom(_wrap(M), 3, order=1), 1.2, mode="nearest")
    xf, yf = zoom(_wrap(xc), 3, order=1), zoom(_wrap(yc), 3, order=1)
    key = hs.KEY_LINE_TURBO if SCHEME == "turbo" else hs.KEY_LINE
    cs = ax.contour(xf, yf, mf, levels=[1.0], colors=key, linewidths=1.25 * s)
    cs.set_path_effects(hs.key_line(1.25 * s))
    # bow shock: pressure midpoint traced along each windward ray
    xs, ys = shock_trace(r)
    o = np.argsort(ys)
    ax.plot(xs[o], ys[o], color="0.1", lw=0.9 * s, zorder=2)
    t = np.linspace(0, 2 * np.pi, 300)
    ax.fill(0.5 * np.cos(t), 0.5 * np.sin(t), color="#BDBDBD", ec="black", lw=0.8 * s, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(False)
    ax.set_xlabel("$x/D$")
    ax.set_ylabel("$y/D$")
    if labels:
        _labels(ax, r, M, xc, yc, s)
    return m


def _label(ax, text, xy, xytext, s, key=False):
    import house_style as hs
    import matplotlib.patheffects as pe

    ec = ("black" if SCHEME == "turbo" else hs.KEY_LINE) if key else "0.25"
    ax.annotate(text, xy=xy, xytext=xytext, ha="center", va="center",
                fontweight="bold" if key else "normal",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ec, lw=(1.4 if key else 0.6) * s),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9 * s, shrinkA=2, shrinkB=2,
                                mutation_scale=9 * s,
                                path_effects=[pe.withStroke(linewidth=2.4 * s, foreground="white")]),
                zorder=6)


def _labels(ax, r, M, xc, yc, s):
    """Labels only for features this laminar solution has: bow shock, sonic line, separation,
    recirculating wake."""
    # bow shock: pressure midpoint along the ray at about 45 deg
    xs, ys = shock_trace(r)
    k = np.argmin(np.abs(ys - 0.55))
    _label(ax, "bow shock", (xs[k], ys[k]), (-1.0, 0.95), s)
    # sonic line: a point on the M = 1 contour in the lower shock layer
    sel = (np.abs(M - 1.0) < 0.05) & (yc < -0.3) & (xc < -0.3)
    j = np.argmin(np.where(sel, yc, 9))
    _label(ax, "$M$ = 1", (xc.flat[j], yc.flat[j]), (-1.05, -0.95), s, key=True)
    # separation point on the upper wall
    th = np.radians(n.separation_angle(r))
    _label(ax, "separation", (-0.5 * np.cos(th), 0.5 * np.sin(th)), (0.45, 0.95), s)
    # recirculating wake: middle of the reversed-flow region on the axis
    Lr = n.recirculation_length(r)
    _label(ax, "recirculation\n(reversed flow)", ((1.0 + 0.5 * Lr) / 2.0, 0.0), (1.35, -0.85), s)
    _label(ax, "wake", (2.3, 0.03), (2.45, 0.75), s)


def shock_trace(r):
    """Bow-shock position (pressure midpoint) along each ray on the windward side, in units of D."""
    p = r.W[3]
    p_inf = 1.0 / r.gas.g
    xs, ys = [], []
    for j in range(p.shape[1]):
        if r.grid.xc[0, j] > 0.2:
            continue
        col = p[:, j]
        mid = 0.5 * (p_inf + col.max())
        for i in range(len(col) - 1, 0, -1):
            if col[i] < mid <= col[i - 1]:
                f = (mid - col[i]) / (col[i - 1] - col[i])
                xs.append(r.grid.xc[i, j] + f * (r.grid.xc[i - 1, j] - r.grid.xc[i, j]))
                ys.append(r.grid.yc[i, j] + f * (r.grid.yc[i - 1, j] - r.grid.yc[i, j]))
                break
    return np.array(xs) / 2.0, np.array(ys) / 2.0


def mach_colorbar(fig, m, ax, **kw):
    import house_style as hs

    cb = fig.colorbar(m, ax=ax, ticks=MACH_TICKS, **kw)
    cb.ax.set_yticklabels([f"{t:g}" for t in MACH_TICKS])
    cb.set_label("Mach number $M$ (stretched below 1)")
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.6 * hs.current().line_scale)
    return cb


def make_figures():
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
    m = draw_mach(ax, main)
    mach_colorbar(fig, m, None, cax=ax.inset_axes([1.02, 0, 0.025, 1]))
    hs.title(ax, "Mach 4 flow past a cylinder, laminar Navier-Stokes, $Re_D$ = 1000")
    legend_check.finalize(fig)
    hs.save(fig, FIG / "ns_cylinder_mach_M4")

    # ---- 2. Euler vs Navier-Stokes
    if euler is not None:
        fig, axes = plt.subplots(2, 1, figsize=hs.fs(8.0, 8.4), layout="constrained")
        draw_mach(axes[0], euler, labels=False)
        axes[0].set_title("Euler (inviscid): slip wall; the rear separation comes only from numerical dissipation", fontsize="medium")
        m = draw_mach(axes[1], main, labels=False)
        axes[1].set_title("Navier-Stokes, $Re_D$ = 1000: separation and a recirculating wake",
                          fontsize="medium")
        mach_colorbar(fig, m, axes, fraction=0.03, pad=0.02, aspect=40)
        legend_check.finalize(fig)
        hs.save(fig, FIG / "ns_cylinder_euler_vs_ns")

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
              label="Fluent (same mesh)")
    axs[0, 0].plot(wall["theta"][up], wall["Cp"][up], **kw)
    axs[0, 1].plot(wall["theta"][up], wall["Cf"][up], **kw)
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
    m = draw_mach(ax, main, xlim=(-1.5, 3.0), ylim=(-1.25, 1.25))
    mach_colorbar(fig, m, ax, location="right", fraction=0.03, pad=0.02, aspect=20)
    a2 = fig.add_subplot(gs[1])
    r = main
    th, Cp, Cf, Tw = n.wall_distributions(r)
    up = th >= 0
    a2.plot(th[up], Cf[up], color=hs.TOL_MUTED["indigo"], lw=2.2, label="This solver")
    fu = wall["theta"] >= 0
    a2.plot(wall["theta"][fu], wall["Cf"][fu], ls="none", marker="o", ms=6, mfc="white", mec="black",
            mew=1.2, markevery=4, label="Ansys Fluent")
    a2.axhline(0, color="black", lw=0.8)
    a2.set(xlabel="Angle from stagnation point (deg)", ylabel="Skin friction $C_f$", xlim=(0, 180))
    a2.legend(loc="upper right")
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
