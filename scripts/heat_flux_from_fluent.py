"""Wall heat flux round the Mach 4, Re_D = 1000 cylinder with a 300 K wall, from the Fluent exports.

Reads the runs in verification/fluent_cylinder_M4_isothermal/data/ and writes, next to that folder,
heat_flux_<run>.csv (one curve per run, top and bottom halves averaged) and summary.csv. SI units.

Checks, per run:
  symmetry    largest |q(+theta) - q(-theta)| as a fraction of the peak; a run above 1 % is marked not usable.
  two ways    Fluent's reported face heat flux against q = k (T_cell - T_wall) / d_n from its own first-cell
              temperature, with d_n along the wall normal and k at the mean of the two temperatures
              (runs whose field file is in the repository).
  Lees        q/q0 against Lees' laminar distribution in its two-dimensional, local-similarity form,

                  q/q0 = (p/p0) u_e / sqrt(2 beta  integral_0^s (p/p0) u_e ds),   beta = du_e/ds at the nose,

              with u_e from the run's own wall pressure by isentropic expansion from the stagnation point.
Grid uncertainty (GCI, Celik et al. 2008) of the stagnation heat flux and the total heat rate is given only
for three usable meshes run with the same flux scheme.

Usage: python scripts/heat_flux_from_fluent.py
"""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import cylinder_ns as c
from gci import gci
from shocktube import ns2d as n

HERE = Path(__file__).resolve().parents[1] / "verification" / "fluent_cylinder_M4_isothermal"
DATA = HERE / "data"
R_M, T_WALL, T_INF, R_GAS, GAMMA, CP, PR = 0.005, 300.0, 220.0, 287.0, 1.4, 1004.5, 0.72
T0 = T_INF * (1 + 0.5 * (GAMMA - 1) * c.M_INF**2)
SYMMETRY_LIMIT = 0.01

# run name: (folder, file prefix, mesh, flux scheme)
RUNS = {
    "coarse_ausm": ("F_iso300_coarse_ausm", "coarse_ausm", "coarse", "AUSM"),
    "medium_ausm": ("E_iso300_medium_ausm", "medium_ausm", "medium", "AUSM"),
    "fine_ausm": ("G_iso300_fine_ausm", "fine_ausm", "fine", "AUSM"),
    "coarse_roe": ("B_iso300_coarse", "coarse_cfl5", "coarse", "Roe-FDS"),
    "medium_roe": ("C_iso300_medium", "medium", "medium", "Roe-FDS"),
    "fine_roe": ("D_iso300_fine", "fine", "fine", "Roe-FDS"),
}


def conductivity(T):
    """Sutherland viscosity (three-coefficient) times c_p / Pr, W/(m K)."""
    return 1.716e-5 * (T / 273.11) ** 1.5 * (273.11 + 110.56) / (T + 110.56) * CP / PR


def read(path, skip=0):
    return np.genfromtxt(path, delimiter=",", names=True, skip_header=skip)


def angle(a):
    """Angle from the stagnation point in degrees, positive for y > 0."""
    return np.degrees(np.arctan2(a["ycoordinate"], -a["xcoordinate"]))


def first_cell_flux(grid, field, t_wall=T_WALL):
    """theta (deg), wall pressure (Pa) and heat flux into the wall (W/m^2) from the first cells."""
    d, k = cKDTree(np.c_[field["x"], field["y"]] / R_M).query(np.c_[grid.xc[0], grid.yc[0]])
    if d.max() > 1e-3:
        raise ValueError(f"Fluent cells do not match this mesh (offset {d.max():.1e} R)")
    dn = n.wall_normal_distance(grid) * R_M
    T = field["temperature"][k]
    th = np.degrees(0.5 * (grid.theta_nodes[1:] + grid.theta_nodes[:-1]))
    return th, field["pressure"][k], conductivity(0.5 * (T + t_wall)) * (T - t_wall) / dn


def lees_2d(th_deg, p, p0):
    """Lees' q/q0 on a cylinder at the angles th_deg > 0 (increasing), from the wall pressure."""
    th = np.r_[0.0, np.radians(th_deg)]
    pr = np.r_[1.0, np.minimum(p / p0, 1.0)]
    M = np.sqrt(2 / (GAMMA - 1) * (pr ** (-(GAMMA - 1) / GAMMA) - 1))
    ue = M * np.sqrt(GAMMA * R_GAS * T0 / (1 + 0.5 * (GAMMA - 1) * M**2))
    s = th * R_M
    near = th <= np.radians(12)
    beta = np.sum(ue[near] * s[near]) / np.sum(s[near] ** 2)
    # u_e from the pressure is ill-conditioned where p -> p0, so the fitted line is used next to the nose
    ue = np.where(th < np.radians(6), beta * s, ue)
    f = pr * ue
    integral = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))
    return np.divide(f[1:], np.sqrt(2 * beta * integral), out=np.ones_like(integral), where=integral > 0)


def folded(th, y, th_out):
    """Top half, bottom half and their mean at the angles th_out (deg, 0 to 180); th increasing."""
    top = np.interp(th_out, th, y)
    bottom = np.interp(-th_out, th, y)
    return top, bottom, 0.5 * (top + bottom)


def wall_curve(folder, prefix):
    """Snapshot-mean wall heat flux (positive into the wall) and pressure, folded onto 0..180 deg."""
    a = read(DATA / folder / f"{prefix}_wall_mean.csv", skip=2)
    th, q, p = a["theta_deg"], -a["heat_flux_mean"], a["pressure_mean"]
    th_out = np.r_[0.0, th[th > 0]]
    qt, qb, q_mean = folded(th, q, th_out)
    p_mean = folded(th, p, th_out)[2]
    return th_out, q_mean, p_mean, np.abs(qt - qb).max() / np.abs(q).max(), th_out[np.abs(qt - qb).argmax()]


def two_way(folder, prefix, mesh):
    """Largest and stagnation-point difference between first-cell and reported face heat flux, or None."""
    f = DATA / folder / f"{prefix}_field.csv"
    if not f.exists():
        return None
    grid = n.make_full_grid(**c.GRIDS[mesh])
    th, _, q = first_cell_flux(grid, read(f))
    faces = read(DATA / folder / f"{prefix}_wall_faces.csv")
    o = np.argsort(angle(faces))
    if np.abs(angle(faces)[o] - th).max() > 1e-3:
        raise ValueError("wall faces do not line up with the first cells")
    r = q / -faces["heatflux"][o] - 1
    return r[np.abs(r).argmax()], r[np.abs(th).argmin()]


def wall_heat_rate(folder, prefix):
    """Heat rate into the wall from the face values, W per metre of span."""
    w = read(DATA / folder / f"{prefix}_wall_faces.csv")
    return -np.sum(w["heatflux"] * w["faceareamagnitude"])


def main():
    rows, done = [], {}
    for run, (folder, prefix, mesh, scheme) in RUNS.items():
        if not (DATA / folder / f"{prefix}_wall_mean.csv").exists():
            print(f"{run}: no data yet")
            continue
        th, q, p, asym, asym_at = wall_curve(folder, prefix)
        usable = asym <= SYMMETRY_LIMIT
        lees = np.r_[1.0, lees_2d(th[1:], p[1:], p[0])]
        np.savetxt(HERE / f"heat_flux_{run}.csv", np.c_[th, p, q, q / q[0], lees], delimiter=",", fmt="%.6e",
                   header="theta_deg,pressure_Pa,q_W_m2,q_over_q0,lees_2d", comments="")
        tw = two_way(folder, prefix, mesh)
        wall = wall_heat_rate(folder, prefix)
        at = lambda t, y: float(np.interp(t, th, y))
        rows.append(dict(
            run=run, mesh=mesh, scheme=scheme, cells=n.make_full_grid(**c.GRIDS[mesh]).xc.size,
            usable=bool(usable), asymmetry_pct_of_peak=float(100 * asym), asymmetry_at_deg=float(asym_at),
            q0_W_m2=float(q[0]), p0_Pa=float(p[0]), wall_heat_rate_W_m=float(wall),
            two_way_largest_pct="" if tw is None else float(100 * tw[0]),
            two_way_nose_pct="" if tw is None else float(100 * tw[1]),
            **{f"cfd_over_lees_{t}deg_pct": 100 * (at(t, q) / q[0] / at(t, lees) - 1) for t in (15, 30, 45, 60, 75, 90)}))
        done[run] = rows[-1]
    with open(HERE / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for scheme in ("ausm", "roe"):
        three = [done.get(f"{m}_{scheme}") for m in ("coarse", "medium", "fine")]
        if any(r is None or not r["usable"] for r in three):
            print(f"{scheme}: no grid uncertainty (needs three usable meshes)")
            continue
        for key in ("q0_W_m2", "wall_heat_rate_W_m"):
            g = gci([r[key] for r in three], [r["cells"] for r in three])
            print(f"{scheme} {key}: {[round(r[key], 2) for r in three]}  GCI fine {100 * g['gci']:.2f} %, "
                  f"observed order {g['p']:.2f}, Richardson {g['ext']:.2f}, monotone {g['monotone']}")


if __name__ == "__main__":
    main()
