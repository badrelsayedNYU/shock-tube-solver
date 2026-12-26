"""Wall heat flux round the Mach 4 cylinder with a 300 K wall, from the Fluent exports.

For each mesh the heat flux into the wall is taken two ways: as Fluent reports it, and from Fluent's own
first-cell temperature, q = k(T_mean) (T_cell - T_wall) / d_n, where d_n is the distance measured along the
wall normal (the grid lines meet the wall at up to 30 deg from it). It is then compared with Lees' laminar
distribution in its two-dimensional, local-similarity form,

    q/q0 = (p/p0) u_e / sqrt(2 beta  integral_0^s (p/p0) u_e ds),   beta = du_e/ds at the nose,

with u_e from the wall pressure by isentropic expansion from the stagnation point.

Usage: python scripts/heat_flux_from_fluent.py
Reads <mesh>_wall.csv and <mesh>_field.csv in verification/fluent_cylinder_M4_isothermal/ and writes
heat_flux_<mesh>.csv and summary.csv there. SI units.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import cylinder_ns as c
from gci import gci
from shocktube import ns2d as n

DATA = Path(__file__).resolve().parents[1] / "verification" / "fluent_cylinder_M4_isothermal"
R_M, T_WALL, T_INF, R_GAS, GAMMA, CP, PR = 0.005, 300.0, 220.0, 287.0, 1.4, 1004.5, 0.72
T0 = T_INF * (1 + 0.5 * (GAMMA - 1) * c.M_INF**2)


def conductivity(T):
    """Sutherland viscosity (three-coefficient) times c_p / Pr, W/(m K)."""
    return 1.716e-5 * (T / 273.11) ** 1.5 * (273.11 + 110.56) / (T + 110.56) * CP / PR


def first_cell_flux(grid, field, t_wall=T_WALL):
    """theta (deg), wall pressure (Pa) and heat flux into the wall (W/m^2) from the first cells."""
    d, k = cKDTree(np.c_[field["x"], field["y"]] / R_M).query(np.c_[grid.xc[0], grid.yc[0]])
    if d.max() > 1e-3:
        raise ValueError(f"Fluent cells do not match this mesh (offset {d.max():.1e} R)")
    xf, yf = (0.5 * (a[0, 1:] + a[0, :-1]) for a in (grid.xn, grid.yn))
    nx, ny = grid.Si[:, 0] / np.hypot(*grid.Si[:, 0])
    dn = ((grid.xc[0] - xf) * nx + (grid.yc[0] - yf) * ny) * R_M
    T = field["temperature"][k]
    th = np.degrees(0.5 * (grid.theta_nodes[1:] + grid.theta_nodes[:-1]))
    return th, field["pressure"][k], conductivity(0.5 * (T + t_wall)) * (T - t_wall) / dn


def lees_2d(th_deg, p, p0):
    """Lees' q/q0 on a cylinder at the angles th_deg >= 0 (increasing), from the wall pressure."""
    th = np.r_[0.0, np.radians(th_deg)]
    pr = np.r_[1.0, np.minimum(p / p0, 1.0)]
    M = np.sqrt(2 / (GAMMA - 1) * (pr ** (-(GAMMA - 1) / GAMMA) - 1))
    ue = M * np.sqrt(GAMMA * R_GAS * T0 / (1 + 0.5 * (GAMMA - 1) * M**2))
    s = th * R_M
    near = th <= np.radians(12)
    beta = np.sum(ue[near] * s[near]) / np.sum(s[near] ** 2)
    f = pr * ue
    integral = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))
    return f[1:] / np.sqrt(2 * beta * integral)


def stagnation(th, y, window=8.0):
    """Even-parabola fit through |theta| <= window: the value at the nose."""
    k = np.abs(th) <= window
    return np.polyfit(th[k] ** 2, y[k], 1)[1]


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def reported_flux(wall, th):
    """Fluent's reported heat flux (positive into the wall) interpolated to the angles th (deg)."""
    name = next(k for k in wall.dtype.names if "heat" in k.lower())
    tw = np.degrees(np.arctan2(wall["ycoordinate"], -wall["xcoordinate"]))
    o = np.argsort(tw)
    q = np.interp(th, tw[o], wall[name][o], period=360)
    return q * np.sign(stagnation(th, q))


def main():
    rows, q0s, cells = [], [], []
    for mesh in ("coarse", "medium", "fine"):
        grid = n.make_full_grid(**c.GRIDS[mesh])
        th, p, q = first_cell_flux(grid, read(DATA / f"{mesh}_field.csv"))
        qr = reported_flux(read(DATA / f"{mesh}_wall.csv"), th)
        p0, q0, qr0 = stagnation(th, p), stagnation(th, q), stagnation(th, qr)
        up = th > 0
        lees = np.full_like(th, np.nan)
        lees[up] = lees_2d(th[up], p[up], p0)
        np.savetxt(DATA / f"heat_flux_{mesh}.csv", np.c_[th, p, q, qr, q / q0, lees], delimiter=",", fmt="%.6e",
                   header="theta_deg,pressure_Pa,q_first_cell_W_m2,q_fluent_W_m2,q_over_q0,lees_2d", comments="")
        ds = np.hypot(*grid.Si[:, 0]) * R_M
        rows.append(dict(mesh=mesh, cells=grid.xc.size, q0_first_cell=q0, q0_fluent=qr0,
                         heat_rate_first_cell_W_per_m=np.sum(q * ds), heat_rate_fluent_W_per_m=np.sum(qr * ds)))
        q0s.append(q0)
        cells.append(grid.xc.size)
    with open(DATA / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    g = gci(q0s, cells)
    for r in rows:
        print(r)
    print(f"stagnation heat flux: GCI {100 * g['gci']:.2f} %, observed order {g['p']:.2f}, monotone {g['monotone']}")


if __name__ == "__main__":
    main()
