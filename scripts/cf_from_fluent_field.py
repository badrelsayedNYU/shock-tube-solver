"""Skin friction recomputed from Fluent's own cell-centre velocity field (verification aid).

Takes Fluent's first-cell velocity and temperature on the same medium mesh and applies the solver's
wall-shear formula, tau = mu(T) u_t / d_n (one-sided difference to the no-slip wall, d_n along the
wall normal), for comparison with this solver's Cf and with the wall shear Fluent reports.

Writes verification/fluent_cylinder_M4/cf_from_fluent_field.csv and prints the friction drag.
Usage: python scripts/cf_from_fluent_field.py
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import cylinder_ns as c
from shocktube import ns2d as n

ROOT = Path(__file__).resolve().parents[1]
FLUENT = ROOT / "verification" / "fluent_cylinder_M4"
R_M, U_INF, T_INF = 0.005, 1189.259, 220.0   # cylinder radius (m), free-stream speed (m/s) and temperature (K)


def main():
    r = c.load("medium")                     # same 160 x 256 mesh as the Fluent run
    grid, gas = r.grid, r.gas
    th, Cp, Cf_solver, Tw = n.wall_distributions(r)
    thr = np.deg2rad(th)
    f = np.genfromtxt(FLUENT / "fluent_field.csv", delimiter=",", names=True)
    tree = cKDTree(np.c_[f["x"] / R_M, f["y"] / R_M])
    d, k = tree.query(np.c_[grid.xc[0], grid.yc[0]])
    assert d.max() < 1e-3, f"Fluent cells do not coincide with the solver's first cells (max offset {d.max():.2e} R)"
    a_inf = U_INF / c.M_INF                    # solver velocities are in units of the free-stream sound speed
    u, v, T = f["x_velocity"][k] / a_inf, f["y_velocity"][k] / a_inf, f["temperature"][k] / T_INF
    dn = n.wall_normal_distance(grid)
    ut = u * np.sin(thr) + v * np.cos(thr)
    q_inf = 0.5 * c.M_INF**2
    Cf_fluent_field = gas.mu(T) * ut / dn / q_inf
    wall, *_ = c.fluent()
    Cf_fluent_reported = np.interp(th, wall["theta"], wall["Cf"])
    out = FLUENT / "cf_from_fluent_field.csv"
    np.savetxt(out, np.c_[th, Cf_solver, Cf_fluent_field, Cf_fluent_reported], delimiter=",", fmt="%.6e",
               header="theta_deg,Cf_this_solver,Cf_from_Fluent_velocity_field,Cf_Fluent_reported", comments="")
    o = np.argsort(thr)

    def cd_f(cf):
        return 0.5 * np.trapezoid(cf[o] * np.sin(thr[o]), thr[o])

    print(f"wrote {out}")
    print(f"friction Cd: this solver {cd_f(Cf_solver):.4f}, from Fluent's velocity field {cd_f(Cf_fluent_field):.4f}, "
          f"Fluent reported {cd_f(Cf_fluent_reported):.4f} (fluent_drag.txt: 0.1315)")
    for ang in (10, 30, 55, 90, 130, 150):
        j = np.argmin(np.abs(th - ang))
        print(f"  {th[j]:6.1f} deg  solver {Cf_solver[j]:.4f}  Fluent field {Cf_fluent_field[j]:.4f}  "
              f"Fluent reported {Cf_fluent_reported[j]:.4f}")


if __name__ == "__main__":
    main()
