"""Separation, wall pressure, skin friction and heat flux for the laminar compression ramps (in progress).

Reads the wall exports verification/fluent_ramp/data/<case>_<level>_wall.csv with the columns
x_m, y_m, p_Pa, tau_x_Pa, tau_y_Pa, q_W_m2 (heat flux positive into the wall) and the case table
ramp_cases.json. Writes summary.csv and one <case>_<level>_wall_nondim.csv per run.

Ahead of the interaction the wall values are compared with laminar flat-plate theory: the compressible
similarity solution (Sutherland viscosity, Pr 0.72), scaled with the run's own wall pressure as
(p/p_inf) / sqrt((1/x) * integral of p/p_inf dx). That scaling carries the viscous interaction to first
order; it holds the edge velocity and temperature at their free-stream values and leaves out the
pressure gradient. boundary_layer() puts that back: it marches the laminar boundary-layer equations along
the plate with the run's own wall pressure.

Usage:
    python scripts/ramp_from_fluent.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

from gci import gci

FOLDER = Path(__file__).resolve().parents[1] / "verification" / "fluent_ramp"
LEVELS = ("coarse", "medium", "fine")
S, CP, PR, GAMMA = 110.56, 1004.5, 0.72, 1.4
# x_s/x_c and x_r/x_c from Table 7 of Vila-Perez et al. (2020), https://arxiv.org/pdf/2009.06396
CARTER_PUBLISHED = {"separation": (0.84, 0.89), "reattachment": (1.13, 1.22)}


def flat_plate(M, Te, Tw):
    """Similarity solution. Returns cf*sqrt(Re_x) and q*sqrt(Re_x)/(rho_e u_e cp Te), q into the wall."""
    chapman = lambda t: np.sqrt(t) * (Te + S) / (t * Te + S)          # rho mu / (rho mu)_e, t = T/Te
    k, tw = (GAMMA - 1) * M**2, Tw / Te

    def rhs(eta, y):                                                   # f, f', C f'', t, (C/Pr) t'
        c = chapman(np.maximum(y[3], 0.05))
        return np.array([y[1], y[2] / c, -y[0] * y[2] / c, y[4] * PR / c,
                         -y[0] * y[4] * PR / c - k * y[2] ** 2 / c])

    ends = lambda a, b: np.array([a[0], a[1], b[1] - 1, a[3] - tw, b[3] - 1])
    eta = np.linspace(0, 10, 400)
    u = np.tanh(0.6 * eta)
    guess = np.array([eta * u, u, 0.6 * (1 - u**2), 1 + (tw - 1) * (1 - u) + k / 2 * u * (1 - u), 0 * eta])
    sol = solve_bvp(rhs, ends, eta, guess, tol=1e-6, max_nodes=40000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return 2**0.5 * sol.y[2][0], sol.y[4][0] / 2**0.5


def boundary_layer(x, p, c, x_end, x_start=0.02, steps=80):
    """Laminar boundary layer marched along the plate under the wall pressure p (Levy-Lees variables).

    The edge flow follows from p by isentropic change from the free stream. Second-order backward
    differences along the wall. Returns x, wall shear stress and heat flux into the wall, in SI units.
    """
    keep = x < 1.3 * x_end
    x, p, Tw = x[keep], p[keep], c["T_wall_K"]
    m0 = 1 + (GAMMA - 1) / 2 * c["M"] ** 2
    T0, p0 = c["T_inf_K"] * m0, c["p_inf_Pa"] * m0 ** (GAMMA / (GAMMA - 1))
    M = np.sqrt(2 / (GAMMA - 1) * ((p0 / p) ** ((GAMMA - 1) / GAMMA) - 1))
    T = T0 / (1 + (GAMMA - 1) / 2 * M**2)
    R_gas = c["p_inf_Pa"] / (c["rho_inf_kg_m3"] * c["T_inf_K"])
    u, rho = M * np.sqrt(GAMMA * R_gas * T), p / (R_gas * T)
    sutherland = lambda t: t**1.5 / (t + S)
    mu = c["rho_inf_kg_m3"] * c["U_inf_m_s"] * c["L_m"] / c["Re_L"] * sutherland(T) / sutherland(c["T_inf_K"])
    flux = rho * u * mu
    xi = flux[0] * x[0] + np.concatenate([[0], np.cumsum((flux[1:] + flux[:-1]) / 2 * np.diff(x))])
    s, beta = np.log(xi), 2 * np.gradient(np.log(u), np.log(xi))

    grid = np.linspace(0, 12, 500)
    march = np.linspace(*np.interp([x_start * c["L_m"], x_end], x, s), steps)
    h, before, out = march[1] - march[0], [], []
    for si in march:
        Mi, Ti, ri, ui, mi, b = (np.interp(si, s, v) for v in (M, T, rho, u, mu, beta))
        k = (GAMMA - 1) / 2 * Mi**2
        H, gw = 1 + k, Tw / T0
        a, old = [(0, np.zeros((3, grid.size))), (1 / h, before[-1] / h if before else 0),
                  (1.5 / h, (2 * before[-1] - 0.5 * before[-2]) / h if len(before) > 1 else 0)][min(len(before), 2)]

        def rhs(eta, y):                                       # f, f', C f'', total enthalpy g, its flux
            t = np.maximum(H * y[3] - k * y[1] ** 2, 0.05)
            cr = np.sqrt(t) * (Ti + S) / (t * Ti + S)
            f_old, u_old, g_old = (np.interp(eta, grid, v) for v in old)
            shear, F = y[2] / cr, y[0] + 2 * (a * y[0] - f_old)
            dg = (y[4] - 2 * k / H * (1 - 1 / PR) * y[1] * y[2]) * PR / cr
            return np.array([y[1], shear, -F * shear - b * (t - y[1] ** 2) + 2 * y[1] * (a * y[1] - u_old),
                             dg, -F * dg + 2 * y[1] * (a * y[3] - g_old)])

        if not before:
            v = np.tanh(0.6 * grid)
            Y = np.array([grid * v, v, 0.6 * (1 - v**2), 1 + (gw - 1) * (1 - v), 0 * grid])
        ends = lambda A, B: np.array([A[0], A[1], B[1] - 1, A[3] - gw, B[3] - 1])
        sol = solve_bvp(rhs, ends, grid, Y, tol=1e-5, max_nodes=40000)
        if not sol.success:
            raise RuntimeError(sol.message)
        Y = sol.sol(grid)
        before.append(Y[[0, 1, 3]])
        root = np.sqrt(2 * np.exp(si))
        out.append((np.interp(si, s, x), Y[2, 0] * ri * mi * ui**2 / root, Y[4, 0] * ri * mi * ui * CP * T0 / root))
    return np.array(out).T


def crossings(x, tau):
    """First sign change to reversed flow, and the last one back to attached flow."""
    down = np.flatnonzero((tau[:-1] > 0) & (tau[1:] <= 0))
    up = np.flatnonzero((tau[:-1] <= 0) & (tau[1:] > 0))
    at = lambda i: x[i] - tau[i] * (x[i + 1] - x[i]) / (tau[i + 1] - tau[i])
    return (at(down[0]), at(up[-1])) if len(down) and len(up) else (np.nan, np.nan)


def analyse(path, c):
    x, y, p, tx, ty, q = np.genfromtxt(path, delimiter=",", skip_header=1, unpack=True)
    order = np.argsort(x)
    x, y, p, tx, ty, q = (v[order] for v in (x, y, p, tx, ty, q))
    ang = np.radians(c["angle_deg"]) * (x > c["L_m"])
    tau = tx * np.cos(ang) + ty * np.sin(ang)
    X, pr = x / c["L_m"], p / c["p_inf_Pa"]
    dT = c["T_stag_K"] - c["T_wall_K"]
    dT = dT if dT > 0.01 * c["T_stag_K"] else np.nan      # no Stanton number with the wall at stagnation temperature
    cf, ch = tau / c["q_inf_Pa"], q / (c["rho_inf_kg_m3"] * c["U_inf_m_s"] * CP * dT)
    xs, xr = crossings(X, tau)

    a, b = flat_plate(c["M"], c["T_inf_K"], c["T_wall_K"])
    integral = pr[0] * X[0] + np.concatenate([[0], np.cumsum((pr[1:] + pr[:-1]) / 2 * np.diff(X))])
    scale = pr / np.sqrt(integral / X) / np.sqrt(c["Re_L"] * X)
    cf_th = a * scale
    q_th = b * scale * c["rho_inf_kg_m3"] * c["U_inf_m_s"] * CP * c["T_inf_K"]
    ahead = (X > 0.3) & (X < 0.6 * (xs if np.isfinite(xs) else 1))
    worst = lambda v, t: float(np.abs(v[ahead] / t[ahead] - 1).max() * 100) if ahead.any() else np.nan
    xb, tau_b, q_b = boundary_layer(x, p, c, 0.6 * (xs if np.isfinite(xs) else 1) * c["L_m"])
    on_plate = lambda v: np.interp(x, xb, v, left=np.nan, right=np.nan)
    cf_bl, q_bl = on_plate(tau_b) / c["q_inf_Pa"], on_plate(q_b)
    on_ramp = X > 1                                                    # leaves out the leading-edge peak
    row = dict(separation=xs, reattachment=xr, length=xr - xs, p_max_ratio=pr[on_ramp].max(),
               q_max_W_m2=q[on_ramp].max(), cf_vs_plate_pct=worst(cf, cf_th), q_vs_plate_pct=worst(q, q_th),
               cf_vs_layer_pct=worst(cf, cf_bl), q_vs_layer_pct=worst(q, q_bl))
    return row, np.column_stack([X, pr, cf, ch, q, cf_th, q_th, cf_bl, q_bl])


def main():
    table = json.loads((FOLDER / "ramp_cases.json").read_text())
    rows = []
    for case, c in table.items():
        done = {}
        for level in LEVELS:
            path = FOLDER / "data" / f"{case}_{level}_wall.csv"
            if not path.exists():
                continue
            row, curve = analyse(path, c)
            np.savetxt(FOLDER / f"{case}_{level}_wall_nondim.csv", curve, delimiter=",", fmt="%.6e", comments="",
                       header="x_over_L,p_over_pinf,cf,ch,q_W_m2,cf_flat_plate,q_flat_plate_W_m2,"
                              "cf_boundary_layer,q_boundary_layer_W_m2")
            done[level] = row
            rows.append(dict(case=case, mesh=level, cells=c["meshes"][level]["cells"], **row))
            print(case, level, {k: round(float(v), 4) for k, v in row.items()})
        if len(done) == 3:
            for key in ("separation", "reattachment", "length", "p_max_ratio", "q_max_W_m2"):
                v = [done[level][key] for level in LEVELS]
                mono = (v[1] - v[0]) * (v[2] - v[1]) > 0
                print(f"  {key}: " + (str(gci(v, [c['meshes'][level]['cells'] for level in LEVELS])) if mono
                                      else f"not monotonic, no GCI; spread {100 * np.ptp(v) / abs(v[2]):.2f}%"))
            if case == "carter":
                for key, (lo, hi) in CARTER_PUBLISHED.items():
                    v = done["fine"][key]
                    print(f"  {key} {v:.3f}, published {lo} to {hi}: {'pass' if lo <= v <= hi else 'FAIL'}")
    if rows:
        with open(FOLDER / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
