"""Grid convergence index (GCI) for the three-grid studies, after Celik et al. (2008).

    python scripts/gci.py        # writes results/ns_cylinder/gci.md and results/blunt_gci.md

Navier-Stokes (laminar M = 4, Re_D = 1000): reads the saved coarse/medium/fine results through
cylinder_ns.load()/metrics(); no new runs are needed. The iterative uncertainty of each grid is the
spread (max - min) of the monitored quantity over its last 10 000 iterations (monitor CSVs).
Euler standoff (M = 3): reads results/blunt_grid_study.csv, written by blunt_body.py.

Celik, Ghia, Roache, Freitas, Coleman, Raad, "Procedure for estimation and reporting of uncertainty
due to discretization in CFD applications", J. Fluids Eng. 130, 078001 (2008).
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
FS = 1.25          # safety factor for a three-grid study
P_FORMAL = 2.0


def gci(phi, cells, dim=2, p_cap=P_FORMAL):
    """phi, cells: (coarse, medium, fine). Returns a dict with the refinement ratios, observed
    order p (capped at p_cap when higher), the
    Richardson-extrapolated value, the fine-grid GCI as a fraction of phi_fine, and whether the
    convergence is monotone."""
    p3, p2, p1 = map(float, phi)
    N3, N2, N1 = map(float, cells)
    r21, r32 = (N1 / N2) ** (1 / dim), (N2 / N3) ** (1 / dim)
    e21, e32 = p2 - p1, p3 - p2
    if e21 == 0.0:
        return dict(r21=r21, r32=r32, p=np.inf, p_used=p_cap, ext=p1, gci=0.0, monotone=True)
    s = np.sign(e32 / e21)
    p = 2.0
    for _ in range(200):     # fixed-point iteration for p (Celik eq. 3)
        q = np.log((r21**p - s) / (r32**p - s))
        p_new = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
        if abs(p_new - p) < 1e-10:
            break
        p = p_new
    p_used = float(min(p, p_cap))
    ext = (r21**p_used * p1 - p2) / (r21**p_used - 1.0)
    ea21 = abs((p1 - p2) / p1)
    return dict(r21=r21, r32=r32, p=float(p), p_used=p_used, ext=float(ext),
                gci=float(FS * ea21 / (r21**p_used - 1.0)), monotone=bool(s > 0))


def iterative_spread(monitor_csv, column, window=20):
    """max - min of one monitor column over its last `window` rows (500 iterations apart)."""
    rows = list(csv.reader(open(monitor_csv)))
    vals = np.array([float(r[column]) for r in rows[-window:]])
    return float(np.ptp(vals))


def ns_table():
    import cylinder_ns as cn
    names = ("coarse", "medium", "fine")
    m = {k: cn.metrics(cn.load(k)) for k in names}
    cells = [m[k]["cells"] for k in names]
    # monitor CSV columns: it, cd, separation, Lr, standoff, H_max, residual
    cols = {"cd": 1, "separation": 2, "Lr": 3, "standoff": 4}
    rows = [("C_d", "cd", 4), ("C_d pressure", "cd_p", 4), ("C_d friction", "cd_f", 4),
            ("Standoff Δ/R", "standoff", 4), ("Separation (deg)", "separation", 2),
            ("Recirculation L/R", "Lr", 4), ("p₀/p∞", "p0", 3)]
    g0 = gci([m[k]["cd"] for k in names], cells)
    out = ["# GCI for the laminar Mach 4 cylinder (Re_D = 1000)", "",
           f"Celik et al. (2008), safety factor {FS}, refinement ratios from cell counts "
           f"(r21 = {g0['r21']:.3f}, r32 = {g0['r32']:.3f}). The observed order p is capped at the "
           f"formal order {P_FORMAL:g} when it comes out higher. GCI is the fine-grid uncertainty "
           "band. Iterative spread: max - min over the last 10 000 iterations of each run "
           "(from the monitor files; '-' where the quantity is not monitored).", "",
           "| Quantity | Coarse | Medium | Fine | Observed p | Extrapolated | GCI (fine) | ± (fine) | Iterative spread c / m / f |",
           "|---|---|---|---|---|---|---|---|---|"]
    for label, key, nd in rows:
        phi = [m[k][key] for k in names]
        g = gci(phi, cells)
        if key in cols:
            sp = " / ".join(f"{iterative_spread(cn.RES / f'{k}_monitor.csv', cols[key]):.{nd}f}" for k in names)
        else:
            sp = "-"
        p_txt = f"{g['p']:.2f}" + ("" if g["p"] <= P_FORMAL else f" (capped {P_FORMAL:g})") + \
                ("" if g["monotone"] else ", oscillatory")
        out.append(f"| {label} | {phi[0]:.{nd}f} | {phi[1]:.{nd}f} | {phi[2]:.{nd}f} | {p_txt} | "
                   f"{g['ext']:.{nd}f} | {100 * g['gci']:.2f}% | {g['gci'] * abs(phi[2]):.{nd}f} | {sp} |")
    out += ["", "The coarse run stopped at its 200 000-iteration cap (density residual about 8e-3), so "
            "its iterative spread is of the same size as the coarse-medium difference for C_d; the "
            "medium and fine runs met the steady-state test on C_d, separation and L/R. The fine run's "
            "stored residual history is normalised per restart, so its final value is not comparable "
            "with the other two.", ""]
    path = cn.RES / "gci.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


def euler_table():
    path = ROOT / "results" / "blunt_grid_study.csv"
    if not path.exists():
        print(f"{path} not found: run scripts/blunt_body.py first")
        return
    rows = list(csv.DictReader(open(path)))
    cells = [int(r["Ni"]) * int(r["Nj"]) for r in rows]
    out = ["# GCI for the Euler standoff and stagnation pressure, M = 3", "",
           f"Celik et al. (2008), safety factor {FS}, three grids refined by 2 in each direction, "
           "p capped at 2. Raw values from results/blunt_grid_study.csv.", "",
           "| Quantity | " + " | ".join(f"{r['Ni']} x {r['Nj']}" for r in rows) +
           " | Observed p | Extrapolated | GCI (fine) |", "|---|---|---|---|---|---|---|"]
    for label, key in (("Standoff Δ/R", "standoff"), ("p₀/p∞", "p0")):
        phi = [float(r[key]) for r in rows]
        g = gci(phi, cells)
        p_txt = f"{g['p']:.2f}" + ("" if g["p"] <= P_FORMAL else f" (capped {P_FORMAL:g})") + \
                ("" if g["monotone"] else ", oscillatory")
        out.append(f"| {label} | " + " | ".join(f"{v:.5f}" for v in phi) +
                   f" | {p_txt} | {g['ext']:.5f} | {100 * g['gci']:.2f}% |")
    (ROOT / "results" / "blunt_gci.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    ns_table()
    euler_table()
