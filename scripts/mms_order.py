"""Manufactured-solution order-of-accuracy study for the 2D Euler and Navier-Stokes operators.

    python scripts/mms_order.py      # about 15 min on one core (the no-slip wall case is slow)

Runs the same cases as tests/test_mms_blunt2d.py and tests/test_mms_ns2d.py, with the wall case on
three grids, and writes results/mms_order.md.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from shocktube import mms, ns2d as n            # noqa: E402
import test_mms_blunt2d as tb                   # noqa: E402
import test_mms_ns2d as tn                      # noqa: E402

CASES = [
    ("blunt2d Euler, first order (no limiter), uniform polar grid", lambda: tb.mms_errors("none", 1.0),
     [f"{a} x {c}" for a, c in tb.GRIDS]),
    ("blunt2d Euler, van Leer, uniform polar grid", lambda: tb.mms_errors("vanleer", 1.0),
     [f"{a} x {c}" for a, c in tb.GRIDS]),
    ("blunt2d Euler, van Leer, stretched polar grid", lambda: tb.mms_errors("vanleer", 1.08),
     [f"{a} x {c}" for a, c in tb.GRIDS]),
    ("ns2d Navier-Stokes Re = 100, exact boundaries, full O-grid with seam",
     lambda: tn.mms_errors(mms.euler_field, [(6, 24), (12, 48), (24, 96)], n.Gas(2.0, 100.0), False),
     ["6 x 24", "12 x 48", "24 x 96"]),
    ("ns2d Navier-Stokes Re = 100, solver's no-slip adiabatic wall",
     lambda: tn.mms_errors(mms.wall_field, [(8, 32), (16, 64), (32, 128)], n.Gas(2.0, 100.0), True),
     ["8 x 32", "16 x 64", "32 x 128"]),
]


def main():
    out = ["# Manufactured-solution order of accuracy", "",
           "Density error at the cell centres against the manufactured field, after marching to a "
           "steady state (density residual below 1e-10). Each grid halves the spacing of the one "
           "before. Observed order p = log(e_coarse / e_fine) / log 2 for the last two grids "
           "(the first pair in brackets). Formal order: 1 without a limiter, 2 with MUSCL. Van Leer "
           "clips smooth extrema, so the max norm converges more slowly than L1 and L2.", "",
           "| Case | Grids | L1 error (finest) | p (L1) | L2 error (finest) | p (L2) | p (max) |",
           "|---|---|---|---|---|---|---|"]
    for label, run, grids in CASES:
        e = run()
        h = 0.5 ** np.arange(len(e))
        p = [mms.observed_orders(h, e[:, k]) for k in range(3)]
        fmt = lambda q: f"{q[-1]:.2f} ({q[0]:.2f})"
        out.append(f"| {label} | {', '.join(grids)} | {e[-1, 0]:.2e} | {fmt(p[0])} | {e[-1, 1]:.2e} | "
                   f"{fmt(p[1])} | {fmt(p[2])} |")
        print(out[-1], flush=True)
    (ROOT / "results" / "mms_order.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
