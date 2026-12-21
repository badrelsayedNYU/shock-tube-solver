"""Euler shock standoff at M = 2-4 from two independent code paths, with three detection rules.

    python scripts/standoff_check.py                 # all five runs in parallel, about 1 h
    python scripts/standoff_check.py ns2d:2 ns2d:3   # selected runs
    python scripts/standoff_check.py --table         # table from the cached runs only

Code paths: blunt2d (windward half, free-stream outer arc, supersonic outflow at x = 0, HLL) on the
96 x 144 sweep grid, and ns2d in Euler mode (full O-grid, characteristic outer boundary,
HLLC/HLL hybrid) on the medium Navier-Stokes grid. Detection rules on the stagnation line:
pressure midpoint (the rule used everywhere else in this repo), density midpoint, and the location
of the steepest pressure gradient. Steady: blunt2d met its residual target; ns2d's standoff moved
by less than 1e-4 R over 3000 iterations. Writes results/standoff_check.md.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shocktube import blunt2d as b   # noqa: E402
from shocktube import ns2d as n      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G = b.GAMMA


def rules(r, rho, p, M):
    """Standoff by the three rules, from stagnation-line data ordered from the wall outward."""
    def midpoint(q, q_inf, q_shock):
        mid = 0.5 * (q_inf + q_shock)
        for i in range(len(r) - 1, 0, -1):
            if q[i] < mid <= q[i - 1]:
                return r[i] + (mid - q[i]) * (r[i - 1] - r[i]) / (q[i - 1] - q[i]) - 1.0
        return np.nan
    rho_ratio = (G + 1) * M**2 / ((G - 1) * M**2 + 2)
    dp = np.diff(p) / np.diff(r)
    k = int(np.argmin(dp))                    # pressure falls outward across the shock
    return dict(pressure=midpoint(p, 1 / G, b.normal_shock_pressure_ratio(M) / G),
                density=midpoint(rho, 1.0, rho_ratio),
                gradient=0.5 * (r[k] + r[k + 1]) - 1.0)


def run(case):
    code, M = case
    if code == "blunt2d":
        import blunt_body
        res, _ = blunt_body.run(M, 96, 144)
        r, W = b.stagnation_line(res)
        cells, its, conv = 96 * 144, res.iterations, res.converged
    else:
        import cylinder_ns as cn
        grid = n.make_full_grid(**cn.GRIDS["medium"])
        # stop when the standoff has moved by less than 1e-4 R over the last 3000 iterations
        hist = []

        def steady(rr):
            try:
                hist.append(n.shock_standoff(rr))
            except RuntimeError:
                hist.append(np.nan)
            return rr.iterations > 4000 and len(hist) >= 7 and np.ptp(hist[-7:]) < 1e-4
        res = n.solve(n.Gas(M, None), grid, max_iters=20000, tol=1e-8, first_order_iters=1500,
                      monitor_every=500, callback=steady)
        x, y, W = n._ray(res, 0.0)
        r = np.hypot(x, y)
        cells, its, conv = grid.shape[0] * grid.shape[1], res.iterations, res.converged
    out = dict(code=code, M=M, cells=cells, iterations=int(its), converged=bool(conv), **rules(r, W[0], W[3], M))
    print(out, flush=True)
    return out


def main():
    """Arguments: cases as code:M (default: all five), run in parallel. Each result is cached in
    results/cache/ (git-ignored) and the table is rebuilt from every cached case."""
    import json
    cache = ROOT / "results" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:] or ["ns2d:2", "ns2d:3", "ns2d:4", "blunt2d:2", "blunt2d:3"]
    cases = [(a.split(":")[0], float(a.split(":")[1])) for a in args if a != "--table"]
    if cases:
        with Pool(len(cases)) as pool:
            for row in pool.map(run, cases):
                (cache / f"standoff_{row['code']}_M{row['M']:g}.json").write_text(json.dumps(row))
    rows = [json.loads(f.read_text()) for f in cache.glob("standoff_*.json")]
    out = ["# Euler standoff: two code paths, three detection rules", "",
           "Δ/R on the stagnation line. blunt2d: 96 x 144 windward-half grid, HLL. ns2d (Euler mode): "
           "medium full O-grid (160 x 256), characteristic outer boundary, HLLC/HLL hybrid. Rules: "
           "midpoint of the free-stream and normal-shock pressure (used elsewhere in this repo), "
           "midpoint of the density jump, and the steepest pressure gradient.", "",
           "| M∞ | Code | Pressure midpoint | Density midpoint | Steepest gradient | Billig | Pressure rule vs Billig | Iterations | Steady |",
           "|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(rows, key=lambda d: (d["M"], d["code"])):
        dB = b.billig_standoff(row["M"])
        out.append(f"| {row['M']:g} | {row['code']} | {row['pressure']:.4f} | {row['density']:.4f} | "
                   f"{row['gradient']:.4f} | {dB:.4f} | {100 * (row['pressure'] / dB - 1):+.1f}% | "
                   f"{row['iterations']} | {'yes' if row['converged'] else 'no'} |")
    (ROOT / "results" / "standoff_check.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
