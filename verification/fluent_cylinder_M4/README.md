# Verification: laminar Mach 4 cylinder against Ansys Fluent

This folder checks the Navier–Stokes solver `shocktube.ns2d` against Ansys Fluent 2026 R1 (Student) on the same case and the same mesh:
a circular cylinder in a Mach 4 free stream at Re_D = 1000 (laminar, adiabatic no-slip wall, Sutherland viscosity, Pr = 0.72, T∞ = 220 K).

- [SETUP.md](SETUP.md): the case as specified before the Fluent run.
- [RUN_NOTES.md](RUN_NOTES.md): how Fluent was run, its settings and convergence, and the exported files.
- `cf_from_fluent_field.csv`: skin friction recomputed from Fluent's own velocity field (see below), written by `scripts/cf_from_fluent_field.py`.

Fluent ran on the solver's medium O-grid (160 × 256 cells), exported with `scripts/export_fluent_mesh.py`, so both codes solve on identical cells.

## Grid study and comparison

Lengths in units of the cylinder radius R. Angles are measured from the stagnation point.

| Case | Cells | Standoff Δ/R | Separation (deg) | Recirculation L/R | C_d | C_d pressure | C_d friction |
|---|---|---|---|---|---|---|---|
| This solver, coarse | 20453 | 0.617 | 158.4 | 0.526 | 1.437 | 1.306 | 0.131 |
| This solver, medium | 40960 | 0.619 | 158.1 | 0.539 | 1.440 | 1.309 | 0.131 |
| This solver, fine | 81812 | 0.619 | 158.1 | 0.545 | 1.441 | 1.310 | 0.131 |
| Fluent, medium mesh | 40960 | 0.618 | 158.2 | 0.536 | 1.440 | 1.309 | 0.131 |

The grids refine by √2 in each direction. Standoff, separation angle and drag change by less than 0.3 % from medium to fine. The recirculation length is the slowest quantity to converge (0.526, 0.539, 0.545), and its Richardson estimate is about 0.55 R.

On the same mesh, this solver and Fluent agree as follows:
- **Shock standoff:** within 0.2 %.
- **Separation angle:** within 0.1°.
- **Recirculation length:** within 0.6 %.
- **Pressure drag:** to three decimals.
- **Friction drag:** within 0.2 %.
- **Total drag:** within 0.1 %.

The Euler solution on the same grid has a standoff of 0.540 R, against 0.517 from Billig's inviscid correlation. Viscosity thickens the shock layer at this Reynolds number, which moves the bow shock out to 0.62 R.

The full table, with iteration counts and run times, is in [results/ns_cylinder/summary.md](../../results/ns_cylinder/summary.md). The figures are `figures/ns_cylinder_*.png`.

## Skin friction

The skin friction follows the values Fluent reports to within 0.7 % between 30° and 110°, where it is largest, and to within 0.6 % of its peak value at every angle.

`scripts/cf_from_fluent_field.py` makes a second check. It takes Fluent's own first-cell velocity and temperature and applies this solver's wall-shear formula, τ = μ(T) u_t / d_n, where d_n is the distance from the wall to the first cell centre along the wall normal:

| Angle (deg) | C_f, this solver | C_f from Fluent's velocity field | C_f as Fluent reports it |
|---|---|---|---|
| 10 | 0.0311 | 0.0311 | 0.0310 |
| 30 | 0.0787 | 0.0783 | 0.0782 |
| 55 | 0.1020 | 0.1023 | 0.1021 |
| 90 | 0.0794 | 0.0793 | 0.0792 |
| 130 | 0.0361 | 0.0360 | 0.0360 |
| 150 | 0.0086 | 0.0086 | 0.0087 |
| **Friction C_d** | **0.1313** | **0.1313** | **0.1312** |

The last row integrates C_f round the wall. Fluent's own force report gives 0.1315.

**Correction.** Earlier versions of this page gave a friction C_d of 0.118, 11 % below Fluent's, and put the gap down to how Fluent evaluates wall shear. The error was in this solver's post-processing. `wall_distributions` divided by the straight-line distance from the wall face to the first cell centre instead of the distance along the wall normal. The grid lines lean up to 30° from the normal, so C_f came out up to 13 % low. `cf_from_fluent_field.py` used the same distance, so it repeated the error instead of exposing it. The flow solution was not affected, because the solver's viscous flux already used the normal distance. `tests/test_ns2d.py` now checks that C_f equals the wall shear in that flux.

## Reproducing

```bash
python scripts/cylinder_ns.py --run medium     # also coarse, fine, euler (hours: see results/ns_cylinder/summary.md)
python scripts/cylinder_ns.py --figures        # tables and figures from results/ns_cylinder/*.npz
python scripts/cf_from_fluent_field.py         # the skin-friction check above
```

Run notes:
- **Coarse grid:** it stopped at its 200,000-iteration cap without meeting the steady-state test. Over its last 20,000 iterations it settled into a small oscillation: C_d varying by 0.004, standoff 0.615 to 0.617 R, L/R 0.523 to 0.527, and separation steady at 158.4°. The table gives its final values.
- **C_d histories:** the `*_monitor.csv` files (and the histories inside the `.npz` files) were logged during the runs, before the skin-friction correction above, so their C_d is about 0.013 too low. The tables are computed from the saved fields and are correct.
- **Fine grid:** the run was restarted once from its checkpoint, at iteration 358,000. The residual plot marks the restart.
- **Where the files are:** the Fluent case and data files are not in git. They are kept on the author's desktop (see RUN_NOTES.md).
