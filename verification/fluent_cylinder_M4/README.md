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
| This solver, coarse | 20453 | 0.617 | 158.4 | 0.526 | 1.424 | 1.306 | 0.118 |
| This solver, medium | 40960 | 0.619 | 158.1 | 0.539 | 1.427 | 1.309 | 0.118 |
| This solver, fine | 81812 | 0.619 | 158.1 | 0.545 | 1.428 | 1.310 | 0.118 |
| Fluent, medium mesh | 40960 | 0.618 | 158.2 | 0.536 | 1.440 | 1.309 | 0.131 |

The grids refine by √2 in each direction. Standoff, separation angle and drag change by less than 0.3 % from medium to fine. The recirculation length is the slowest quantity to converge (0.526, 0.539, 0.545), and its Richardson estimate is about 0.55 R.

On the same mesh, this solver and Fluent agree as follows:
- **Shock standoff:** within 0.2 %.
- **Separation angle:** within 0.1°.
- **Recirculation length:** within 0.6 %.
- **Pressure drag:** to three decimals.
- **Total drag:** within 0.9 %.

The Euler solution on the same grid has a standoff of 0.540 R, against 0.517 from Billig's inviscid correlation. Viscosity thickens the shock layer at this Reynolds number, which moves the bow shock out to 0.62 R.

The full table, with iteration counts and run times, is in [results/ns_cylinder/summary.md](../../results/ns_cylinder/summary.md). The figures are `figures/ns_cylinder_*.png`.

## Skin friction: why Fluent reports about 11 % more friction drag

The one quantity that differs is skin friction. Fluent's reported wall shear is higher than this solver's between about 30° and 110°, by up to 15 % at the peak. Its integrated friction drag is 0.131, against 0.118 here.

The two flow solutions themselves agree. On the shared mesh:
- the wall temperatures match within 0.3 % at every angle, so the viscosity at the wall is the same;
- the near-wall tangential velocities in Fluent's exported cell field match this solver's, cell by cell, within about 0.2 %.

`scripts/cf_from_fluent_field.py` takes Fluent's own first-cell velocity and temperature and applies this solver's wall-shear formula, τ = μ(T) u_t / d_n:

| Angle (deg) | C_f, this solver | C_f from Fluent's velocity field | C_f as Fluent reports it |
|---|---|---|---|
| 10 | 0.0307 | 0.0306 | 0.0310 |
| 30 | 0.0720 | 0.0716 | 0.0782 |
| 55 | 0.0884 | 0.0886 | 0.1021 |
| 90 | 0.0709 | 0.0709 | 0.0792 |
| 130 | 0.0347 | 0.0346 | 0.0360 |
| 150 | 0.0085 | 0.0085 | 0.0087 |
| **Friction C_d** | **0.1179** | **0.1179** | **0.1312** |

Fluent's own velocity field therefore gives this solver's skin friction and friction drag to within 0.5 %.

The gap therefore lies in how Fluent evaluates the wall shear it reports, not in the flow. The most likely cause is Fluent's own wall-gradient reconstruction (least-squares, cell-based), combined with the node averaging in the exported wall values. On this stretched O-grid, that need not equal the plain first-cell difference.

A second-order wall gradient in this solver changes its C_f by under 1 %, and C_f does not move across the three grids. The difference is therefore not a resolution error on this side either.

**Status:** the flow solutions agree. The exact formula behind Fluent's reported wall shear on this mesh has not been reproduced, so the cause above is a likely explanation, not a confirmed one.

## Reproducing

```bash
python scripts/cylinder_ns.py --run medium     # also coarse, fine, euler (hours: see results/ns_cylinder/summary.md)
python scripts/cylinder_ns.py --figures        # tables and figures from results/ns_cylinder/*.npz
python scripts/cf_from_fluent_field.py         # the skin-friction check above
```

Run notes:
- **Coarse grid:** it stopped at its 200,000-iteration cap without meeting the steady-state test. Over its last 20,000 iterations it settled into a small oscillation: C_d 1.423 to 1.426, standoff 0.615 to 0.617 R, L/R 0.523 to 0.527, and separation steady at 158.4°. The table gives its final values.
- **Fine grid:** the run was restarted once from its checkpoint, at iteration 358,000. The residual plot marks the restart.
- **Where the files are:** the Fluent case and data files are not in git. They are kept on the author's desktop (see RUN_NOTES.md).
