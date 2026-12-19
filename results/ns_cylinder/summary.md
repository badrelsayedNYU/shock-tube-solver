# Laminar Mach 4 flow round a circular cylinder, Re_D = 1000

Navier-Stokes solver `shocktube.ns2d` on three grids, the Euler solution on the medium grid, and Ansys Fluent 2026 R1 (laminar, density-based, Roe-FDS) on the medium grid. Lengths in units of the cylinder radius R; angles from the stagnation point.

| Case | Cells | Standoff Δ/R | Separation (deg) | Recirculation L/R | C_d | C_d pressure | C_d friction | Iterations | Time (min) |
|---|---|---|---|---|---|---|---|---|---|
| Euler, medium | 40960 | 0.540 | - | 0.513 | 1.304 | 1.304 | 0.000 | 4000 | 12 |
| Navier-Stokes, coarse | 20453 | 0.617 | 158.4 | 0.526 | 1.424 | 1.306 | 0.118 | 200000 | 216 |
| Navier-Stokes, medium | 40960 | 0.619 | 158.1 | 0.539 | 1.427 | 1.309 | 0.118 | 194500 | 487 |
| Navier-Stokes, fine | 81812 | 0.619 | 158.1 | 0.545 | 1.428 | 1.310 | 0.118 | 368500 | 1382 |
| Fluent, medium mesh | 40960 | 0.618 | 158.2 | 0.536 | 1.440 | 1.309 | 0.131 | 9000 | 15 |

Billig (1967) standoff correlation (inviscid): 0.517.
