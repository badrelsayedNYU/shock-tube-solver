# Fluent run notes: laminar Mach 4 cylinder, Re_D 1000 (in progress)

Run on 17 Dec 2026 with Ansys Fluent 2026 R1 Student: 2-D, double precision, 4 processes, no GUI, driven from PyFluent 0.45.
The case follows [SETUP.md](SETUP.md). Any deviations are listed below.

## Mesh

`python scripts/export_fluent_mesh.py --ni 160 --nj 256 --h1 0.004 --radius-m 0.005 --out cylinder_M4_160x256.msh`,
exported at commit 25c95e2 (the exporter after the c0/c1 orientation fix). The mesh has 41216 nodes and 40960 quad cells. There are 256 faces on `cylinder` and 256 on
`farfield`. It extends from x = -0.02 to 0.05 m and y = -0.035 to 0.035 m.

Fluent mesh check: passed, with no left-handed faces. Total volume is 3.769533e-03 m³, with cell volumes from 5.2156e-10 to 3.2711e-07 m³.
Minimum orthogonal quality is 0.860 and maximum aspect ratio is 29.0.

The mesh at the earlier commit e6093c3 failed the same check. Every cell had a negative volume, and every face was left-handed.

## Settings

| Item | Setting |
|---|---|
| Solver | density-based, implicit, steady |
| Flux | Roe-FDS |
| Gradients | least-squares cell-based, default limiter |
| Viscous model | laminar |
| Air | ideal gas; molecular weight 28.970253 (so R = 8314.4626 / MW = 287.0 J/(kg K)); c_p = 1004.5 J/(kg K) constant |
| Viscosity | Sutherland, three-coefficient: 1.716e-5 Pa s, 273.11 K, 110.56 K |
| Conductivity | expression `2.39406e-2*(T/273.11)^1.5*383.67/(T+110.56)` W/(m K) (see deviations) |
| Operating pressure | 0 Pa |
| `farfield` | pressure far field: p = 76.45 Pa, M = 4.0, T = 220 K, direction (1, 0) |
| `cylinder` | stationary no-slip wall, heat flux 0 (adiabatic) |
| Reference values | area 0.01 m², length 0.01 m, density 1.2108e-3 kg/m³, velocity 1189.26 m/s, pressure 76.45 Pa, temperature 220 K |
| Initialisation | standard, from the free stream (p 76.45 Pa, T 220 K, u 1189.26 m/s, v 0) |

## Iterations and wall time

| Iterations | Order | Courant number | Wall time |
|---|---|---|---|
| 1 to 200 | first | 1 | 24 s (all of 1 to 2000: 193 s) |
| 201 to 500 | first | 2 | |
| 501 to 2000 | first | 5 | |
| 2001 to 5000 | second | 5 | 292 s |
| 5001 to 9000 | second | 10 | 386 s |

That is 9000 iterations in about 14.5 min of wall time, on 4 cores.

## Convergence

- Cd was 1.473505 at the end of first order (iteration 2000). After that it read 1.440796 at 5000, 1.440316 at 7000, 1.440284 at 8000 and 1.440270 at 9000.
  Over the last 1000 iterations it stayed between 1.440266 and 1.440293.
- Final scaled residuals (Fluent normalisation) are 1.5e-5 for continuity, 1.2e-6 for x-velocity, 6.9e-6 for y-velocity and 1.4e-5 for energy.
  That is 4.8 orders down on continuity.
- At Courant 10 the residuals level off into a small steady ripple of about ±20 %. This is a limiter-type plateau, not wake shedding: Cd and the
  wake-axis velocity are steady. The run reached a steady state, so I didn't need to switch to transient.
- I confirmed the material law on the wall nodes. Viscosity matches Sutherland to 3e-7, and μ c_p / k = 0.72000 everywhere.

## Results

| Quantity | Value |
|---|---|
| Cd, pressure | 1.308772 |
| Cd, viscous | 0.131497 |
| Cd, total | 1.440270 |
| Drag force per metre span | 12.332 N (pressure 11.206, viscous 1.126) |
| Shock standoff on the stagnation line / R | 0.618, using the point where p is midway between p∞ and the normal-shock p2 (1414.3 Pa); 0.630 using the node of maximum dp/dx |
| Separation angle from the stagnation point | 158.2° on both the upper and lower halves, where the tangential wall shear changes sign |
| Recirculation length / R | 0.536, from the rear point x = R to u = 0 on the wake axis; the minimum u in the bubble is -16.6 m/s |

## Files in this folder

- `fluent_wall.csv`: wall node values: x, y, pressure, x and y wall shear, skin-friction coefficient (Fluent's own, based on the reference values) and temperature.
- `fluent_axis.csv`: node values on the y = 0 iso-surface (the stagnation line and the wake axis): x, y, pressure, x-velocity, Mach number and temperature.
- `fluent_field.csv`: cell-centre x, y, Mach number, pressure, density, x and y velocity, and temperature for all 40960 cells.
- `fluent_drag.txt`: the force report, the Cd history at key iterations, the final residuals and the derived quantities above.
- `fluent_residuals.png`: the residual and Cd history.
- `fluent_mach.png`: the Mach field with streamlines, plotted from `fluent_field.csv` by `scripts/cylinder_ns.py --figures`.

The case and data files (`cyl_M4_1st.cas/dat.h5`, `cyl_M4_2nd.cas/dat.h5`), the Fluent transcript and the PyFluent scripts are kept on the
desktop in `D:\ANSYS Hub\CFD\ShockTubeSolver_cylinder_M4`. None of them are in git.

## Deviations from SETUP.md

1. **Conductivity.** Fluent 2026 R1 has no Sutherland option for thermal conductivity; its options are value, piecewise-linear, polynomial and kinetic theory.
   I entered the Sutherland law as a Fluent expression with the same k0, T0 and S. The Prandtl number was checked as 0.72000.
2. **Field CSV.** Fluent's ASCII export doesn't offer the cell zone as a surface. So `fluent_field.csv` was written from Fluent's cell
   solution variables through PyFluent (centroid, p, ρ, u, v, T). Mach number was computed as |u| / sqrt(1.4 · 287 · T), which matches Fluent's
   own value for this gas.
3. **Axis CSV.** The axis values come from a y = 0 iso-surface on `fluid`, as node values. They are not on a line surface.
4. **Mach picture.** Fluent ran without a GUI, so the Mach contour is a matplotlib plot of the exported field, not a Fluent screenshot.
5. **Iteration plan.** First order ran for 2000 iterations with the Courant number raised from 1 to 5. Second order ran 3000 iterations at Courant 5, then 4000 at 10.
