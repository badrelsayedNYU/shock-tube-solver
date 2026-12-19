# Fluent cross-check: laminar Mach 4 flow round a circular cylinder (in progress)

Independent check of `shocktube.ns2d` with Ansys Fluent 2026 R1 (Student), on the same mesh.

## Case

| Quantity | Value |
|---|---|
| Free-stream Mach number | 4.0 |
| Reynolds number on the diameter, Re_D | 1000 |
| Cylinder diameter D | 0.01 m (R = 0.005 m) |
| Static temperature T∞ | 220 K |
| Static pressure p∞ | 76.45 Pa (absolute; operating pressure 0) |
| Density ρ∞ | 1.2108e-3 kg/m³ |
| Velocity U∞ | 1189.26 m/s (a∞ = 297.32 m/s) |
| Dynamic pressure q∞ | 856.25 Pa |
| Gas | air, ideal gas, R = 287.0 J/(kg K), γ = 1.4, c_p = 1004.5 J/(kg K) constant |
| Viscosity | Sutherland, three-coefficient: μ0 = 1.716e-5 Pa s, T0 = 273.11 K, S = 110.56 K |
| Conductivity | Sutherland with the same T0, S and k0 = 2.39406e-2 W/(m K), so Pr = 0.72 exactly |
| Wall | no-slip, adiabatic (zero heat flux) |
| Outer boundary | pressure-far-field, M = 4, p = 76.45 Pa, T = 220 K, flow along +x |
| Viscous model | laminar (no turbulence model) |

## Mesh

Written by `scripts/export_fluent_mesh.py` from the solver's own O-grid (ASCII .msh, metres):

```
python scripts/export_fluent_mesh.py --ni 160 --nj 256 --h1 0.004 --radius-m 0.005 --out cylinder_M4_160x256.msh
```

Zones: `cylinder` (wall), `farfield` (pressure-far-field), `fluid`. Run Fluent's mesh check after
reading; each face lists its c0 cell to the left of n0 -> n1, as Fluent expects (positive cell volumes).

## Solver settings

Density-based, implicit, steady; Roe-FDS or AUSM flux, second-order upwind; least-squares
gradients. Start first order with a low Courant number (~1 to 5), raise it as the shock settles,
then switch to second order. Converge until the drag coefficient and the stagnation-line standoff
stop changing (residuals at least 4 orders down).

Reference values for coefficients: area 0.01 m² per metre span (length = D = 0.01 m, depth 1 m),
density 1.2108e-3, velocity 1189.26, pressure 76.45 (so Cp = (p - p∞) / q∞).

## Outputs to export (ASCII, into this folder)

- `fluent_wall.csv`: along the `cylinder` wall: x, y, pressure, wall shear stress (x and y),
  skin-friction coefficient, temperature.
- `fluent_axis.csv`: values along y = 0 (both the stagnation line and the wake axis): x, pressure,
  x-velocity, Mach number, temperature.
- `fluent_field.csv`: cell-centre x, y, Mach number, pressure, density, x/y velocity, temperature.
- `fluent_drag.txt`: drag coefficient (pressure + viscous parts), residual history summary.
- `fluent_residuals.png` and a Mach contour screenshot for the record.

Case and data files stay on the desktop (D:\ANSYS Hub\CFD\ShockTubeSolver_cylinder_M4), not in git.
