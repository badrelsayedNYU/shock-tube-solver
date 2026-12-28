# Laminar compression ramps in Ansys Fluent (in progress)

Can Fluent predict laminar shock-induced separation, and what should `shocktube.ns2d` match once it has a ramp grid?
The Mach 3 runs are finished; the Mach 14.1 runs are still settling. This file fixed the setup before the runs.

## Mach 3 results (in progress)

![Mach 3 wall pressure and skin friction against Carter](carter_wall.png)

| Check | Result | |
|---|---|---|
| Separation, published 0.84 to 0.89 | 0.865 L | pass |
| Reattachment, published 1.13 to 1.22 | 1.185 L | pass |
| Mesh effect on both points, coarse to fine | below 0.001 L, as small as the drift left in the runs, so no order or GCI is quoted | pass |
| Skin friction ahead of the ramp within 5 % of flat-plate theory | 10.3 % above | **fail** |
| Heat flux ahead of the ramp within 5 % of flat-plate theory | 2.7 % | pass |

The skin-friction check fails because the theory was too simple, not because of the mesh or the solver. The wall pressure falls along the plate, and
flat-plate theory leaves out what that does to the friction. Marching the laminar boundary-layer equations with Fluent's own wall pressure agrees
with Fluent within 1.1 % in skin friction and 0.9 % in heat flux over the same stretch (0.3 L to 0.52 L).

![Skin friction ahead of the ramp against the two theories](carter_plate_check.png)

- On the ramp, Carter's pressure is up to 7 % above Fluent's. Fluent's peak, 2.066 p∞, is within 1 % of the inviscid wedge value, 2.054 p∞.
- The wall is hotter than the flow next to it, so heat leaves the wall everywhere: 117.1 W per metre of width in total.
- The energy balance misses by 1.4 % of the wall heat on every mesh. The cause isn't known.

## Cases

| Quantity | `carter` | `holden` |
|---|---|---|
| Published by | Carter, [NASA TR R-385](https://ntrs.nasa.gov/api/citations/19720019661/downloads/19720019661.pdf) (computation) | Holden and Moselle, [ARL 70-0002](https://apps.dtic.mil/sti/pdfs/AD0706135.pdf) (experiment) |
| Mach number | 3.0 | 14.1 |
| Ramp angle | 10° | 18° |
| Re_L, on the plate length L | 16,800 | 1.04e5 |
| Plate length L | 0.061 m | 0.439 m |
| Free-stream temperature | 216.7 K | 72.2 K |
| Wall temperature | 606.7 K (free-stream stagnation temperature) | 297.2 K |
| Free-stream pressure | 275.124 Pa | 10.0090 Pa |
| Free-stream speed | 885.229 m/s | 2401.56 m/s |
| Free-stream density | 4.42372e-3 kg/m³ | 4.83025e-4 kg/m³ |
| Dynamic pressure | 1733.28 Pa | 1392.92 Pa |
| Outlet pressure (inviscid wedge) | 565.238 Pa | 342.638 Pa |

Pressure and density follow from M, T, Re_L and L. `ramp_cases.json` holds every value in full.

## Assumptions

- Carter's report gives Re_L but no plate length. L = 2.4 in (0.061 m) and T = 390 °R are the values
  [Hung and MacCormack (1976)](https://ntrs.nasa.gov/api/citations/19980193210/downloads/19980193210.pdf) list for the same case. L doesn't change the non-dimensional result.
- The `holden` conditions are those Hung and MacCormack list for the experiment (page 478): M = 14.1, Re_L = 1.04e5, T = 130 °R, wall 535 °R, L = 1.44 ft.
  Their free-stream speed, 7,880 ft/s, matches the one here within 0.02 %. I could not open the experimental report itself, because the DTIC server refuses the download.
- Air is a calorically perfect gas (γ = 1.4, c_p = 1004.5 J/(kg K)). At Mach 14.1 the stagnation temperature is 2943 K for this gas.
- The flow is 2D, laminar and steady. The experiment has a finite span.

## Meshes

```
python scripts/export_ramp_mesh.py --out-dir <folder>
```

| Mesh | Cells | Along the wall × normal |
|---|---|---|
| coarse | 37,500 | 300 × 125 |
| medium | 75,225 | 425 × 177 |
| fine | 150,000 | 600 × 250 |

All are far below the Student limit of 1,048,576 cells. One stretching law per case is sampled at three densities, so the
refinement is uniform (ratio 1.41 per step). x runs from -0.10 to 2.0 L (`carter`) and -0.077 to 1.859 L (`holden`, Hung and MacCormack's extent).

Zones: `farfield` (inlet and top), `upstream` (symmetry), `plate` and `ramp` (walls), `outlet`, `fluid`.

## Solver settings

- 2D, double precision, density-based implicit, steady, laminar, energy on. Operating pressure 0 Pa.
- Flux: AUSM for both cases. Roe-FDS gave a false lopsided nose heat flux on the medium cylinder mesh.
- Least-squares gradients; second-order upwind after the first-order start.
- Air as in [the cylinder case](../fluent_cylinder_M4/SETUP.md): R = 287.0 J/(kg K), Sutherland viscosity, conductivity expression for Pr = 0.72.
- `farfield`: pressure far field at the free stream, flow along +x. `plate` and `ramp`: no slip, fixed wall temperature.
- `outlet`: pressure outlet at the inviscid wedge pressure, which acts only where the boundary layer is subsonic. Backflow temperature: the wall temperature.
- Start from the free stream. First order to 2,000 iterations at Courant 1, 2, 5; then second order at Courant 5, then 10. For `holden` start at Courant 0.5.

## Done when

- The separation and reattachment points move less than 0.001 L over the last 2,000 iterations, and total wall heat (`holden`) and drag change less than 0.1 %.
- The top boundary still holds the free stream (no shock reaches it).

## Acceptance checks

- `carter`: separation at x/L = 0.84 to 0.89 and reattachment at 1.13 to 1.22, the range of six computations in Table 7 of [Vila-Pérez et al. (2020)](https://arxiv.org/pdf/2009.06396).
  Both are where the skin friction changes sign. Carter's own figures disagree on reattachment: skin friction crosses zero at about 1.22 (Fig. 19), but the
  pressure plot marks it at about 1.31 (Fig. 17). The table and this check use the zero crossing.
- Grid uncertainty (GCI) of the separation length 5 % or less.
- Skin friction and heat flux ahead of the interaction within 5 % of flat-plate theory scaled with the run's own wall pressure.
- `holden`: wall pressure, skin friction and heat flux plotted against the measured data as replotted in Fig. 7 of Hung and MacCormack, with the digitizing error stated.
  `holden_18deg_measured.csv` holds those points, converted to p/p∞, c_f = τ/(½ρu²) and C_H, against distance along the wall. Reading error: about ±2 pixels, or
  0.007 L, 3 % in pressure, 3.5 % in heat transfer and 7e-5 in c_f. The scan is slightly tilted, so pressures on the ramp may read up to 6 % low.
  The figure's coefficients carry no ½: c_f = τ/(ρu²), as the paper says, and C_p = p/(ρu²). The paper's text prints a ½ for C_p, but only the form without it puts
  the figure's free-stream line at p/p∞ = 1.

## Published curves

`carter_10deg_published.csv` holds Carter's 10° curves traced from the scans of his Figs. 17 and 19. Reading error: about ±2 pixels, or 0.003 L,
0.004 in p/p∞ and 4e-5 in c_f. Stretches where his curves run into each other are left out.

## Outputs

`data/<case>_<level>_wall.csv`, wall faces of `plate` and `ramp`: x_m, y_m, p_Pa, tau_x_Pa, tau_y_Pa, q_W_m2 (positive into the wall).
`scripts/ramp_from_fluent.py` turns them into separation length, wall curves, the flat-plate check and the grid study, and
`scripts/ramp_figures.py` draws the figures.

Case and data files stay on the desktop in `D:\ANSYS Hub\CFD\ShockTubeSolver_ramp`, not in git.
