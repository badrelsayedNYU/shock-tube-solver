# Laminar compression ramps in Ansys Fluent (in progress)

Can Fluent predict laminar shock-induced separation, and what should `shocktube.ns2d` match once it has a ramp grid?

- **Mach 3, 10° ramp** (`carter`): yes. Separation and reattachment fall inside the range of six published computations, and the mesh makes no visible difference.
- **Mach 14.1, 18° ramp** (`holden`): partly. Fluent follows the measured rise in pressure and heat flux on the ramp, but separates earlier than the
  experiment, at 0.84 of the plate length against about 0.92.

The setup, meshes and sources are in [SETUP.md](SETUP.md). L is the plate length, from the leading edge to the start of the ramp.

## Mach 3, against published computations

![Mach 3 wall pressure and skin friction against Carter](carter_wall.png)

| Mesh | Cells | Separation x/L | Reattachment x/L | Bubble length / L |
|---|---|---|---|---|
| coarse | 37,500 | 0.8650 | 1.1841 | 0.3191 |
| medium | 75,225 | 0.8646 | 1.1845 | 0.3198 |
| fine | 150,000 | 0.8646 | 1.1845 | 0.3200 |

- The meshes differ by less than 0.001 L. That is as small as the drift left in the runs, so no order of convergence or GCI is quoted.
- On the ramp, Carter's pressure is up to 7 % above Fluent's. Fluent's peak, 2.066 p∞, is within 1 % of the inviscid wedge value, 2.054 p∞.
- The wall is hotter than the flow next to it, so heat leaves the wall everywhere: 117.1 W per metre of width in total.
- The energy balance misses by 1.4 % of the wall heat on every mesh. The cause isn't known.

## Mach 14.1, against measurements

![Mach 14.1 wall pressure, skin friction and heat flux against Holden and Moselle](holden_wall.png)

| Mesh | Cells | Separation x/L | Reattachment x/L | Bubble length / L | Peak heat flux on the ramp |
|---|---|---|---|---|---|
| coarse | 37,500 | 0.8616 | 1.2443 | 0.383 | 33.6 kW/m² |
| medium | 75,225 | 0.8494 | 1.2559 | 0.407 | 33.3 kW/m² |
| fine | 150,000 | 0.8445 | 1.2612 | 0.417 | 33.0 kW/m² |
| GCI of the fine mesh | | 0.7 % | 0.5 % | 3.1 % | 1.9 % |

- **Still creeping:** over the last 2,000 iterations the fine separation point moved 0.0005 L forward. If that trend holds, the bubble ends up about 0.003 L longer.
- **Ahead of the ramp:** Fluent is above the measurements from x/L = 0.55 to 0.80, by 15 to 24 % in pressure, 8 to 38 % in skin friction and 21 to 25 % in heat flux.
  Hung and MacCormack's computation also lies above the same points there. [Rudy, Thomas and Kumar](https://ntrs.nasa.gov/api/citations/19910011774/downloads/19910011774.pdf)
  report that Holden later recalculated the free-stream conditions of these tests, and that their computations then agreed with the data. The points here are the
  original ones, as replotted in 1976, so part of the gap is probably in the data. The revised numbers aren't used, because I only have them as small log-scale plots.
- **On the ramp:** heat flux is within 10 % of the measurements from 1.03 to 1.44 along the wall. It is 19 to 26 % above them past the peak, at 1.51 to 1.67. Pressure is 8 to 28 % above over the whole ramp.
- **Separation:** the measured skin friction changes sign between 0.90 and 0.92. The fine mesh separates earlier than the coarse one, so refining the mesh moves Fluent away from the experiment.

## Check ahead of the ramp

![Skin friction ahead of the ramp against the two theories](carter_plate_check.png)

Fluent's skin friction is about 10 % above flat-plate theory in both cases, which fails the 5 % check set before the runs. The theory was too simple: the
wall pressure falls along the plate, and flat-plate theory leaves out what that does to the friction. Marching the laminar boundary-layer equations with
Fluent's own wall pressure gives agreement within 1.1 % at both Mach numbers.

| Fine mesh, largest difference from 0.3 L to 60 % of the separation distance | Skin friction | Heat flux |
|---|---|---|
| Mach 3, flat-plate theory | 10.3 % | 2.7 % |
| Mach 3, boundary-layer equations | 1.1 % | 0.9 % |
| Mach 14.1, flat-plate theory | 9.5 % | 2.5 % |
| Mach 14.1, boundary-layer equations | 0.7 % | 0.1 % |

## Acceptance checks

| Check, set before the runs | Result | |
|---|---|---|
| Mach 3 separation at 0.84 to 0.89 | 0.865 | pass |
| Mach 3 reattachment at 1.13 to 1.22 | 1.185 | pass |
| GCI of the separation length 5 % or less | Mach 14.1: 3.1 %. Mach 3: mesh effect below 0.001 L | pass |
| Skin friction ahead of the ramp within 5 % of flat-plate theory | 10.3 % and 9.5 % | **fail**, explained above |
| Heat flux ahead of the ramp within 5 % of flat-plate theory | 2.7 % and 2.5 % | pass |
| Points move less than 0.001 L, and heat and drag less than 0.1 %, over the last 2,000 iterations | all six runs | pass |
| No shock reaches the top boundary | pressure in the cells along it is within 0.001 % of the free stream in all six runs, but the Mach 3 shock leaves only about 0.03 L below the top corner of the outlet, so a longer or steeper ramp needs a taller domain | pass |
| Mach 14.1 plotted against the measurements | done, differences listed above | |

## Rerun

```
python scripts/ramp_from_fluent.py     # summary.csv and the *_wall_nondim.csv
python scripts/ramp_figures.py         # the figures
```

`data/runs.csv` lists the balances, residuals and last movements of every run.
