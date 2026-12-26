# Wall heating round the Mach 4 cylinder, 300 K wall (in progress)

Ansys Fluent 2026 R1 (Student) runs of the laminar Mach 4, Re_D = 1000 cylinder with an isothermal wall, to see how far round the body the heat flux follows Lees' laminar distribution. It extends [fluent_cylinder_M4](../fluent_cylinder_M4/README.md), which used an adiabatic wall.

**Status: in progress.** The stagnation heat flux has no grid uncertainty yet (see Grid study), and the Lees formula used here has not been checked line by line against Lees (1956).

## Case

Same gas, free stream, meshes and solver settings as [fluent_cylinder_M4/SETUP.md](../fluent_cylinder_M4/SETUP.md): M = 4, Re_D = 1000, T∞ = 220 K, p∞ = 76.45 Pa, D = 0.01 m, Pr = 0.72, Sutherland viscosity, laminar, density-based implicit solver, second order. Two things change:

- **Wall:** isothermal at 300 K (an assumed value; T_w/T_0 = 0.32 with T_0 = 924 K).
- **Flux scheme:** Roe-FDS and AUSM were both run.

Meshes are the solver's own O-grids, written by `scripts/export_fluent_mesh.py`: 20,453, 40,960 and 81,812 cells (√2 finer in each direction each time). Heat flux is positive into the wall. Heat rates are per metre of span.

## Results

| Run | Mesh | Flux scheme | C_d | Heat into wall (W/m) | Stagnation heat flux (kW/m²) | Top–bottom difference (% of peak) |
|---|---|---|---|---|---|---|
| A, adiabatic | medium | Roe-FDS | 1.4403 | 0 | n/a | n/a |
| F | coarse | AUSM | 1.3879 | 866.7 | 80.49 | 0.01 |
| E | medium | AUSM | 1.3889 | 869.2 | 81.53 | 0.00 |
| G | fine | AUSM | 1.3895 | 867.7 | 80.59 | 0.00 |
| B | coarse | Roe-FDS | 1.3858 | 862.0 | 80.06 | 0.01 |
| C | medium | Roe-FDS | 1.3882 | 858.6 | not usable | 24 |
| D | fine | Roe-FDS | 1.3894 | 867.5 | 80.61 | 0.00 |

Cooling the wall to 300 K lowers C_d from 1.440 to 1.389. About four fifths of the drop is in the friction part (0.131 to 0.090).

### Heat flux against Lees

![Heat flux round the cylinder against Lees' distribution](heat_flux_vs_lees.png)

On the fine mesh with AUSM, q/q_0 is within 0.4 % of Lees' distribution up to 45°, 1.5 % above it at 60°, 3.5 % above at 75° and 7.2 % above at 90°. The medium mesh gives the same differences within 0.2 %, and the coarse mesh within 1 %.

The Lees curve is the two-dimensional, local-similarity form

    q/q_0 = (p/p_0) u_e / sqrt(2 β ∫ (p/p_0) u_e ds),   β = du_e/ds at the stagnation point,

with the edge velocity u_e from each run's own wall pressure by isentropic expansion from the stagnation point. Two cautions:

- I derived this form from Lees' assumptions and checked that it tends to 1 at the stagnation point. Its structure matches the equations quoted by Tauber (NASA TP 2914, Eqs. 42 and 43), but I have not read it in Lees (1956) itself.
- Lees assumes a thin boundary layer. At Re_D = 1000 the boundary layer is thick, which is a likely reason for the growing difference beyond 60°.

A Fay–Riddell estimate for the stagnation line (two-dimensional constant 0.57, Newtonian velocity gradient) gives 83.4 kW/m². The fine mesh is 3.4 % below it. This is a sanity check only.

### Flux scheme on the medium mesh

![Nose heat flux on the medium mesh with Roe-FDS and AUSM](heat_flux_roe_vs_ausm.png)

With Roe-FDS the medium mesh never settled (C_d wandering by 0.4 %) and its bow shock is kinked near the axis: the heat flux peaks 14° below the stagnation point, and the top and bottom halves differ by 24 % of the peak. AUSM on the same mesh, with nothing else changed, is steady and symmetric. That fits the carbuncle fault known for Roe-type fluxes at strong grid-aligned shocks, but one pair of runs does not prove it. Run C is kept in `data/` for the record and **must not be used for heating**.

### Grid study

![Stagnation heat flux on the three meshes](heat_flux_grid.png)

| Quantity (AUSM) | Coarse | Medium | Fine | Grid uncertainty of the fine mesh |
|---|---|---|---|---|
| C_d | 1.3879 | 1.3889 | 1.3895 | 0.09 % (GCI, observed order 1.3) |
| Heat into wall (W/m) | 866.7 | 869.2 | 867.7 | none: not monotonic, spread 0.3 % |
| Stagnation heat flux (kW/m²) | 80.49 | 81.53 | 80.59 | none: not monotonic, spread 1.3 % |

The medium mesh sits 1.2 % above the fine one at the stagnation point, while the coarse mesh is 0.1 % below it, so Richardson extrapolation does not apply and no GCI is quoted. The cause is not known. With Roe-FDS the same mesh gave the lopsided solution, which points at the mesh more than the scheme. On the fine mesh the two schemes agree within 0.2 % at every angle. Until this is resolved, the value to quote is the fine-mesh 80.6 kW/m², with 1.3 % given as a spread between meshes and not as an uncertainty.

## Acceptance checks

| Check | Target | Result |
|---|---|---|
| Adiabatic repeat reproduces the original drag | within 1 % | **pass**: C_d 1.440270, identical to six decimals |
| Heat flux two ways: Fluent's reported value against k ΔT / d_n from its own first cell | within 3 % | **pass**: largest difference 1.1 % (coarse), 0.8 % (medium), 0.6 % (fine) |
| Grid uncertainty of the stagnation heat flux | GCI ≤ 2 % | **not met**: no valid GCI (see Grid study) |
| Energy balance: wall heat against Fluent's far-field flux report | within 1 % | **pass**: 0.13 %, 0.17 %, 0.12 % (coarse, medium, fine); the same report reads 2.3 W/m, 0.27 % of the wall heat, on the adiabatic run |
| Symmetry of the heat flux | within 1 % of peak | **pass** for all runs except C |
| Difference from Lees | reported, not pass/fail | see above |

On the two-way check: Fluent's reported flux equals k(T_cell) (T_cell − T_wall) / d_n from its own first cell to 0.03 %, with d_n along the wall normal. The first-cell estimate in the table uses k at the mean of the two temperatures, which is why it is slightly lower.

## Run notes

- **Coarse mesh:** Fluent cut the Courant number automatically 359 times with AUSM and 750 times with Roe-FDS ("Divergence detected - temporarily reducing Courant number"). Both runs still settled, C_d to within 0.02 % with AUSM.
- **Wall files:** `*_wall_mean.csv` averages 12 wall snapshots taken after the end of the run. `*_wall.csv`, `*_wall_faces.csv` and `*_field.csv` are single end-of-run snapshots.
- **Run B:** the files here are from its Courant 5 continuation (`coarse_cfl5_*`).
- **Energy balance:** rebuilding the far-field energy flow from the exported face values is not accurate enough for this check, because the net flow is 0.03 % of the flow through the boundary. Fluent's own flux report is used instead.
- **Where the files are:** case and data files are not in git. They are on the author's desktop in `D:\ANSYS Hub\CFD\ShockTubeSolver_cylinder_M4_isothermal`. Field files are in `data/` for the three AUSM runs only.

## Reproducing

```bash
python scripts/heat_flux_from_fluent.py     # heat_flux_<run>.csv, summary.csv and the checks above
python scripts/heat_flux_figures.py         # the three figures
```

The numbers in this page come from `summary.csv`, the script's printed output and `data/*_results.json`.
