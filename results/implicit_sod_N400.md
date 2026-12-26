Sod, HLLC + van Leer, N = 400, t = 0.25. Runtime: median of repeated runs on one CPU core. Widths: cells inside the 5-95% band of the jump (shock in p, contact in rho); 'merged' means the wave has spread into its neighbour or the boundary.

Largest stable CFL for SSP-RK2: 1 (tested in steps of 0.05 near the limit; stable = the run completes and the total variation of density stays within 5% of the exact value). Backward Euler: no limit found, up to one step for the whole run.

| Time integration | CFL | Steps | Newton iterations per step | L1 error (rho) | Runtime (ms) | Cells across shock | Cells across contact | Total variation / exact |
|---|---|---|---|---|---|---|---|---|
| SSP-RK2 | 0.25 | 877 | - | 1.64e-03 | 512 | 3 | 9 | 1.006 |
| SSP-RK2 | 0.5 | 438 | - | 1.69e-03 | 267 | 3 | 9 | 1.006 |
| SSP-RK2 | 0.75 | 292 | - | 1.85e-03 | 164 | 4 | 9 | 1.007 |
| SSP-RK2 | 0.9 | 244 | - | 2.14e-03 | 139 | 5 | 9 | 1.010 |
| SSP-RK2 | 0.95 | 231 | - | 2.29e-03 | 130 | 5 | 9 | 1.011 |
| SSP-RK2 | 1 | 219 | - | 2.50e-03 | 123 | 6 | 9 | 1.018 |
| SSP-RK2 | 1.05 (oscillates) | 212 | - | 3.09e-03 | 115 | 12 | 9 | 1.403 |
| SSP-RK2 | 1.1 (oscillates) | 209 | - | 3.87e-03 | 115 | 16 | 9 | 1.894 |
| SSP-RK2 | 1.2 (oscillates) | 202 | - | 9.46e-03 | 109 | merged | merged | 5.106 |
| SSP-RK2 | 1.3 (oscillates) | 200 | - | 1.05e-02 | 110 | 41 | merged | 3.328 |
| SSP-RK2 | 1.4 | fails (negative pressure) | | | | | | |
| SSP-RK2 | 1.5 | fails (negative pressure) | | | | | | |
| Backward Euler | 0.5 | 437 | 4.0 | 3.70e-03 | 5745 | 6 | 16 | 1.002 |
| Backward Euler | 1 | 218 | 4.0 | 5.55e-03 | 3832 | 8 | 21 | 1.003 |
| Backward Euler | 2 | 108 | 4.5 | 8.76e-03 | 1818 | 16 | 30 | 1.008 |
| Backward Euler | 5 | 43 | 4.8 | 1.65e-02 | 818 | 37 | 53 | 1.031 |
| Backward Euler | 10 | 21 | 6.1 | 2.57e-02 | 494 | merged | 75 | 1.038 |
| Backward Euler | 20 | 10 | 6.6 | 3.74e-02 | 251 | merged | merged | 1.009 |
| Backward Euler | 50 | 4 | 9.0 | 5.77e-02 | 133 | merged | merged | 0.943 |
| Backward Euler | 118.3 | 1 | 25.0 | 8.98e-02 | 97 | merged | merged | 0.877 |
