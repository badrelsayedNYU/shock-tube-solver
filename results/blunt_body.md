# Supersonic flow over a circular cylinder

## Grid study, M = 3, HLL + van Leer

| Grid (radial x angular) | Standoff Δ/R | Billig | Difference | p₀/p∞ | Pitot (exact) | Difference | Iterations | Final residual | Standoff spread, last 5000 it. |
|---|---|---|---|---|---|---|---|---|---|
| 32 x 48 | 0.703 | 0.649 | +8.4% | 12.028 | 12.061 | -0.27% | 15000 | 8.5e-04 | 2.6e-05 |
| 64 x 96 | 0.701 | 0.649 | +8.0% | 12.026 | 12.061 | -0.29% | 2837 | 1.0e-04 | nan |
| 128 x 192 | 0.697 | 0.649 | +7.4% | 12.063 | 12.061 | +0.01% | 5685 | 1.0e-04 | nan |

## Mach sweep, 96 x 144 grid, HLL + van Leer

| M∞ | Standoff Δ/R | Billig | Difference | p₀/p∞ | Pitot (exact) | Difference | Iterations | Final residual | Standoff spread, last 5000 it. | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.325 | 1.241 | +6.8% | 5.64 | 5.64 | +0.02% | 15000 | 1.8e-03 | 9.3e-06 | 795 |
| 3 | 0.697 | 0.649 | +7.4% | 12.04 | 12.06 | -0.15% | 15000 | 4.2e-04 | 1.6e-09 | 789 |
| 4 | 0.541 | 0.517 | +4.7% | 21.05 | 21.07 | -0.10% | 3227 | 1.0e-04 | nan | 196 |
| 6 | 0.445 | 0.439 | +1.3% | 46.74 | 46.82 | -0.16% | 2629 | 1.0e-04 | nan | 137 |
| 8 | 0.415 | 0.415 | -0.0% | 83.69 | 82.87 | +1.00% | 15000 | 2.2e-02 | 2.3e-03 | 644 |

Residual target: density residual 1e-4 of its first value; a run that shows 15000 iterations stopped at the cap. Where the residual stalls (a limit cycle of the van Leer limiter), the last column bounds how much the standoff still moves. Times are wall-clock with 4 runs in parallel.
