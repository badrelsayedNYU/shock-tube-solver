# GCI for the laminar Mach 4 cylinder (Re_D = 1000)

Celik et al. (2008), safety factor 1.25, refinement ratios from cell counts (r21 = 1.413, r32 = 1.415). The observed order p is capped at the formal order 2 when it comes out higher. GCI is the fine-grid uncertainty band. Iterative spread: max - min over the last 10 000 iterations of each run (from the monitor files; '-' where the quantity is not monitored).

| Quantity | Coarse | Medium | Fine | Observed p | Extrapolated | GCI (fine) | ± (fine) | Iterative spread c / m / f |
|---|---|---|---|---|---|---|---|---|
| C_d | 1.4373 | 1.4400 | 1.4414 | 1.97 | 1.4427 | 0.12% | 0.0017 | 0.0037 / 0.0002 / 0.0002 |
| C_d pressure | 1.3061 | 1.3087 | 1.3099 | 2.06 (capped 2) | 1.3112 | 0.12% | 0.0016 | - |
| C_d friction | 0.1312 | 0.1313 | 0.1314 | 0.12 | 0.1336 | 2.06% | 0.0027 | - |
| Standoff Δ/R | 0.6167 | 0.6190 | 0.6192 | 6.69 (capped 2) | 0.6195 | 0.05% | 0.0003 | 0.0020 / 0.0000 / 0.0000 |
| Separation (deg) | 158.37 | 158.13 | 158.12 | 10.00 (capped 2) | 158.11 | 0.01% | 0.01 | 0.00 / 0.01 / 0.00 |
| Recirculation L/R | 0.5259 | 0.5393 | 0.5446 | 2.68 (capped 2) | 0.5499 | 1.21% | 0.0066 | 0.0036 / 0.0002 / 0.0001 |
| p₀/p∞ | 20.989 | 21.008 | 21.050 | 2.35 (capped 2) | 21.093 | 0.25% | 0.053 | - |

The coarse run stopped at its 200 000-iteration cap (density residual about 8e-3), so its iterative spread is of the same size as the coarse-medium difference for C_d; the medium and fine runs met the steady-state test on C_d, separation and L/R. The fine run's stored residual history is normalised per restart, so its final value is not comparable with the other two.
