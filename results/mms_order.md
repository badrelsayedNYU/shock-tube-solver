# Manufactured-solution order of accuracy

Density error at the cell centres against the manufactured field, after marching to a steady state (density residual below 1e-10). Each grid halves the spacing of the one before. Observed order p = log(e_coarse / e_fine) / log 2 for the last two grids (the first pair in brackets). Formal order: 1 without a limiter, 2 with MUSCL. Van Leer clips smooth extrema, so the max norm converges more slowly than L1 and L2.

| Case | Grids | L1 error (finest) | p (L1) | L2 error (finest) | p (L2) | p (max) |
|---|---|---|---|---|---|---|
| blunt2d Euler, first order (no limiter), uniform polar grid | 16 x 24, 32 x 48, 64 x 96 | 1.48e-03 | 1.00 (1.00) | 1.75e-03 | 1.00 (1.00) | 0.97 (0.92) |
| blunt2d Euler, van Leer, uniform polar grid | 16 x 24, 32 x 48, 64 x 96 | 2.03e-05 | 2.10 (1.91) | 3.02e-05 | 2.06 (1.82) | 2.13 (1.24) |
| blunt2d Euler, van Leer, stretched polar grid | 16 x 24, 32 x 48, 64 x 96 | 2.55e-05 | 1.99 (1.79) | 3.22e-05 | 1.99 (1.78) | 1.76 (1.47) |
| ns2d Navier-Stokes Re = 100, exact boundaries, full O-grid with seam | 6 x 24, 12 x 48, 24 x 96 | 9.52e-05 | 2.00 (1.94) | 1.28e-04 | 1.99 (1.85) | 1.97 (1.55) |
| ns2d Navier-Stokes Re = 100, solver's no-slip adiabatic wall | 8 x 32, 16 x 64, 32 x 128 | 6.91e-04 | 2.00 (2.02) | 1.13e-03 | 1.91 (1.86) | 1.13 (1.55) |
