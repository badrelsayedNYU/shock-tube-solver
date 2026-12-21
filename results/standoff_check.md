# Euler standoff: two code paths, three detection rules

Δ/R on the stagnation line. blunt2d: 96 x 144 windward-half grid, HLL. ns2d (Euler mode): medium full O-grid (160 x 256), characteristic outer boundary, HLLC/HLL hybrid. Rules: midpoint of the free-stream and normal-shock pressure (used elsewhere in this repo), midpoint of the density jump, and the steepest pressure gradient.

| M∞ | Code | Pressure midpoint | Density midpoint | Steepest gradient | Billig | Pressure rule vs Billig | Iterations | Steady |
|---|---|---|---|---|---|---|---|---|
| 2 | ns2d | 1.3257 | 1.3264 | 1.3177 | 1.2406 | +6.9% | 14500 | yes |
| 3 | ns2d | 0.6981 | 0.6988 | 0.7063 | 0.6485 | +7.6% | 14000 | yes |
