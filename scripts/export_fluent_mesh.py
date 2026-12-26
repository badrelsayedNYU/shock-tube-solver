"""Write the full-cylinder O-grid as an ASCII Fluent mesh (.msh) for the Fluent cross-check.

The same quadrilateral cells the Navier-Stokes solver uses are written, so the comparison isolates
the solvers (discretization, boundary conditions) from meshing. Zones:
  cylinder  wall (no-slip, adiabatic by default in Fluent)
  farfield  pressure-far-field (Fluent sets inflow/outflow from the local characteristic)
  fluid     the cells

Usage:
    python scripts/export_fluent_mesh.py --ni 160 --nj 256 --h1 0.004 --radius-m 0.005 \
        --out cylinder_M4.msh

Coordinates are scaled to metres with --radius-m (cylinder radius R).
"""

import argparse
from pathlib import Path

import numpy as np

from shocktube import ns2d


def write_fluent_msh(grid, path, scale=1.0):
    Ni, Nj = grid.shape
    # nodes: (Ni+1) x Nj unique (the seam column j = Nj repeats j = 0)
    def nid(i, j):
        return i * Nj + (j % Nj) + 1          # 1-based

    def cid(i, j):
        return i * Nj + (j % Nj) + 1

    n_nodes = (Ni + 1) * Nj
    n_cells = Ni * Nj
    xy = np.stack([grid.xn[:, :Nj].ravel(), grid.yn[:, :Nj].ravel()], axis=1) * scale

    interior, wall, far = [], [], []
    xc, yc = grid.xc, grid.yc

    def orient(a, b, ci, cj):
        """Return (a, b) or (b, a) so the cell centre (ci, cj), Fluent's c0 cell, lies to the LEFT of
        the edge n0 -> n1 (checked in Fluent 2026 R1: the other order gives all-negative volumes)."""
        ia, ja = divmod(a - 1, Nj)
        ib, jb = divmod(b - 1, Nj)
        ax, ay = grid.xn[ia, ja], grid.yn[ia, ja]
        bx, by = grid.xn[ib, jb], grid.yn[ib, jb]
        cx, cy = xc[ci, cj], yc[ci, cj]
        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        return (a, b) if cross > 0 else (b, a)

    # i-faces: constant-i arcs between nodes (i, j) and (i, j+1)
    for i in range(Ni + 1):
        for j in range(Nj):
            a, b = nid(i, j), nid(i, j + 1)
            if i == 0:
                n0, n1 = orient(a, b, 0, j)
                wall.append((n0, n1, cid(0, j), 0))
            elif i == Ni:
                n0, n1 = orient(a, b, Ni - 1, j)
                far.append((n0, n1, cid(Ni - 1, j), 0))
            else:
                n0, n1 = orient(a, b, i, j)          # c0 = cell (i, j), c1 = cell (i-1, j)
                interior.append((n0, n1, cid(i, j), cid(i - 1, j)))
    # j-faces: rays between nodes (i, j) and (i+1, j); cells (i, j-1) and (i, j)
    for i in range(Ni):
        for j in range(Nj):
            a, b = nid(i, j), nid(i + 1, j)
            n0, n1 = orient(a, b, i, j)
            interior.append((n0, n1, cid(i, j), cid(i, j - 1)))

    faces = [("interior", 2, 2, interior), ("cylinder", 3, 3, wall), ("farfield", 4, 9, far)]
    n_faces = sum(len(f[3]) for f in faces)
    h = lambda k: format(k, "x")
    with open(path, "w") as fh:
        fh.write('(0 "full-cylinder O-grid from shocktube.ns2d")\n(2 2)\n')
        fh.write(f"(10 (0 1 {h(n_nodes)} 0 2))\n")
        fh.write(f"(10 (1 1 {h(n_nodes)} 1 2)(\n")
        for x, y in xy:
            fh.write(f"{x:.12e} {y:.12e}\n")
        fh.write("))\n")
        fh.write(f"(12 (0 1 {h(n_cells)} 0))\n")
        fh.write(f"(12 (5 1 {h(n_cells)} 1 3))\n")
        fh.write(f"(13 (0 1 {h(n_faces)} 0))\n")
        start = 1
        for name, zid, bctype, lst in faces:
            end = start + len(lst) - 1
            fh.write(f"(13 ({h(zid)} {h(start)} {h(end)} {h(bctype)} 2)(\n")
            for n0, n1, c0, c1 in lst:
                fh.write(f"{h(n0)} {h(n1)} {h(c0)} {h(c1)}\n")
            fh.write("))\n")
            start = end + 1
        fh.write("(45 (2 interior interior-fluid)())\n")
        fh.write("(45 (3 wall cylinder)())\n")
        fh.write("(45 (4 pressure-far-field farfield)())\n")
        fh.write("(45 (5 fluid fluid)())\n")
    return n_nodes, n_cells, n_faces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ni", type=int, default=160)
    ap.add_argument("--nj", type=int, default=256)
    ap.add_argument("--h1", type=float, default=0.004)
    ap.add_argument("--growth", type=float, default=1.06, help="wall-normal growth ratio")
    ap.add_argument("--hmax", type=float, default=None, help="largest radial cell in units of R (solver default if omitted)")
    ap.add_argument("--radius-m", type=float, default=0.005)
    ap.add_argument("--out", default="cylinder_M4.msh")
    a = ap.parse_args()
    grid = ns2d.make_full_grid(a.ni, a.nj, h1=a.h1, growth=a.growth, hmax=a.hmax)
    n = write_fluent_msh(grid, Path(a.out), a.radius_m)
    print(f"wrote {a.out}: {n[0]} nodes, {n[1]} cells, {n[2]} faces")


if __name__ == "__main__":
    main()
