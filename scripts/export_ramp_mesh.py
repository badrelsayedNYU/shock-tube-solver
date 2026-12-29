"""Write compression-ramp meshes as ASCII Fluent files (.msh), three per case, and the case table.

Two laminar cases (in progress):
  carter   M 3,    10 deg ramp, Re_L = 16,800   (Carter, NASA TR R-385)
  holden   M 14.1, 18 deg ramp, Re_L = 1.04e5   (Holden and Moselle, ARL 70-0002)

The plate runs from the leading edge x = 0 to the corner x = L, then the ramp starts. Grid lines
x = const are vertical. Both directions use one continuous stretching per case, sampled with 1, sqrt(2)
and 2 times the cells, so the three meshes are geometrically similar (needed for the GCI).

Zones:
  farfield  pressure-far-field, inlet and top
  upstream  symmetry, y = 0 ahead of the plate
  plate     wall, x = 0 to L
  ramp      wall, x > L
  outlet    pressure-outlet
  fluid     the cells

Usage:
    python scripts/export_ramp_mesh.py --out-dir <folder>
"""

import argparse
import json
from pathlib import Path

import numpy as np

R_GAS, GAMMA, CP, PR = 287.0, 1.4, 1004.5, 0.72
MU0, T0, S = 1.716e-5, 273.11, 110.56            # Sutherland, as in the cylinder case

# Lengths in units of L. h1: first cell over local height. hy, hx: largest cells.
CASES = {
    "carter": dict(M=3.0, T=216.7, Tw=606.7, Re_L=16800.0, L=0.061, angle=10.0, x0=-0.10, x1=2.0,
                   top0=0.15, slope=0.357, h1=5e-4, hy=0.016, le=0.0015, corner=0.0025, hx=0.0085),
    "holden": dict(M=14.1, T=72.2, Tw=297.2, Re_L=1.04e5, L=0.439, angle=18.0, x0=-0.077, x1=1.859,
                   top0=0.10, slope=0.30, h1=2e-4, hy=0.014, le=0.0010, corner=0.0020, hx=0.0085),
}
NX_SEGMENTS = {"carter": (28, 151, 121), "holden": (28, 161, 111)}   # upstream, plate, ramp (coarse)
NY = 125
LEVELS = {"coarse": 1.0, "medium": 2**0.5, "fine": 2.0}


def sutherland(T):
    return MU0 * (T / T0) ** 1.5 * (T0 + S) / (T + S)


def conditions(c):
    """Free stream in SI from M, T, Re_L and L."""
    U = c["M"] * (GAMMA * R_GAS * c["T"]) ** 0.5
    rho = c["Re_L"] * sutherland(c["T"]) / (U * c["L"])
    p = rho * R_GAS * c["T"]
    return dict(U=U, rho=rho, p=p, mu=sutherland(c["T"]), q=0.5 * rho * U**2,
                T_stag=c["T"] * (1 + 0.5 * (GAMMA - 1) * c["M"] ** 2))


def wedge_pressure_ratio(M, angle):
    """Pressure ratio of the weak attached oblique shock, used as the outlet pressure."""
    b = np.radians(np.linspace(np.degrees(np.arcsin(1 / M)) + 1e-6, 65, 200001))
    d = np.arctan(2 / np.tan(b) * ((M * np.sin(b)) ** 2 - 1) / (M**2 * (GAMMA + np.cos(2 * b)) + 2))
    k = np.argmax(d >= np.radians(angle))
    return 1 + 2 * GAMMA / (GAMMA + 1) * ((M * np.sin(b[k])) ** 2 - 1), np.degrees(b[k])


def sample(spacing, a, b, n):
    """n + 1 points from a to b whose local spacing is proportional to spacing(s)."""
    s = np.linspace(a, b, 200001)
    w = 1 / spacing(s)
    xi = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(s))])
    pts = np.interp(np.linspace(0, xi[-1], n + 1), xi, s)
    pts[0], pts[-1] = a, b
    return pts


def wall_growth(h1, hmax, n):
    """Growth rate g for which spacing 1/(1/(h1 + g d) + 1/hmax) fills 0..1 with n cells."""
    d = np.linspace(0, 1, 200001)
    lo, hi = 1e-4, 1.0
    for _ in range(60):
        g = (lo * hi) ** 0.5
        cells = np.trapezoid(1 / (h1 + g * d) + 1 / hmax, d)
        lo, hi = (g, hi) if cells > n else (lo, g)
    return g


def make_grid(name, level):
    """Node arrays x, y of shape (nx + 1, ny + 1) in units of L, and the x index of edge and corner."""
    c = CASES[name]
    f = LEVELS[level]
    seg = [round(n * f) for n in NX_SEGMENTS[name]]
    ny = round(NY * f)

    def hx(x):
        near = np.minimum(c["le"] + 0.05 * np.abs(x), c["corner"] + 0.05 * np.abs(x - 1))
        return 1 / (1 / near + 1 / c["hx"])

    xs = np.concatenate([sample(hx, c["x0"], 0, seg[0]), sample(hx, 0, 1, seg[1])[1:],
                         sample(hx, 1, c["x1"], seg[2])[1:]])
    g = wall_growth(c["h1"], c["hy"], NY * 2**0.5)
    eta = sample(lambda d: 1 / (1 / (c["h1"] + g * d) + 1 / c["hy"]), 0, 1, ny)
    wall = np.maximum(xs - 1, 0) * np.tan(np.radians(c["angle"]))
    top = c["top0"] + c["slope"] * (xs - c["x0"])
    x = np.repeat(xs[:, None], ny + 1, axis=1)
    y = wall[:, None] + (top - wall)[:, None] * eta
    return x, y, seg[0], seg[0] + seg[1]


def write_msh(path, x, y, i_le, i_c, title):
    """Every face lists its c0 cell to the left of n0 -> n1, which Fluent 2026 R1 needs."""
    nx, ny = x.shape[0] - 1, x.shape[1] - 1
    nid = lambda i, j: i * (ny + 1) + j + 1
    cid = lambda i, j: i * ny + j + 1
    inner, far, up, plate, ramp, out = [], [], [], [], [], []
    for i in range(nx + 1):                                   # faces x = const
        for j in range(ny):
            a, b = nid(i, j), nid(i, j + 1)
            if i == 0:
                far.append((b, a, cid(0, j), 0))
            elif i == nx:
                out.append((a, b, cid(nx - 1, j), 0))
            else:
                inner.append((a, b, cid(i - 1, j), cid(i, j)))
    for i in range(nx):                                       # faces along the wall direction
        for j in range(ny + 1):
            a, b = nid(i, j), nid(i + 1, j)
            if j == 0:
                (up if i < i_le else plate if i < i_c else ramp).append((a, b, cid(i, 0), 0))
            elif j == ny:
                far.append((b, a, cid(i, ny - 1), 0))
            else:
                inner.append((a, b, cid(i, j), cid(i, j - 1)))
    zones = [("interior-fluid", "interior", 2, inner), ("farfield", "pressure-far-field", 9, far),
             ("upstream", "symmetry", 7, up), ("plate", "wall", 3, plate), ("ramp", "wall", 3, ramp),
             ("outlet", "pressure-outlet", 5, out)]
    n_nodes, n_cells, n_faces = (nx + 1) * (ny + 1), nx * ny, sum(len(z[3]) for z in zones)
    with open(path, "w", newline="\n") as fh:
        fh.write(f'(0 "{title}")\n(2 2)\n(10 (0 1 {n_nodes:x} 0 2))\n(10 (1 1 {n_nodes:x} 1 2)(\n')
        fh.writelines(f"{a:.12e} {b:.12e}\n" for a, b in zip(x.ravel(), y.ravel()))
        fh.write(f"))\n(12 (0 1 {n_cells:x} 0))\n(12 (8 1 {n_cells:x} 1 3))\n(13 (0 1 {n_faces:x} 0))\n")
        start = 1
        for zid, (_, _, code, faces) in enumerate(zones, 2):
            fh.write(f"(13 ({zid:x} {start:x} {start + len(faces) - 1:x} {code:x} 2)(\n")
            fh.writelines(f"{a:x} {b:x} {p:x} {q:x}\n" for a, b, p, q in faces)
            fh.write("))\n")
            start += len(faces)
        for zid, (zone, kind, _, _) in enumerate(zones, 2):
            fh.write(f"(45 ({zid} {kind} {zone})())\n")
        fh.write("(45 (8 fluid fluid)())\n")
    return n_cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    out = Path(ap.parse_args().out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for name, c in CASES.items():
        ratio, beta = wedge_pressure_ratio(c["M"], c["angle"])
        s = conditions(c)
        table[name] = dict(M=c["M"], T_inf_K=c["T"], T_wall_K=c["Tw"], Re_L=c["Re_L"], L_m=c["L"],
                           angle_deg=c["angle"], T_stag_K=s["T_stag"], U_inf_m_s=s["U"],
                           rho_inf_kg_m3=s["rho"], p_inf_Pa=s["p"], mu_inf_Pa_s=s["mu"], q_inf_Pa=s["q"],
                           p_outlet_Pa=ratio * s["p"], shock_angle_deg=beta, meshes={})
        for level in LEVELS:
            x, y, i_le, i_c = make_grid(name, level)
            file = f"ramp_{name}_{level}.msh"
            cells = write_msh(out / file, x * c["L"], y * c["L"], i_le, i_c, f"compression ramp {name} {level}")
            table[name]["meshes"][level] = dict(
                file=file, cells=cells, nx=x.shape[0] - 1, ny=x.shape[1] - 1,
                first_cell_at_corner_over_L=float(y[i_c, 1] - y[i_c, 0]),
                dx_at_corner_over_L=float(x[i_c, 0] - x[i_c - 1, 0]))
            print(file, table[name]["meshes"][level])
    (out / "ramp_cases.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
