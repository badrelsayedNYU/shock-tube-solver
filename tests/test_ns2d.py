import numpy as np
import pytest

from shocktube import blunt2d as b
from shocktube import ns2d as n
from shocktube.reconstruction import get_limiter


@pytest.fixture(scope="module")
def grid():
    return n.make_full_grid(24, 48, h1=0.02, x_c=2.0, R_o=5.0)


def test_full_grid_is_closed_and_covers_the_annulus(grid):
    for k in range(2):
        net = grid.Si[k, 1:] - grid.Si[k, :-1] + grid.Sj[k, :, 1:] - grid.Sj[k, :, :-1]
        assert np.max(np.abs(net)) < 1e-13
    # area between the unit cylinder and the shifted outer circle (polygonal, so slightly less)
    assert np.isclose(grid.area.sum(), np.pi * (5.0**2 - 1.0), rtol=5e-3)
    assert np.all(grid.area > 0)
    # the seam is closed: j-face 0 and j-face Nj are the same face
    assert np.allclose(grid.Sj[:, :, 0], grid.Sj[:, :, -1])


def test_wall_spacing_fractions():
    s = n.wall_spacing_fractions(50, 0.001, 1.1, 0.05)
    assert s[0] == 0.0 and np.isclose(s[-1], 1.0)
    d = np.diff(s)
    assert np.all(d > 0) and d[0] < d[10] and np.isclose(d[-1], d[-2])


@pytest.mark.parametrize("Re", [None, 500.0])
def test_free_stream_preserved_away_from_the_wall(grid, Re):
    gas = n.Gas(4.0, Re)
    W = b.freestream(4.0)
    U = np.broadcast_to(b.prim_to_cons(W)[:, None, None], (4,) + grid.shape).copy()
    vg = n.visc_geometry(grid) if gas.viscous else None
    R = n.residual(U, grid, W, gas, get_limiter("vanleer"), vg)
    assert np.max(np.abs(R[:, 2:, :])) < 1e-10


def test_sutherland_law():
    gas = n.Gas(4.0, 1000.0, T_inf_K=220.0)
    assert np.isclose(gas.mu(1.0), gas.mu_inf)
    assert np.isclose(gas.mu_inf, 2 * 4.0 / 1000.0)
    # dimensional check against the standard Sutherland law for air
    mu = lambda T: 1.716e-5 * (T / 273.11) ** 1.5 * (273.11 + 110.56) / (T + 110.56)
    assert np.isclose(gas.mu(2.0) / gas.mu(1.0), mu(440.0) / mu(220.0), rtol=1e-12)


def _linear_state(grid, a=0.3, c=0.2, T0=1.0, Ty=0.0):
    """u = a y, v = c x, uniform density; T = T0 + Ty * y via the pressure."""
    rho = np.ones(grid.shape)
    u = a * grid.yc
    v = c * grid.xc
    T = T0 + Ty * grid.yc
    p = rho * T / b.GAMMA
    return np.array([rho, u, v, p])


def test_viscous_stress_is_exact_for_a_linear_velocity_field(grid):
    """For u = a y, v = c x the shear stress is mu (a + c) and the normal stresses vanish. Green-Gauss
    gradients are not exact on a stretched curved grid, so allow 1% of the stress scale."""
    gas = n.Gas(4.0, 100.0)
    vg = n.visc_geometry(grid)
    W = _linear_state(grid)
    Gi, Gj = n.viscous_flux_terms(W, grid, gas, vg)
    mu = gas.mu(1.0)
    S = grid.Sj
    expect_x = mu * 0.5 * S[1]           # tau_xy * Sy, with tau_xx = 0
    expect_y = mu * 0.5 * S[0]
    sl = (slice(2, -2), slice(None))     # away from the wall and outer ghosts
    tol = 0.01 * np.abs(expect_x).max()
    assert np.max(np.abs(Gj[1][sl] - expect_x[sl])) < tol
    assert np.max(np.abs(Gj[2][sl] - expect_y[sl])) < tol
    S = grid.Si
    assert np.max(np.abs(Gi[1][sl] - (mu * 0.5 * S[1])[sl])) < 0.01 * np.abs(mu * 0.5 * S[1]).max()


def test_heat_flux_for_a_linear_temperature(grid):
    gas = n.Gas(4.0, 100.0)
    vg = n.visc_geometry(grid)
    W = _linear_state(grid, a=0.0, c=0.0, T0=2.0, Ty=0.1)
    Gi, Gj = n.viscous_flux_terms(W, grid, gas, vg)
    # j-faces: q = k dT/dy * Sy, with k from the face temperature
    ye = np.concatenate([grid.yc[:, -1:], grid.yc, grid.yc[:, :1]], axis=1)
    Tf = 2.0 + 0.1 * 0.5 * (ye[:, 1:] + ye[:, :-1])
    expect = gas.mu(Tf) * gas.cp / gas.Pr * 0.1 * grid.Sj[1]
    sl = (slice(2, -2), slice(None))
    assert np.max(np.abs(Gj[3][sl] - expect[sl])) < 0.01 * np.abs(expect).max()


def test_adiabatic_no_slip_wall_fluxes(grid):
    """At the wall there is no conduction and no viscous work; the shear stress is mu u_t / dn."""
    gas = n.Gas(4.0, 100.0)
    vg = n.visc_geometry(grid)
    W = _linear_state(grid, a=0.3, c=0.0, T0=1.0, Ty=0.2)
    Gi, _ = n.viscous_flux_terms(W, grid, gas, vg)
    assert np.all(Gi[3, 0] == 0.0)
    assert np.all(Gi[0] == 0.0)


def test_skin_friction_matches_the_wall_viscous_flux(grid):
    """Cf must be the shear stress the solver itself applies at the wall, also where the grid lines
    lean away from the wall normal."""
    gas = n.Gas(4.0, 100.0)
    W = _linear_state(grid, a=0.3, c=0.1, T0=1.0, Ty=0.02)
    Gi, _ = n.viscous_flux_terms(W, grid, gas, n.visc_geometry(grid))
    th, _, Cf, _ = n.wall_distributions(n.NSResult(grid, W, gas, 0, np.array([]), True))
    t = np.deg2rad(th)
    ds = np.hypot(grid.Si[0, 0], grid.Si[1, 0])
    tau = (Gi[1, 0] * np.sin(t) + Gi[2, 0] * np.cos(t)) / ds
    assert np.allclose(Cf * 0.5 * gas.M_inf**2, tau, rtol=1e-10, atol=1e-14)


def test_drag_of_uniform_pressure_is_zero(grid):
    gas = n.Gas(4.0, None)
    W = np.broadcast_to(b.freestream(4.0)[:, None, None], (4,) + grid.shape).copy()
    W[1:3] = 0.0
    res = n.NSResult(grid, W, gas, 0, np.array([]), True)
    assert abs(n.drag_coefficient(res)[0]) < 1e-12


def test_fluent_mesh_export(tmp_path, grid):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "export_fluent_mesh", Path(__file__).resolve().parents[1] / "scripts" / "export_fluent_mesh.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nn, nc, nf = mod.write_fluent_msh(grid, tmp_path / "m.msh", 0.005)
    Ni, Nj = grid.shape
    assert nn == (Ni + 1) * Nj and nc == Ni * Nj and nf == 2 * Ni * Nj + Nj
    # every cell is bounded by exactly four faces, each face has its c0 cell to the right
    txt = (tmp_path / "m.msh").read_text().split("\n")
    counts = np.zeros(nc + 1, int)
    for line in txt:
        parts = line.split()
        if len(parts) == 4 and all(c in "0123456789abcdef" for c in "".join(parts)):
            for c in (int(parts[2], 16), int(parts[3], 16)):
                counts[c] += 1
    assert np.all(counts[1:] == 4)
