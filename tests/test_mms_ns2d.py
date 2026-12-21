"""Order of accuracy of the laminar Navier-Stokes operator (ns2d) by manufactured solutions."""

import numpy as np
import pytest

from shocktube import blunt2d as b
from shocktube import mms
from shocktube import ns2d as n
from shocktube.reconstruction import get_limiter


def annulus(Ni, Nj):
    """Uniform O-grid between r = 1 and r = 3 (includes the periodic seam)."""
    return n.make_full_grid(Ni, Nj, h1=2.0 / Ni, growth=1.0, x_c=0.0, R_o=3.0, hmax=2.0 / Ni)


def mms_errors(f, grids, gas, real_wall):
    """Density error norms on each grid. real_wall: keep the solver's no-slip adiabatic wall
    (f must satisfy it); otherwise every boundary takes the exact solution."""
    phi = get_limiter("vanleer")
    out = []
    for Ni, Nj in grids:
        grid = annulus(Ni, Nj)
        vg = n.visc_geometry(grid)
        S = mms.source(f, grid, gas)
        exact = mms.exact_ghosts(f, grid, b.NG, periodic_j=True)
        W_outer = f(vg.xcg[-1], vg.ycg[-1])
        if real_wall:
            def ghosts(W):
                P = n.ghosts_full(W, grid, b.freestream(gas.M_inf), gas.g)
                P[:, -b.NG:, :] = exact(W)[:, -b.NG:, :]
                return P
            rows = (None, W_outer)
        else:
            ghosts, rows = exact, (f(vg.xcg[0], vg.ycg[0]), W_outer)
        res = lambda U: n.residual(U, grid, None, gas, phi, vg, source=S, ghosts=ghosts, visc_ghost_rows=rows)
        U, it, rn = mms.march(res, b.prim_to_cons(f(grid.xc, grid.yc)), lambda U: n.local_dt(U, grid, gas, 0.8),
                              tol=1e-10, max_iters=60000)
        assert rn < 1e-10
        out.append(mms.error_norms(b.cons_to_prim(U), f, grid))
    return np.array(out)


def test_viscous_source_is_consistent():
    """For a constant state the viscous flux vanishes, so the NS source equals the Euler one."""
    grid = annulus(6, 24)
    f = lambda x, y: np.array([1.0 + 0 * x, 2.0 + 0 * x, 0.3 + 0 * x, 0.7 + 0 * x])
    assert np.max(np.abs(mms.source(f, grid, n.Gas(2.0, 100.0)))) < 1e-12


def test_order_interior_and_seam():
    """Supersonic manufactured flow, Re = 100, exact boundary states: Green-Gauss gradients with the
    edge-normal correction and the periodic seam must give second order."""
    e = mms_errors(mms.euler_field, [(6, 24), (12, 48), (24, 96)], n.Gas(2.0, 100.0), real_wall=False)
    p = mms.observed_orders([1.0, 0.5, 0.25], e[:, 1])
    assert p[-1] >= 1.8, p


@pytest.mark.slow
def test_order_with_no_slip_adiabatic_wall():
    """Field with u = v = 0 and zero normal gradients of rho, p at r = 1, run with the solver's own
    wall conditions: the wall treatment must keep the scheme close to second order."""
    e = mms_errors(mms.wall_field, [(8, 32), (16, 64)], n.Gas(2.0, 100.0), real_wall=True)
    p = mms.observed_orders([1.0, 0.5], e[:, 1])
    assert p[-1] >= 1.7, p
