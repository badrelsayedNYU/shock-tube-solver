"""Order of accuracy of the 2D Euler operator (blunt2d) by the method of manufactured solutions."""

import numpy as np
import pytest

from shocktube import blunt2d as b
from shocktube import mms
from shocktube.reconstruction import get_limiter

GRIDS = [(16, 24), (32, 48), (64, 96)]


def mms_errors(limiter, stretch):
    """Density error norms (L1, L2, Linf) on the three grids. The stretched family keeps the same
    node distribution under refinement: growth stretch**(16/Ni) per cell."""
    f = mms.euler_field
    phi = get_limiter(limiter)
    out = []
    for Ni, Nj in GRIDS:
        grid = b.make_grid(Ni, Nj, 3.0, 1.0 if stretch == 1.0 else stretch ** (16 / Ni))
        S, ghosts = mms.source(f, grid), mms.exact_ghosts(f, grid, b.NG)
        res = lambda U: b.residual(U, grid, None, b.hll, phi, source=S, ghosts=ghosts)
        U, it, rn = mms.march(res, b.prim_to_cons(f(grid.xc, grid.yc)), lambda U: b.local_dt(U, grid, 0.8),
                              tol=1e-10)
        assert rn < 1e-10
        out.append(mms.error_norms(b.cons_to_prim(U), f, grid))
    return np.array(out)


def test_source_vanishes_for_uniform_flow():
    grid = b.make_grid(8, 12, 3.0, 1.1)
    S = mms.source(lambda x, y: np.array([np.ones_like(x), 2.0 + 0 * x, 0.3 + 0 * x, 0.7 + 0 * x]), grid)
    assert np.max(np.abs(S)) < 1e-12


@pytest.mark.parametrize("limiter,stretch,order", [("none", 1.0, 0.9), ("vanleer", 1.0, 1.8),
                                                   ("vanleer", 1.08, 1.8)])
def test_observed_order(limiter, stretch, order):
    e = mms_errors(limiter, stretch)
    p = mms.observed_orders([1.0, 0.5, 0.25], e[:, 1])     # L2 of density
    assert p[-1] >= order, p
    assert np.all(e[1:, 1] < e[:-1, 1])
