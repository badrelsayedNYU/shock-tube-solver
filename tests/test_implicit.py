"""Backward Euler: Jacobians, linear solver, conservation, temporal order, large time steps."""

import numpy as np
import pytest

from shocktube.cases import CASES, RiemannCase
from shocktube.fluxes import get_flux
from shocktube.gas import cons_to_prim, physical_flux, prim_to_cons
from shocktube.implicit import (cons_jacobian, face_flux_jacobians, face_fluxes,
                                physical_flux_jacobian, residual_jacobian, solve_banded,
                                solve_block_tridiagonal)
from shocktube.reconstruction import get_limiter
from shocktube.solver import solve


def smooth_state(n):
    s = np.linspace(0.0, 1.0, n)
    return np.array([1.0 + 0.5 * s**2, 0.2 + 0.4 * s, 1.0 - 0.4 * s**1.5])


def dense(J):
    """Full matrix from the (N, 5, 3, 3) band; checks that nothing points outside the grid."""
    n = len(J)
    D = np.zeros((3 * n, 3 * n))
    for i in range(n):
        for k in range(5):
            j = i + k - 2
            if 0 <= j < n:
                D[3 * i:3 * i + 3, 3 * j:3 * j + 3] = J[i, k]
            else:
                assert not J[i, k].any()
    return D


def test_physical_flux_jacobian():
    """A = dF/dU against central differences, and F = A U (F is homogeneous of degree 1)."""
    W = smooth_state(7)
    U, A = prim_to_cons(W), physical_flux_jacobian(W)
    for var in range(3):
        d = np.zeros((3, 1))
        d[var] = 1e-6
        col = (physical_flux(cons_to_prim(U + d)) - physical_flux(cons_to_prim(U - d))) / 2e-6
        assert np.allclose(A[:, :, var].T, col, atol=1e-8)
    assert np.allclose(np.einsum("nij,jn->in", A, U), physical_flux(W), atol=1e-13)


@pytest.mark.parametrize("flux", ["rusanov", "roe", "hllc"])
def test_face_jacobians_consistent(flux):
    """F(W, W) = F_physical(W), so dF/dWL + dF/dWR must equal A dU/dW at equal states."""
    W = smooth_state(7)
    AL, AR = face_flux_jacobians(W, W, get_flux(flux))
    assert np.allclose(AL + AR, physical_flux_jacobian(W) @ cons_jacobian(W), atol=1e-5)


@pytest.mark.parametrize("limiter", ["none", "minmod", "vanleer", "superbee"])
@pytest.mark.parametrize("flux", ["rusanov", "roe", "hllc"])
def test_residual_jacobian_matches_differences(flux, limiter):
    W, dt_dx, h = smooth_state(9), 3.0, 1e-6
    f, phi = get_flux(flux), get_limiter(limiter)

    def residual(W):
        return (prim_to_cons(W) + dt_dx * np.diff(face_fluxes(W, f, phi)[0], axis=1)).T.ravel()

    reference = np.empty((27, 27))
    for j in range(9):
        for var in range(3):
            up, down = W.copy(), W.copy()
            up[var, j] += h
            down[var, j] -= h
            reference[:, 3 * j + var] = (residual(up) - residual(down)) / (2 * h)
    J = residual_jacobian(W, dt_dx, f, phi)
    assert np.allclose(dense(J), reference, atol=2e-5)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8, 13])
def test_linear_solvers_match_dense(n):
    rng = np.random.default_rng(n)
    J = rng.uniform(-1, 1, (n, 5, 3, 3))
    J[:, 2] += 12 * np.eye(3)
    for i in range(n):
        for k in range(5):
            if not 0 <= i + k - 2 < n:
                J[i, k] = 0.0
    rhs = rng.uniform(-1, 1, (3, n))
    x = np.linalg.solve(dense(J), rhs.T.ravel()).reshape(n, 3)
    assert np.allclose(solve_banded(J, rhs).T, x, atol=1e-13)
    J[:, [0, 4]] = 0.0
    x = np.linalg.solve(dense(J), rhs.T.ravel()).reshape(n, 3)
    assert np.allclose(solve_block_tridiagonal(J[:, 1], J[:, 2], J[:, 3], rhs.T), x, atol=1e-13)


@pytest.mark.parametrize("limiter", ["none", "vanleer"])
def test_budget_closes(limiter):
    """The change in the totals equals dt times the boundary flux at the new time level."""
    res = solve(CASES["sod"], N=100, flux="hllc", limiter=limiter,
                time_integrator="backward-euler", cfl=10)
    change = (res.U - res.U0).sum(axis=1) * res.dx
    assert abs(change[1]) > 0.2
    assert np.allclose(change, res.boundary_flux, atol=1e-9)


def test_first_order_in_time():
    """Advected density pulse: with the grid fixed, each halving of dt halves the time error."""
    case = RiemannCase("pulse", "density pulse", (1, 1, 1), (1, 1, 1), x0=0.5, t_end=0.2)

    def pulse(x):
        return np.array([1 + 0.2 * np.exp(-((x - 0.4) / 0.08) ** 2), np.ones_like(x), np.ones_like(x)])

    def run(**kw):
        return solve(case, N=100, flux="hllc", limiter="vanleer", W_init=pulse, **kw).W[0]

    reference = run(time_integrator="ssprk2", cfl=0.1)
    err = [np.abs(run(time_integrator="backward-euler", cfl=c) - reference).mean() for c in (2, 1, 0.5)]
    orders = np.log2(np.array(err[:-1]) / err[1:])
    assert np.all((orders > 0.8) & (orders < 1.1)), orders


@pytest.mark.parametrize("limiter", ["none", "vanleer"])
@pytest.mark.parametrize("name", ["sod", "123", "blast", "modsod"])
def test_single_step_to_the_end(name, limiter):
    """One step over the whole run completes with positive density and pressure."""
    res = solve(CASES[name], N=100, flux="hllc", limiter=limiter,
                time_integrator="backward-euler", cfl=1e6)
    assert res.n_steps == 1
    assert res.W[0].min() > 0 and res.W[2].min() > 0


def test_periodic_is_refused():
    with pytest.raises(ValueError, match="transmissive"):
        solve(CASES["sod"], N=10, time_integrator="backward-euler", bc="periodic")
