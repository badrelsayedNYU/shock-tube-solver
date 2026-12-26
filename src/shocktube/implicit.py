"""Backward-Euler (implicit) time stepping for the 1D Euler equations.

Each step solves the nonlinear system
    R(W) = U(W) - U^n + dt/dx (F_{i+1/2}(W) - F_{i-1/2}(W)) = 0
for the primitive state W at the new time, by Newton's method. The Jacobian dR/dW is that
of the full spatial operator, MUSCL slopes included, so a cell couples to its two neighbours
on each side. Pairing the cells makes the matrix block tridiagonal, and block cyclic
reduction solves it. Boundaries are transmissive.
"""

import numpy as np

from shocktube.gas import GAMMA, cons_to_prim, prim_to_cons
from shocktube.reconstruction import limited_slopes, muscl_faces, positivity_fallback


class NewtonError(RuntimeError):
    """Raised when Newton's method does not reach the tolerance within a time step."""


def physical_flux_jacobian(W, gamma=GAMMA):
    """A = dF/dU of the physical flux, shape (n, 3, 3)  (Toro §3.1.2).

    A = [[0, 1, 0],
         [(g-3) u^2/2, (3-g) u, g-1],
         [u ((g-1) u^2/2 - H), H - (g-1) u^2, g u]],   H = (E + p)/rho.
    """
    rho, u, p = W
    H = (prim_to_cons(W, gamma)[2] + p) / rho
    g1 = gamma - 1.0
    A = np.zeros((u.size, 3, 3))
    A[:, 0, 1] = 1.0
    A[:, 1, 0], A[:, 1, 1], A[:, 1, 2] = 0.5 * (gamma - 3.0) * u**2, (3.0 - gamma) * u, g1
    A[:, 2, 0], A[:, 2, 1], A[:, 2, 2] = u * (0.5 * g1 * u**2 - H), H - g1 * u**2, gamma * u
    return A


def cons_jacobian(W, gamma=GAMMA):
    """M = dU/dW, shape (n, 3, 3), from U = [rho, rho u, p/(g-1) + rho u^2/2]."""
    rho, u, _ = W
    M = np.zeros((u.size, 3, 3))
    M[:, 0, 0] = 1.0
    M[:, 1, 0], M[:, 1, 1] = u, rho
    M[:, 2, 0], M[:, 2, 1], M[:, 2, 2] = 0.5 * u**2, rho * u, 1.0 / (gamma - 1.0)
    return M


def face_flux_jacobians(WL, WR, flux, gamma=GAMMA, flux_kwargs=None):
    """dF/dWL and dF/dWR at every face, shape (n_faces, 3, 3), by one-sided differences.

    Differencing the flux function itself works for every flux in fluxes.py, including the
    dependence of the wave speeds on the state, which hand-derived Jacobians often freeze.
    """
    kw = flux_kwargs or {}
    F0 = flux(WL, WR, gamma=gamma, **kw)
    out = []
    for side in (0, 1):
        J = np.empty((WL.shape[1], 3, 3))
        for var in range(3):
            states = [WL.copy(), WR.copy()]
            # rho and p: relative step; u can be zero, so its step scales with |u| + sqrt(p/rho)
            rho, u, p = states[side]
            scale = np.abs(u) + np.sqrt(p / rho) if var == 1 else states[side][var]
            q = states[side][var] + 1e-7 * scale
            h = q - states[side][var]  # the step actually taken in floating point
            states[side][var] = q
            J[:, :, var] = ((flux(*states, gamma=gamma, **kw) - F0) / h).T
        out.append(J)
    return out


def slope_derivatives(W, phi):
    """dDelta/d(d_minus) and dDelta/d(d_plus) of the limited slopes Delta = phi(r) d_minus.

    With r = d_plus/d_minus the derivatives are phi - r phi' and phi'. Zero wherever the
    positivity fallback removed the slope. Same cells as reconstruction.limited_slopes.
    """
    d_minus, d_plus = W[:, 1:-1] - W[:, :-2], W[:, 2:] - W[:, 1:-1]
    nonzero = d_minus != 0.0
    r = np.where(nonzero, d_plus / np.where(nonzero, d_minus, 1.0), 0.0)
    h = 1e-6 * (1.0 + np.abs(r))
    dphi = (phi(r + h) - phi(r - h)) / (2.0 * h)
    slopes = limited_slopes(W, phi)
    kept = (positivity_fallback(W[:, 1:-1], slopes)[0] == slopes) & nonzero
    return np.where(kept, phi(r) - r * dphi, 0.0), np.where(kept, dphi, 0.0)


def pad(W):
    """Two transmissive (zero-gradient) ghost cells per side."""
    return np.pad(W, ((0, 0), (2, 2)), mode="edge")


def face_fluxes(W, flux, phi, gamma=GAMMA, flux_kwargs=None):
    """Numerical flux at the N+1 faces, and the number of cells in positivity fallback."""
    WL, WR, n_fallback = muscl_faces(pad(W), phi)
    return flux(WL, WR, gamma=gamma, **(flux_kwargs or {})), n_fallback


def residual_jacobian(W, dt_dx, flux, phi, gamma=GAMMA, flux_kwargs=None):
    """dR_i/dW_{i+k} for k = -2..2, shape (N, 5, 3, 3); row i, block k + 2."""
    N = W.shape[1]
    Wp = pad(W)
    WL, WR, _ = muscl_faces(Wp, phi)
    AL, AR = face_flux_jacobians(WL, WR, flux, gamma, flux_kwargs)
    dm, dp = slope_derivatives(Wp, phi)  # cells 1..N+2 of the padded array
    # Face f lies between padded cells f+1 and f+2: WL = W + Delta/2 there, WR = W - Delta/2.
    # The derivatives of WL, WR are diagonal in the variables, so they scale the columns of A.
    dmL, dpL = (0.5 * d[:, :-1].T[:, None, :] for d in (dm, dp))
    dmR, dpR = (0.5 * d[:, 1:].T[:, None, :] for d in (dm, dp))
    dF = np.stack([-AL * dmL,
                   AL * (1.0 + dmL - dpL) + AR * dmR,
                   AL * dpL + AR * (1.0 - dmR + dpR),
                   -AR * dpR], axis=1)  # dF_f / d(padded cells f..f+3)

    J = np.zeros((N, 5, 3, 3))
    J[:, 1:] += dt_dx * dF[1:]
    J[:, :4] -= dt_dx * dF[:-1]
    J[:, 2] += cons_jacobian(W, gamma)
    # Ghost cells copy the edge cell, so their columns fold onto it.
    for i in range(min(2, N)):
        for k in range(5):
            j = i + k - 2
            if j < 0:
                J[i, 2 - i] += J[i, k]
                J[i, k] = 0.0
            i_r, k_r = N - 1 - i, 4 - k
            if i_r + k_r - 2 > N - 1:
                J[i_r, 2 + i] += J[i_r, k_r]
                J[i_r, k_r] = 0.0
    return J


def solve_block_tridiagonal(A, B, C, d):
    """Solve A_i x_{i-1} + B_i x_i + C_i x_{i+1} = d_i by block cyclic reduction.

    A, B, C: (n, m, m); d: (n, m). A[0] and C[-1] are ignored. The odd rows are used to
    eliminate the odd unknowns from the even rows, which leaves a block tridiagonal system
    of half the size. O(n) work like the Thomas algorithm, but every level is vectorized.
    """
    n, m = d.shape
    if n == 1:
        return np.linalg.solve(B, d[..., None])[..., 0]
    # Odd rows solved for their own unknown: x_o = g - P x_left - Q x_right
    n_odd = n // 2
    C = C.copy()
    C[-1] = 0.0
    sol = np.linalg.solve(B[1::2], np.concatenate([A[1::2], C[1::2], d[1::2, :, None]], axis=2))
    P, Q, g = sol[:, :, :m], sol[:, :, m:2 * m], sol[:, :, 2 * m]

    Be, de = B[::2].copy(), d[::2].copy()
    Ae, Ce = np.zeros_like(Be), np.zeros_like(Be)
    left, right = A[2::2], C[::2][:n_odd]     # even row -> odd neighbour on its left / right
    k = len(left)
    Be[1:] -= left @ Q[:k]
    Ae[1:] = -left @ P[:k]
    de[1:] -= (left @ g[:k, :, None])[..., 0]
    Be[:n_odd] -= right @ P
    Ce[:n_odd] = -right @ Q
    de[:n_odd] -= (right @ g[..., None])[..., 0]

    x = np.empty_like(d)
    x[::2] = xe = solve_block_tridiagonal(Ae, Be, Ce, de)
    x_right = np.zeros_like(g)
    x_right[:len(xe) - 1] = xe[1:]
    x[1::2] = g - (P @ xe[:n_odd, :, None] + Q @ x_right[..., None])[..., 0]
    return x


def solve_banded(J, rhs):
    """Solve sum_k J[i, k+2] x_{i+k} = rhs_i; J (N, 5, 3, 3), rhs and x (3, N)."""
    N = len(J)
    if not J[:, [0, 4]].any():  # first order: nearest neighbours only
        return solve_block_tridiagonal(J[:, 1], J[:, 2], J[:, 3], rhs.T).T
    # Pair cells (2q, 2q+1) into 6x6 blocks; an odd N gets one decoupled dummy cell.
    n = N + N % 2
    band = np.zeros((n, 5, 3, 3))
    band[:N] = J
    band[N:, 2] = np.eye(3)
    d = np.zeros((n, 3))
    d[:N] = rhs.T
    e, o = band[::2], band[1::2]
    zero = np.zeros_like(e[:, 0])
    A = np.block([[e[:, 0], e[:, 1]], [zero, o[:, 0]]])
    B = np.block([[e[:, 2], e[:, 3]], [o[:, 1], o[:, 2]]])
    C = np.block([[e[:, 4], zero], [o[:, 3], o[:, 4]]])
    return solve_block_tridiagonal(A, B, C, d.reshape(-1, 6)).reshape(-1, 3)[:N].T


def newton(W, U, dt_dx, flux, phi, gamma, flux_kwargs, tol, max_iter):
    """Newton's method for R(W) = 0 from the guess W. Returns (converged, W, F, n_fallback, n_iter).

    Converged when |R| <= tol * max|U| in every cell (for the momentum, which can be zero
    everywhere, the scale is at least sqrt(max rho * max E)). A Newton step is shortened if it
    would cut rho or p by more than 80%, then halved, up to 7 times, until the residual falls.
    """
    scale = np.abs(U).max(axis=1)[:, None]
    scale[1] = max(scale[1, 0], np.sqrt(scale[0, 0] * scale[2, 0]))

    def residual(W):
        F, n_fallback = face_fluxes(W, flux, phi, gamma, flux_kwargs)
        return (prim_to_cons(W, gamma) - U + dt_dx * (F[:, 1:] - F[:, :-1])) / scale, F, n_fallback

    R, F, n_fallback = residual(W)
    for it in range(max_iter + 1):
        if np.max(np.abs(R)) <= tol:
            return True, W, F, n_fallback, it
        if it == max_iter:
            return False, W, F, n_fallback, it
        dW = solve_banded(residual_jacobian(W, dt_dx, flux, phi, gamma, flux_kwargs), -R * scale)
        cut = max(np.max(-dW[0] / W[0]), np.max(-dW[2] / W[2]))
        step = min(1.0, 0.8 / cut) if cut > 0 else 1.0
        norm = np.linalg.norm(R)
        for _ in range(8):
            R, F, n_fallback = residual(W + step * dW)
            if np.linalg.norm(R) < norm:
                break
            step *= 0.5
        else:
            step *= 2.0  # nothing helped: keep the shortest step tried
        W = W + step * dW


def backward_euler_step(U, dt, dx, flux, phi, gamma=GAMMA, flux_kwargs=None, tol=1e-10,
                        max_iter=50):
    """One step U^{n+1} = U^n + dt L(U^{n+1}). Returns (U, F_left, F_right, n_fallback, n_newton).

    Newton starts from U^n. If that guess is too far away, the same step is solved by
    continuation: for a fraction s of dt first, whose solution is the next guess, up to s = 1.
    Only the last solve, always from U^n over the full dt, is the time step.
    """
    W = cons_to_prim(U, gamma)
    s, ds, n_newton = 0.0, 1.0, 0
    while s < 1.0:
        s_try = min(1.0, s + ds)
        ok, W_new, F, n_fallback, it = newton(W, U, s_try * dt / dx, flux, phi, gamma,
                                              flux_kwargs, tol, max_iter)
        n_newton += it
        if ok:
            s, W = s_try, W_new
        else:
            ds *= 0.5
            if ds < 1e-3:
                raise NewtonError(f"Newton did not converge for dt = {dt:.3g}")
    return prim_to_cons(W, gamma), F[:, 0], F[:, -1], n_fallback, n_newton
