"""Method of manufactured solutions (MMS) for the 2D Euler and Navier-Stokes operators.

A smooth field W(x, y) = (rho, u, v, p) is chosen, the source that makes it an exact steady
solution is added to the residual, and the discrete steady state is compared with W on a sequence
of refined grids. The error must fall at the scheme's formal order (2 for MUSCL + Green-Gauss).

The source of each cell is the cell-averaged divergence of the exact flux,
    S = (1/A) sum over faces of the integral of (F - Fv)(W_exact) . n ds,
with 3-point Gauss quadrature on each (straight) face, so it is exact to well beyond second order
and needs no symbolic algebra. Gradients for the viscous flux use complex-step differentiation,
which is exact to round-off: the fields below are written with complex-safe NumPy functions.

The module only needs a grid (node coordinates and face vectors), so other codes can reuse it.
"""

import numpy as np

GAMMA = 1.4
_XI = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_WG = np.array([5.0, 8.0, 5.0]) / 18.0          # Gauss weights on [0, 1]
_T = 0.5 * (1.0 + _XI)                           # Gauss points on [0, 1]


# ---------------------------------------------------------------- manufactured fields

def euler_field(x, y):
    """Smooth supersonic field (M about 2), defined everywhere, for the inviscid operator."""
    rho = 1.0 + 0.10 * np.sin(0.8 * x + 0.3) * np.cos(0.6 * y)
    u = 2.0 + 0.15 * np.cos(0.5 * x - 0.4 * y)
    v = 0.30 + 0.10 * np.sin(0.7 * x + 0.5 * y + 0.2)
    p = 1.0 / GAMMA + 0.08 * np.cos(0.6 * x + 0.2) * np.sin(0.7 * y + 0.4)
    return np.array([rho, u, v, p])


def wall_field(x, y):
    """Field around the unit cylinder that satisfies the no-slip adiabatic wall exactly:
    u = v = 0 at r = 1, and rho, p (hence T) have zero normal gradient there."""
    r = np.sqrt(x * x + y * y)
    s = r - 1.0
    rho = 1.0 + 0.2 * s * s * np.cos(0.7 * y)
    u = s * (0.8 + 0.2 * np.sin(0.5 * y + 0.3))
    v = s * 0.3 * np.cos(0.6 * x)
    p = 1.0 / GAMMA + 0.1 * s * s * np.sin(0.5 * x + 0.2)
    return np.array([rho, u, v, p])


def gradient(f, x, y, h=1e-30):
    """d/dx and d/dy of every component of f by the complex step (exact to round-off)."""
    return f(x + 1j * h, y).imag / h, f(x, y + 1j * h).imag / h


# ---------------------------------------------------------------- exact fluxes

def inviscid_flux(W, Sx, Sy, g=GAMMA):
    rho, u, v, p = W
    un = u * Sx + v * Sy
    E = p / (g - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.array([rho * un, rho * u * un + p * Sx, rho * v * un + p * Sy, un * (E + p)])


def viscous_flux(f, x, y, Sx, Sy, gas):
    """Viscous flux Fv . S with the same constitutive laws as ns2d (Stokes, Sutherland, Pr)."""
    g = gas.g
    rho, u, v, p = f(x, y)
    (rx, ux, vx, px), (ry, uy, vy, py) = gradient(f, x, y)
    T = g * p / rho
    Tx, Ty = g * (px * rho - p * rx) / rho**2, g * (py * rho - p * ry) / rho**2
    mu = gas.mu(T)
    k = mu * gas.cp / gas.Pr
    div = ux + vy
    txx, tyy, txy = mu * (2 * ux - 2 / 3 * div), mu * (2 * vy - 2 / 3 * div), mu * (uy + vx)
    return np.array([np.zeros_like(Sx), txx * Sx + txy * Sy, txy * Sx + tyy * Sy,
                     (u * txx + v * txy + k * Tx) * Sx + (u * txy + v * tyy + k * Ty) * Sy])


def _face_integral(f, xa, ya, xb, yb, Sx, Sy, gas):
    total = 0.0
    for t, w in zip(_T, _WG):
        x, y = xa + t * (xb - xa), ya + t * (yb - ya)
        F = inviscid_flux(f(x, y), Sx, Sy, gas.g if gas else GAMMA)
        if gas is not None and gas.viscous:
            F = F - viscous_flux(f, x, y, Sx, Sy, gas)
        total = total + w * F
    return total


def source(f, grid, gas=None):
    """Cell source (4, Ni, Nj) that makes f an exact steady solution of dU/dt = R(U) + S.
    gas: an ns2d.Gas for the viscous terms, or None for Euler (gamma = 1.4)."""
    xn, yn = grid.xn, grid.yn
    Fi = _face_integral(f, xn[:, :-1], yn[:, :-1], xn[:, 1:], yn[:, 1:], grid.Si[0], grid.Si[1], gas)
    Fj = _face_integral(f, xn[:-1, :], yn[:-1, :], xn[1:, :], yn[1:, :], grid.Sj[0], grid.Sj[1], gas)
    return ((Fi[:, 1:] - Fi[:, :-1]) + (Fj[:, :, 1:] - Fj[:, :, :-1])) / grid.area


# ---------------------------------------------------------------- exact ghost cells

def ghost_centres(grid, ng, periodic_j=False):
    """Cell centres padded with ng ghost layers, extrapolated linearly along the grid lines
    (wrapped in j for a periodic O-grid)."""
    pad = lambda a: np.pad(a, ((ng, ng), (0, 0)), mode="reflect", reflect_type="odd")
    xc, yc = pad(grid.xc), pad(grid.yc)
    if periodic_j:
        wrap = lambda a: np.pad(a, ((0, 0), (ng, ng)), mode="wrap")
    else:
        wrap = lambda a: np.pad(a, ((0, 0), (ng, ng)), mode="reflect", reflect_type="odd")
    return wrap(xc), wrap(yc)


def exact_ghosts(f, grid, ng, periodic_j=False):
    """ghosts(W, ...) callable that pads W with the exact solution at the ghost centres."""
    Wg = f(*ghost_centres(grid, ng, periodic_j))

    def ghosts(W, *args):
        P = Wg.copy()
        P[:, ng:-ng, ng:-ng] = W
        return P
    return ghosts


# ---------------------------------------------------------------- steady solve and error norms

def march(residual, U, dt, tol=1e-11, max_iters=20000):
    """SSP-RK2 with local time steps dt(U) until the density residual falls below tol (absolute).
    Returns (U, iterations, final residual)."""
    for it in range(1, max_iters + 1):
        d = dt(U)
        R0 = residual(U)
        U1 = U + d * R0
        U = 0.5 * U + 0.5 * (U1 + d * residual(U1))
        rn = float(np.sqrt(np.mean(R0[0] ** 2)))
        if not np.isfinite(rn):
            raise FloatingPointError(f"MMS run diverged at iteration {it}")
        if rn < tol:
            break
    return U, it, rn


def error_norms(W, f, grid):
    """Area-weighted L1, L2 and max norms of the density error at the cell centres."""
    e = np.abs(W[0] - f(grid.xc, grid.yc)[0])
    A = grid.area / grid.area.sum()
    return float(np.sum(A * e)), float(np.sqrt(np.sum(A * e * e))), float(e.max())


def observed_orders(h, errors):
    """Observed order between successive grids: log(e1/e2) / log(h1/h2)."""
    h, e = np.asarray(h, float), np.asarray(errors, float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
