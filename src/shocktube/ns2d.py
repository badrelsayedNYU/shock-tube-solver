"""Supersonic flow around a whole circular cylinder: 2D laminar Navier-Stokes (and Euler) on an O-grid.

This extends the windward-half Euler blunt-body solver (`blunt2d`) in two ways:

1. The grid wraps all the way round the cylinder (periodic in the angular index), so the flow
   behind the body is computed: the expansion round the shoulders, separation, the near wake and
   the recompression shocks that close it.
2. Viscous stresses and heat conduction are added (compressible laminar Navier-Stokes):
   Stokes' hypothesis, Sutherland's viscosity law, constant Prandtl number, no-slip adiabatic wall.
   Setting `Re=None` turns them off and recovers the Euler equations on the same grid.

No turbulence model is included. The equations are only physical where the flow really is laminar,
so the viscous cases are run at low Reynolds number (Re_D of order 10^3).

Grid
  Cylinder of radius R = 1 centred at the origin, free stream along +x. theta is measured from the
  -x axis (theta = 0 is the stagnation line, theta = +/-180 deg the wake axis); x = -r cos(theta),
  y = r sin(theta) on the wall. The outer boundary is a circle shifted downstream (centre x_c,
  radius R_o) so the grid reaches only a little way upstream, where the bow shock is close, and far
  downstream, where the wake is. Grid lines in i join the wall point and the outer point at the same
  theta. Spacing in i grows geometrically from a small first cell at the wall (to resolve the
  boundary layer) up to a cap, then stays uniform.

Discretization
  Inviscid part as in `blunt2d`: MUSCL on primitive variables, HLLC flux, switched to HLL
  (Einfeldt) in cells next to strong pressure jumps so the bow shock cannot develop the carbuncle.
  Viscous part: cell gradients by Green-Gauss, face gradients by averaging the two cell gradients
  and replacing their component along the line of centres with the direct difference (the usual
  "edge-normal correction", second order and free of odd-even decoupling). SSP-RK2 in pseudo-time
  with local time steps limited by both the convective and the viscous stability bounds.

Boundary conditions
  wall: no-slip, adiabatic (Euler: slip wall). The inviscid flux uses the mirrored (slip) ghost
        state so the Riemann solver adds no artificial shear; the viscous flux applies u = 0 and
        dT/dn = 0 directly.
  outer circle: supersonic inflow takes the free stream; outflow extrapolates from inside, and
        where the outflow is subsonic (the wake core) the pressure is set to the free-stream value.
  theta: periodic.

Nondimensionalization: rho_inf = 1, a_inf = 1 (so T_inf = 1 with T = gamma p / rho = a^2),
u_inf = M_inf, R = 1, D = 2. mu_inf = rho_inf u_inf D / Re_D. c_p = 1/(gamma - 1), k = mu c_p / Pr.
"""

from dataclasses import dataclass, field

import numpy as np

from shocktube import blunt2d as b
from shocktube.reconstruction import get_limiter

GAMMA = b.GAMMA
NG = b.NG
PR = 0.72
SUTHERLAND_S = 110.56     # K (Fluent default)
T_INF_DEFAULT = 220.0     # K, free-stream static temperature (only enters through Sutherland's law)


# ---------------------------------------------------------------- grid

def wall_spacing_fractions(Ni, h1, growth=1.06, hmax=None):
    """Node fractions s_0 = 0 ... s_Ni = 1 along each i-line: first spacing h1 (as a fraction of the
    line length), growing by `growth` per cell up to `hmax`, then uniform. Scaled to end at 1."""
    h = h1 * growth ** np.arange(Ni)
    if hmax is not None:
        h = np.minimum(h, hmax)
    s = np.concatenate([[0.0], np.cumsum(h)])
    return s / s[-1]


def make_full_grid(Ni=160, Nj=256, h1=0.004, growth=1.06, x_c=3.0, R_o=7.0, hmax=None):
    """O-grid around the whole unit cylinder. h1 and hmax are in units of R on the shortest i-line
    (the stagnation line, length R_o - x_c - 1). Returns a `blunt2d.Grid`."""
    L_min = R_o - x_c - 1.0
    if L_min <= 0.5:
        raise ValueError("outer circle must enclose the cylinder with room upstream")
    hmax = hmax if hmax is not None else 0.12
    s = wall_spacing_fractions(Ni, h1 / L_min, growth, hmax / L_min)
    th = np.linspace(-np.pi, np.pi, Nj + 1)
    xw, yw = -np.cos(th), np.sin(th)
    xo, yo = x_c - R_o * np.cos(th), R_o * np.sin(th)
    xn = xw[None, :] + s[:, None] * (xo - xw)[None, :]
    yn = yw[None, :] + s[:, None] * (yo - yw)[None, :]
    # close the seam exactly
    xn[:, -1], yn[:, -1] = xn[:, 0], yn[:, 0]

    dx, dy = xn[:, 1:] - xn[:, :-1], yn[:, 1:] - yn[:, :-1]
    Si = np.array([-dy, dx])
    dx, dy = xn[1:, :] - xn[:-1, :], yn[1:, :] - yn[:-1, :]
    Sj = np.array([dy, -dx])
    xc = 0.25 * (xn[:-1, :-1] + xn[1:, :-1] + xn[:-1, 1:] + xn[1:, 1:])
    yc = 0.25 * (yn[:-1, :-1] + yn[1:, :-1] + yn[:-1, 1:] + yn[1:, 1:])
    x1, y1 = xn[:-1, :-1], yn[:-1, :-1]
    x2, y2 = xn[1:, :-1], yn[1:, :-1]
    x3, y3 = xn[1:, 1:], yn[1:, 1:]
    x4, y4 = xn[:-1, 1:], yn[:-1, 1:]
    area = 0.5 * np.abs((x1 * y2 - x2 * y1) + (x2 * y3 - x3 * y2) + (x3 * y4 - x4 * y3) + (x4 * y1 - x1 * y4))
    return b.Grid(xn, yn, xc, yc, area, Si, Sj, np.hypot(xn[:, Nj // 2], yn[:, Nj // 2]), th)


# ---------------------------------------------------------------- gas model

@dataclass
class Gas:
    M_inf: float
    Re_D: float | None = None          # None: inviscid (Euler)
    T_inf_K: float = T_INF_DEFAULT
    Pr: float = PR
    g: float = GAMMA

    @property
    def viscous(self):
        return self.Re_D is not None

    @property
    def mu_inf(self):
        return 2.0 * self.M_inf / self.Re_D

    def mu(self, T):
        """Sutherland's law in nondimensional form (T = 1 is the free stream)."""
        S = SUTHERLAND_S / self.T_inf_K
        return self.mu_inf * T**1.5 * (1.0 + S) / (T + S)

    @property
    def cp(self):
        return 1.0 / (self.g - 1.0)


# ---------------------------------------------------------------- boundary ghosts (inviscid)

def _unit(S):
    ln = np.hypot(S[0], S[1])
    return S[0] / ln, S[1] / ln


def _outer_state(Wi, nx, ny, Winf, g):
    """Characteristic-type outer boundary state from the interior state Wi (4, Nj) and the outward
    unit normal (nx, ny)."""
    rho, u, v, p = Wi
    a = np.sqrt(g * p / rho)
    vn = u * nx + v * ny
    out = Wi.copy()
    inflow = vn < 0.0
    out[:, inflow] = np.broadcast_to(Winf[:, None], (4, Wi.shape[1]))[:, inflow]
    sub_out = (~inflow) & (vn < a)
    out[3, sub_out] = Winf[3]
    return out


def ghosts_full(W, grid, Winf, g=GAMMA):
    """Pad primitive W (4, Ni, Nj) with NG ghost layers: slip-mirror wall, characteristic outer
    boundary, periodic in j."""
    Ni, Nj = grid.shape
    P = np.empty((4, Ni + 2 * NG, Nj + 2 * NG))
    P[:, NG:-NG, NG:-NG] = W
    nx, ny = _unit(grid.Si[:, 0])
    for k in range(NG):
        src = W[:, k, :]
        un = src[1] * nx + src[2] * ny
        P[0, NG - 1 - k, NG:-NG] = src[0]
        P[1, NG - 1 - k, NG:-NG] = src[1] - 2.0 * un * nx
        P[2, NG - 1 - k, NG:-NG] = src[2] - 2.0 * un * ny
        P[3, NG - 1 - k, NG:-NG] = src[3]
    nx, ny = _unit(grid.Si[:, -1])
    ob = _outer_state(W[:, -1, :], nx, ny, Winf, g)
    for k in range(NG):
        P[:, Ni + NG + k, NG:-NG] = ob
    P[:, :, :NG] = P[:, :, Nj:Nj + NG]
    P[:, :, -NG:] = P[:, :, NG:2 * NG]
    return P


# ---------------------------------------------------------------- inviscid flux with shock switch

def _shock_cells(P, threshold):
    """Cells (interior) next to a strong pressure jump: max neighbour pressure ratio > threshold,
    dilated by one cell in both index directions."""
    p = P[3]
    c = p[NG:-NG, NG:-NG]
    r = np.ones_like(c)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = p[NG + di:p.shape[0] - NG + di, NG + dj:p.shape[1] - NG + dj]
        r = np.maximum(r, np.maximum(nb / c, c / nb))
    f = r > threshold
    d = f.copy()
    d[1:] |= f[:-1]
    d[:-1] |= f[1:]
    d |= np.roll(f, 1, axis=1) | np.roll(f, -1, axis=1)
    return d


def inviscid_flux_terms(W, grid, Winf, phi, g=GAMMA, shock_threshold=1.5, ghosts=None):
    """Inviscid face fluxes F.S on i-faces (4, Ni+1, Nj) and j-faces (4, Ni, Nj+1).
    ghosts: optional ghosts(W) returning the padded primitive array (manufactured-solution tests)."""
    P = ghosts(W) if ghosts else ghosts_full(W, grid, Winf, g)
    WLi, WRi = b._muscl(P, phi, axis=1)
    WLj, WRj = b._muscl(P, phi, axis=2)
    Fi = b.face_flux(b.hllc, WLi, WRi, grid.Si, g)
    Fj = b.face_flux(b.hllc, WLj, WRj, grid.Sj, g)
    if shock_threshold:
        sc = _shock_cells(P, shock_threshold)
        Ni, Nj = grid.shape
        mi = np.zeros((Ni + 1, Nj), bool)
        mi[:-1] |= sc
        mi[1:] |= sc
        mj = np.zeros((Ni, Nj + 1), bool)
        mj[:, :-1] |= sc
        mj[:, 1:] |= sc
        mj[:, 0] |= sc[:, -1]
        mj[:, -1] |= sc[:, 0]
        if mi.any():
            Fi[:, mi] = b.face_flux(b.hll, WLi[:, mi], WRi[:, mi], grid.Si[:, mi], g)
        if mj.any():
            Fj[:, mj] = b.face_flux(b.hll, WLj[:, mj], WRj[:, mj], grid.Sj[:, mj], g)
    return Fi, Fj


# ---------------------------------------------------------------- viscous fluxes

@dataclass
class _ViscGeom:
    """Geometry the viscous operator needs, computed once per grid."""
    xcg: np.ndarray      # cell centres with one ghost layer in i (Ni+2, Nj)
    ycg: np.ndarray
    ti: np.ndarray       # unit vector from cell (i-1) to cell (i) across i-faces (2, Ni+1, Nj)
    di: np.ndarray       # distance between those centres (Ni+1, Nj)
    tj: np.ndarray       # same across j-faces (2, Ni, Nj+1), periodic
    dj: np.ndarray


def visc_geometry(grid):
    Ni, Nj = grid.shape
    xc, yc = grid.xc, grid.yc
    # mirror the first/last cell centres across the wall/outer faces
    def mirror(xc_row, yc_row, xn_row, yn_row, S):
        xf = 0.5 * (xn_row[:-1] + xn_row[1:])
        yf = 0.5 * (yn_row[:-1] + yn_row[1:])
        nx, ny = _unit(S)
        dn = (xf - xc_row) * nx + (yf - yc_row) * ny
        return xc_row + 2 * dn * nx, yc_row + 2 * dn * ny
    xw, yw = mirror(xc[0], yc[0], grid.xn[0], grid.yn[0], grid.Si[:, 0])
    xo, yo = mirror(xc[-1], yc[-1], grid.xn[-1], grid.yn[-1], grid.Si[:, -1])
    xcg = np.vstack([xw, xc, xo])
    ycg = np.vstack([yw, yc, yo])
    dx, dy = xcg[1:] - xcg[:-1], ycg[1:] - ycg[:-1]
    di = np.hypot(dx, dy)
    ti = np.array([dx / di, dy / di])
    xe = np.concatenate([xc[:, -1:], xc, xc[:, :1]], axis=1)
    ye = np.concatenate([yc[:, -1:], yc, yc[:, :1]], axis=1)
    dx, dy = xe[:, 1:] - xe[:, :-1], ye[:, 1:] - ye[:, :-1]
    dj = np.hypot(dx, dy)
    tj = np.array([dx / dj, dy / dj])
    return _ViscGeom(xcg, ycg, ti, di, tj, dj)


def _green_gauss(q_i, q_j, grid):
    """Cell gradient of a scalar from its face values on i-faces (Ni+1, Nj) and j-faces (Ni, Nj+1)."""
    gx = (q_i[1:] * grid.Si[0, 1:] - q_i[:-1] * grid.Si[0, :-1]
          + q_j[:, 1:] * grid.Sj[0, :, 1:] - q_j[:, :-1] * grid.Sj[0, :, :-1]) / grid.area
    gy = (q_i[1:] * grid.Si[1, 1:] - q_i[:-1] * grid.Si[1, :-1]
          + q_j[:, 1:] * grid.Sj[1, :, 1:] - q_j[:, :-1] * grid.Sj[1, :, :-1]) / grid.area
    return gx, gy


def viscous_flux_terms(W, grid, gas, vg, ghost_rows=(None, None)):
    """Viscous face fluxes Fv.S on i-faces and j-faces (same shapes as the inviscid ones).
    ghost_rows: optional primitive states (4, Nj) at the mirrored wall and outer centres
    (vg.xcg[0], vg.xcg[-1]) replacing the wall / outer conditions (manufactured-solution tests)."""
    g = gas.g
    rho, u, v, p = W
    T = g * p / rho
    # ghost values in i: wall no-slip adiabatic, outer zero-gradient
    ug = np.vstack([-u[:1], u, u[-1:]])
    vg_ = np.vstack([-v[:1], v, v[-1:]])
    Tg = np.vstack([T[:1], T, T[-1:]])
    wall = ghost_rows[0] is None
    for row, Wg in ((0, ghost_rows[0]), (-1, ghost_rows[1])):
        if Wg is not None:
            ug[row], vg_[row], Tg[row] = Wg[1], Wg[2], g * Wg[3] / Wg[0]
    # periodic extension in j
    ext = lambda q: np.concatenate([q[:, -1:], q, q[:, :1]], axis=1)
    ue, ve, Te = ext(u), ext(v), ext(T)

    def face_vals(qg, qe):
        return 0.5 * (qg[1:] + qg[:-1]), 0.5 * (qe[:, 1:] + qe[:, :-1])

    grads = {}
    for name, qg, qe in (("u", ug, ue), ("v", vg_, ve), ("T", Tg, Te)):
        qi, qj = face_vals(qg, qe)
        grads[name] = (_green_gauss(qi, qj, grid), qg, qe)

    def face_grad(name, axis):
        (gx, gy), qg, qe = grads[name]
        if axis == 1:
            gxg = np.vstack([gx[:1], gx, gx[-1:]])
            gyg = np.vstack([gy[:1], gy, gy[-1:]])
            ax, ay = 0.5 * (gxg[1:] + gxg[:-1]), 0.5 * (gyg[1:] + gyg[:-1])
            if wall and name in ("u", "v"):  # at the no-slip wall only the normal derivative survives
                ax[0], ay[0] = 0.0, 0.0
            t, d, dq = vg.ti, vg.di, qg[1:] - qg[:-1]
        else:
            gxe, gye = ext(gx), ext(gy)
            ax, ay = 0.5 * (gxe[:, 1:] + gxe[:, :-1]), 0.5 * (gye[:, 1:] + gye[:, :-1])
            t, d, dq = vg.tj, vg.dj, qe[:, 1:] - qe[:, :-1]
        corr = dq / d - (ax * t[0] + ay * t[1])
        return ax + corr * t[0], ay + corr * t[1]

    out = []
    for axis, S in ((1, grid.Si), (2, grid.Sj)):
        ux, uy = face_grad("u", axis)
        vx, vy = face_grad("v", axis)
        Tx, Ty = face_grad("T", axis)
        if axis == 1:
            uf, vf = 0.5 * (ug[1:] + ug[:-1]), 0.5 * (vg_[1:] + vg_[:-1])
            Tf = 0.5 * (Tg[1:] + Tg[:-1])
        else:
            uf, vf = 0.5 * (ue[:, 1:] + ue[:, :-1]), 0.5 * (ve[:, 1:] + ve[:, :-1])
            Tf = 0.5 * (Te[:, 1:] + Te[:, :-1])
        mu = gas.mu(Tf)
        k = mu * gas.cp / gas.Pr
        div = ux + vy
        txx = mu * (2.0 * ux - 2.0 / 3.0 * div)
        tyy = mu * (2.0 * vy - 2.0 / 3.0 * div)
        txy = mu * (uy + vx)
        Sx, Sy = S
        F = np.array([np.zeros_like(Sx),
                      txx * Sx + txy * Sy,
                      txy * Sx + tyy * Sy,
                      (uf * txx + vf * txy + k * Tx) * Sx + (uf * txy + vf * tyy + k * Ty) * Sy])
        if axis == 1 and wall:   # adiabatic wall: no conduction through it (and no work, since u = 0 there)
            F[3, 0] = 0.0
        out.append(F)
    return out


# ---------------------------------------------------------------- residual and time step

def residual(U, grid, Winf, gas, phi, vg=None, shock_threshold=1.5, source=None, ghosts=None,
             visc_ghost_rows=(None, None)):
    """dU/dt = R(U). source, ghosts and visc_ghost_rows are hooks for the manufactured-solution
    tests (see mms.py); the defaults give the physical boundary conditions."""
    W = b.cons_to_prim(U, gas.g)
    Fi, Fj = inviscid_flux_terms(W, grid, Winf, phi, gas.g, shock_threshold, ghosts)
    if gas.viscous:
        Gi, Gj = viscous_flux_terms(W, grid, gas, vg, visc_ghost_rows)
        Fi, Fj = Fi - Gi, Fj - Gj
    R = -((Fi[:, 1:, :] - Fi[:, :-1, :]) + (Fj[:, :, 1:] - Fj[:, :, :-1])) / grid.area
    return R if source is None else R + source


def local_dt(U, grid, gas, cfl):
    g = gas.g
    rho, u, v, p = b.cons_to_prim(U, g)
    a = np.sqrt(g * p / rho)
    Sx_i, Sy_i = 0.5 * (grid.Si[0, 1:] + grid.Si[0, :-1]), 0.5 * (grid.Si[1, 1:] + grid.Si[1, :-1])
    Sx_j, Sy_j = 0.5 * (grid.Sj[0, :, 1:] + grid.Sj[0, :, :-1]), 0.5 * (grid.Sj[1, :, 1:] + grid.Sj[1, :, :-1])
    Si2, Sj2 = Sx_i**2 + Sy_i**2, Sx_j**2 + Sy_j**2
    lam = (np.abs(u * Sx_i + v * Sy_i) + a * np.sqrt(Si2)
           + np.abs(u * Sx_j + v * Sy_j) + a * np.sqrt(Sj2))
    if gas.viscous:
        T = g * p / rho
        lam_v = max(4.0 / 3.0, g / gas.Pr) * gas.mu(T) / rho * (Si2 + Sj2) / grid.area
        lam = lam + 4.0 * lam_v
    return cfl * grid.area / lam


# ---------------------------------------------------------------- driver

@dataclass
class NSResult:
    grid: b.Grid
    W: np.ndarray
    gas: Gas
    iterations: int
    residuals: np.ndarray
    converged: bool
    history: dict = field(default_factory=dict)

    @property
    def M_inf(self):
        return self.gas.M_inf


def solve(gas, grid=None, W0=None, limiter="vanleer", cfl=0.8, first_order_iters=2000,
          max_iters=40000, tol=1e-6, shock_threshold=1.5, monitor_every=200, verbose=False,
          callback=None):
    """March to steady state with SSP-RK2 and local time steps. W0: optional starting solution
    (primitive, on this grid). Convergence: density-residual L2 norm below `tol` relative to its
    maximum over the first 100 iterations, or `callback(result)` (called every `monitor_every`
    iterations) returning True."""
    grid = grid or make_full_grid()
    Winf = b.freestream(gas.M_inf, gas.g)
    Ni, Nj = grid.shape
    if W0 is None:
        U = np.broadcast_to(b.prim_to_cons(Winf, gas.g)[:, None, None], (4, Ni, Nj)).copy()
    else:
        U = b.prim_to_cons(W0, gas.g)
        first_order_iters = 0
    vg = visc_geometry(grid) if gas.viscous else None
    phi2, phi1 = get_limiter(limiter), get_limiter("none")
    res_hist, ref = [], 0.0
    hist = {"it": [], "cd": [], "standoff": []}
    converged = False
    for it in range(1, max_iters + 1):
        phi = phi1 if it <= first_order_iters else phi2
        dt = local_dt(U, grid, gas, cfl)
        R0 = residual(U, grid, Winf, gas, phi, vg, shock_threshold)
        U1 = U + dt * R0
        U = 0.5 * U + 0.5 * (U1 + dt * residual(U1, grid, Winf, gas, phi, vg, shock_threshold))
        rn = float(np.sqrt(np.mean(R0[0] ** 2)))
        if not np.isfinite(rn):
            raise FloatingPointError(f"solution diverged at iteration {it}")
        if it <= 100:
            ref = max(ref, rn)
        res_hist.append(rn / ref)
        if monitor_every and it % monitor_every == 0:
            res = NSResult(grid, b.cons_to_prim(U, gas.g), gas, it, np.array(res_hist), False)
            hist["it"].append(it)
            hist["cd"].append(drag_coefficient(res)[0])
            try:
                hist["standoff"].append(shock_standoff(res))
            except RuntimeError:
                hist["standoff"].append(np.nan)
            if verbose:
                print(f"  it {it:6d}  res {rn / ref:.2e}  Cd {hist['cd'][-1]:.4f}  standoff {hist['standoff'][-1]:.4f}",
                      flush=True)
            if callback and callback(res):
                converged = True
                break
        if it > first_order_iters + 500 and rn / ref < tol:
            converged = True
            break
    return NSResult(grid, b.cons_to_prim(U, gas.g), gas, it, np.array(res_hist), converged, hist)


# ---------------------------------------------------------------- post-processing

def mach_field(res):
    rho, u, v, p = res.W
    return np.hypot(u, v) / np.sqrt(res.gas.g * p / rho)


def _ray(res, theta_deg):
    """Cells along the i-line nearest theta (average of the two rays either side of a node)."""
    Nj = res.grid.shape[1]
    jn = int(round((np.deg2rad(theta_deg) + np.pi) / (2 * np.pi) * Nj)) % Nj
    a, c = (jn - 1) % Nj, jn % Nj
    W = 0.5 * (res.W[:, :, a] + res.W[:, :, c])
    x = 0.5 * (res.grid.xc[:, a] + res.grid.xc[:, c])
    y = 0.5 * (res.grid.yc[:, a] + res.grid.yc[:, c])
    return x, y, W


def shock_standoff(res):
    """Standoff Delta/R on the stagnation line, same midpoint-pressure definition as blunt2d."""
    x, y, W = _ray(res, 0.0)
    r = np.hypot(x, y)
    p = W[3]
    p_inf = 1.0 / res.gas.g
    p_mid = 0.5 * (p_inf + p_inf * b.normal_shock_pressure_ratio(res.M_inf, res.gas.g))
    for i in range(len(r) - 1, 0, -1):
        if p[i] < p_mid <= p[i - 1]:
            return r[i] + (p_mid - p[i]) * (r[i - 1] - r[i]) / (p[i - 1] - p[i]) - 1.0
    raise RuntimeError("no shock found on the stagnation line")


def stagnation_pressure(res):
    x, y, W = _ray(res, 0.0)
    r = np.hypot(x, y)
    p0 = W[3, 0] + (W[3, 0] - W[3, 1]) * (r[0] - 1.0) / (r[1] - r[0])
    return p0 / (1.0 / res.gas.g)


def wall_normal_distance(grid):
    """Distance from each wall face to its first cell centre along the wall normal, the same one the
    viscous flux uses. The grid lines lean away from the normal, so the straight-line distance
    between the two points is longer and would underestimate the wall shear."""
    xf = 0.5 * (grid.xn[0, 1:] + grid.xn[0, :-1])
    yf = 0.5 * (grid.yn[0, 1:] + grid.yn[0, :-1])
    nx, ny = _unit(grid.Si[:, 0])
    return (grid.xc[0] - xf) * nx + (grid.yc[0] - yf) * ny


def wall_distributions(res):
    """theta (deg, cell centres), wall pressure coefficient Cp, skin-friction coefficient Cf
    (signed: positive when the near-wall flow runs from the stagnation point towards the wake on
    the upper side), and wall temperature T_w/T_inf. Upper side is theta > 0."""
    g = res.gas.g
    grid = res.grid
    th = 0.5 * (grid.theta_nodes[1:] + grid.theta_nodes[:-1])
    rho, u, v, p = res.W[:, 0, :]
    # wall pressure: first-cell value (zero normal pressure gradient at the wall)
    q_inf = 0.5 * 1.0 * res.M_inf**2
    Cp = (p - 1.0 / g) / q_inf
    Tw = g * p / rho
    if res.gas.viscous:
        dn = wall_normal_distance(grid)
        # tangent pointing towards increasing theta (round the body from the nose to the wake on top)
        tx, ty = np.sin(th), np.cos(th)
        ut = u * tx + v * ty
        tau = res.gas.mu(Tw) * ut / dn
        Cf = tau / q_inf
    else:
        Cf = np.zeros_like(Cp)
    return np.rad2deg(th), Cp, Cf, Tw


def drag_coefficient(res):
    """Cd = drag per unit span / (q_inf D): pressure part and friction part from the wall cells."""
    grid = res.grid
    g = res.gas.g
    p = res.W[3, 0, :]
    # The wall face vectors Si[:, 0] point out of the body into the fluid, so the pressure force on
    # the body is -sum (p - p_inf) Si (the constant p_inf integrates to zero round a closed body).
    Sx = grid.Si[0, 0]
    Fp = -np.sum((p - 1.0 / g) * Sx)
    Ff = 0.0
    if res.gas.viscous:
        th, Cp, Cf, Tw = wall_distributions(res)
        thr = np.deg2rad(th)
        tx = np.sin(thr)
        ds = np.hypot(grid.Si[0, 0], grid.Si[1, 0])
        q_inf = 0.5 * res.M_inf**2
        Ff = np.sum(Cf * q_inf * tx * ds)
    q_inf = 0.5 * res.M_inf**2
    D = 2.0
    return (Fp + Ff) / (q_inf * D), Fp / (q_inf * D), Ff / (q_inf * D)


def separation_angle(res):
    """Angle from the stagnation point (deg) where the wall shear first reverses on the upper and
    lower sides (averaged). Returns NaN for inviscid results or if no reversal is found."""
    if not res.gas.viscous:
        return np.nan
    th, Cp, Cf, Tw = wall_distributions(res)
    out = []
    up = th > 0
    t, c = th[up], Cf[up]
    k = np.where((c[:-1] > 0) & (c[1:] <= 0))[0]
    if len(k):
        i = k[0]
        out.append(t[i] + (t[i + 1] - t[i]) * c[i] / (c[i] - c[i + 1]))
    lo = th < 0
    t, c = -th[lo][::-1], -Cf[lo][::-1]
    k = np.where((c[:-1] > 0) & (c[1:] <= 0))[0]
    if len(k):
        i = k[0]
        out.append(t[i] + (t[i + 1] - t[i]) * c[i] / (c[i] - c[i + 1]))
    return float(np.mean(out)) if out else np.nan


def wake_axis(res):
    """x and axial velocity u along the wake axis (theta = 180 deg)."""
    x, y, W = _ray(res, 180.0)
    return x, W[1]


def recirculation_length(res):
    """Length of the reversed-flow region on the wake axis, from the rear stagnation point
    (x/R = 1) to where u turns positive, in units of R. 0 if there is no reversed flow."""
    x, u = wake_axis(res)
    if u[0] >= 0:
        return 0.0
    k = np.where((u[:-1] < 0) & (u[1:] >= 0))[0]
    if not len(k):
        return np.nan
    i = k[0]
    xr = x[i] + (x[i + 1] - x[i]) * (-u[i]) / (u[i + 1] - u[i])
    return float(xr - 1.0)
