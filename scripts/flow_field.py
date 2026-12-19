"""Mach-number field in the house CFD style: smooth colour, streamlines, white M = 1 line, plain labels."""

import matplotlib.patheffects as pe
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, zoom

import house_style as hs


def _close(a, n=1):
    """Repeat n columns past the seam of a full O-grid."""
    return np.concatenate([a, a[:, :n]], axis=1)


def draw(ax, x, y, mach, u, v, R, seeds, xlim, ylim, free_stream=4.0, wrap=False):
    """Draw cell-centre data on a structured grid round a cylinder of radius R. Returns the mappable.

    `wrap` joins the two ends of a full O-grid. Streamlines start at `seeds`; u and v may be in any
    one unit because only their direction matters.
    """
    s = hs.current().line_scale
    cmap, norm = hs.mach_thermal(free_stream)
    ax.set_facecolor(cmap(norm(free_stream)))     # upstream of the grid arc: undisturbed free stream
    c = _close if wrap else (lambda a: a)
    m = ax.pcolormesh(c(x), c(y), c(mach), shading="gouraud", cmap=cmap, norm=norm, rasterized=True)

    # M = 1 traced on a 4x bilinear refinement with a half-cell smoothing (shifts it by well under a
    # cell). On an O-grid, pad past the seam before smoothing so the line closes there.
    pad = 6 if wrap else 0
    f = lambda a: zoom(np.concatenate([a[:, -pad:], a, a[:, :pad + 1]], axis=1) if wrap else a, 4, order=1)
    cut = slice(4 * pad - 4, -4 * pad + 4) if wrap else slice(None)
    ax.contour(f(x)[:, cut], f(y)[:, cut], gaussian_filter(f(mach), 2.0, mode="nearest")[:, cut],
               levels=[1.0], colors=hs.KEY_LINE, linewidths=1.3 * s)

    gx, gy = np.linspace(*xlim, 700), np.linspace(*ylim, 501)
    X, Y = np.meshgrid(gx, gy)
    pts = np.c_[x.ravel(), y.ravel()]
    U, V = griddata(pts, u.ravel(), (X, Y)), griddata(pts, v.ravel(), (X, Y))
    out = np.isnan(U)
    U[out], V[out] = np.nanmax(u), 0.0
    body = X**2 + Y**2 < R**2
    ax.streamplot(gx, gy, np.ma.masked_where(body, U), np.ma.masked_where(body, V), color="black",
                  linewidth=0.6 * s, start_points=seeds, density=30, broken_streamlines=False,
                  arrowsize=0.7 * s, arrowstyle="->", num_arrows=6, zorder=2)
    t = np.linspace(0, 2 * np.pi, 300)
    ax.fill(R * np.cos(t), R * np.sin(t), color="#9A9A9A", ec="black", lw=0.8 * s, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(False)
    return m


def vortex_loops(ax, x, y, rho, u, R):
    """Closed streamlines of the recirculation bubble: contours of the stream function, the integral
    of rho u dy from the wake axis. streamplot cannot close such small loops reliably."""
    hx, hy = np.linspace(0.8 * R, 1.7 * R, 300), np.linspace(0, 0.5 * R, 301)
    X, Y = np.meshgrid(hx, hy)
    body = X**2 + Y**2 < R**2
    q = np.nan_to_num(griddata(np.c_[x.ravel(), y.ravel()], (rho * u).ravel(), (X, Y)))
    q[body] = 0.0
    psi = np.zeros_like(q)
    psi[1:] = np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(hy)[:, None], axis=0)
    if psi.min() >= 0:
        return                                    # no reversed flow
    for side in (1, -1):
        ax.contour(X, side * Y, np.ma.masked_where(body, psi), levels=np.array([0.8, 0.45, 0.12]) * psi.min(),
                   colors="0.8", linewidths=0.6 * hs.current().line_scale, linestyles="solid")


def label(ax, m, text, xy, mach, point=None, color="white"):
    """Bold text on the field with a halo in the colour of the local Mach number, so streamlines break
    cleanly round it; `point` adds a thin leader to the feature."""
    s = hs.current().line_scale
    ax.annotate(text, xy=point or xy, xytext=xy, color=color, fontweight="bold", ha="center", va="center",
                zorder=6, path_effects=[pe.withStroke(linewidth=4 * s, foreground=m.cmap(m.norm(mach)))],
                arrowprops=None if point is None else dict(arrowstyle="-", color="black", lw=0.8 * s,
                                                           shrinkA=2, shrinkB=0))


def colorbar(fig, m, ax, free_stream=4, **kw):
    cb = fig.colorbar(m, ax=ax, ticks=np.arange(0, free_stream + 0.5), **kw)
    cb.set_label("Mach number $M$")
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.6 * hs.current().line_scale)
    return cb


def seeds(x0, offsets):
    return [(x0, side * k) for k in offsets for side in (1, -1)]
