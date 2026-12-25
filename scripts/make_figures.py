"""Regenerate every README figure (figures/) and table (results/).

Usage: python scripts/make_figures.py

Figures use the house style (scripts/house_style.py, scripts/house.mplstyle): web preset for
the README, plus LinkedIn and slide exports of the headline figure in figures/social/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import comparison
import convergence
import house_style as hs
from shocktube.cases import CASES
from shocktube.exact import exact_solution
from shocktube.gas import internal_energy
from shocktube.solver import PositivityError, solve

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
OI = hs.OKABE_ITO

# One encoding for every 1D figure: the exact solution is a black line; each numerical scheme
# gets an Okabe-Ito colour and an open marker, so curves stay apart in greyscale too.


def exact():
    """Style of the exact-solution line (scaled to the active preset)."""
    return dict(color=hs.REFERENCE, lw=1.2 * hs.current().line_scale, label="Exact", zorder=3)


FIRST_ORDER = dict(color=OI["vermillion"], marker="o")
VANLEER = dict(color=OI["blue"], marker="s")
SUPERBEE = dict(color=OI["green"], marker="^")
FLUX_STYLE = {
    "rusanov": dict(color=OI["green"], marker="o"),
    "hllc": dict(color=OI["purple"], marker="D"),
    "roe": dict(color=OI["blue"], marker="s"),
    "roe-nofix": dict(color=OI["vermillion"], marker="o"),
}
VAR_LABELS = (hs.axis_label("Density", r"\rho"), hs.axis_label("Velocity", "u"),
              hs.axis_label("Pressure", "p"), hs.axis_label("Internal energy", "e"))
X_LABEL = hs.axis_label("Position", "x")
NONDIM = r"nondimensional, $\gamma$ = %.1f"


def points(style, **kw):
    """Open markers, no connecting line: numerical cell averages."""
    out = dict(ls="none", mfc="none", ms=hs.current().line_scale * 3.4,
               mew=hs.current().line_scale * 0.8, zorder=4)
    out.update(style)
    out.update(kw)
    return out


def profile_axes(preset="web"):
    w, h = hs.figsize(preset, 0.72)
    return plt.subplots(2, 2, figsize=(w, h), sharex=True)


def plot_profiles(axes, x, W, gamma, **style):
    """Plot rho, u, p and internal energy e on a 2x2 grid of axes."""
    rho, u, p = W
    for ax, y in zip(axes.flat, (rho, u, p, internal_energy(rho, p, gamma))):
        ax.plot(x, y, **style)


def label_axes(axes):
    for ax, lab in zip(axes.flat, VAR_LABELS):
        ax.set_ylabel(lab)
    for ax in axes[-1]:
        ax.set_xlabel(X_LABEL)
    for ax in axes.flat:
        ax.set_xlim(0.0, 1.0)


def top_legend(fig, axes, ncol=None):
    """One legend for the whole figure, above the panels, so no data is covered."""
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if ncol is None:
        ncol = len(labels) if len(labels) <= 3 else 2
    # Constrained layout does not stack a suptitle above an outside legend, so the figure title
    # (if the preset draws one) becomes the legend's title: one block above the panels.
    heading = None
    if fig._suptitle is not None:
        heading = fig._suptitle.get_text()
        fig._suptitle.remove()
        fig._suptitle = None
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol, frameon=False,
               columnspacing=1.4, handletextpad=0.4, title=heading, alignment="center",
               title_fontproperties={"weight": "bold", "size": hs.current().font_pt + 1})


def fig_exact(case_name):
    """Exact solution of one test case at t_end (Toro ch. 4)."""
    case = CASES[case_name]
    x = np.linspace(0.0, 1.0, 4001)
    W = exact_solution(x, case.t_end, case.WL, case.WR, case.x0, case.gamma)

    fig, axes = profile_axes()
    plot_profiles(axes, x, W, case.gamma, **exact())
    label_axes(axes)
    hs.title(fig, f"{case.description}: exact solution, $t$ = {case.t_end} "
                  f"({NONDIM % case.gamma})")
    hs.save(fig, FIG_DIR / f"exact_{case_name}")


def fig_first_order_rusanov_sod():
    """First-order Rusanov on Sod at two resolutions vs. exact (milestone 2)."""
    case = CASES["sod"]
    x = np.linspace(0.0, 1.0, 4001)
    W = exact_solution(x, case.t_end, case.WL, case.WR, case.x0, case.gamma)

    fig, axes = profile_axes()
    plot_profiles(axes, x, W, case.gamma, **exact())
    for N, style in ((100, dict(color=OI["vermillion"], marker="o")),
                     (400, dict(color=OI["blue"], marker=".", mfc=OI["blue"], ms=2.5))):
        res = solve(case, N=N, flux="rusanov")
        plot_profiles(axes, res.x, res.W, case.gamma,
                      **points(style, label=f"Rusanov, 1st order, $N$ = {N}"))
    label_axes(axes)
    hs.title(fig, f"Sod, $t$ = {case.t_end}: first-order Rusanov vs. exact "
                  f"(CFL 0.8, {NONDIM % case.gamma})")
    top_legend(fig, axes)
    hs.save(fig, FIG_DIR / "sod_rusanov_first_order")


def fig_expansion_shock(N=100):
    """§6.5a: first-order Roe with and without the Harten fix on Case 4 (transonic fan)."""
    case = CASES["modsod"]
    x = np.linspace(0.0, 1.0, 4001)
    W = exact_solution(x, case.t_end, case.WL, case.WR, case.x0, case.gamma)

    fig, axes = profile_axes()
    plot_profiles(axes, x, W, case.gamma, **exact())
    for flux, label in (("roe-nofix", "Roe, no entropy fix"), ("roe", "Roe + Harten fix")):
        res = solve(case, N=N, flux=flux)
        plot_profiles(axes, res.x, res.W, case.gamma,
                      **points(FLUX_STYLE[flux], label=f"{label}, $N$ = {N}"))
    for ax in axes.flat:
        ax.axvline(case.x0, color=hs.GREY, ls=":", lw=0.9, zorder=2)
    axes[0, 0].plot([], [], color=hs.GREY, ls=":", lw=0.9, label=r"$x_0$ (sonic point, $x/t$ = 0)")
    label_axes(axes)
    hs.title(fig, f"Modified Sod (transonic fan), $t$ = {case.t_end}: first-order Roe "
                  f"(CFL 0.8, {NONDIM % case.gamma})")
    top_legend(fig, axes)
    hs.save(fig, FIG_DIR / "roe_expansion_shock_modsod")


def fig_positivity_123(N=100):
    """§6.5b: 123 problem, Roe with/without fix vs. Rusanov and HLLC."""
    case = CASES["123"]
    x = np.linspace(0.0, 1.0, 4001)
    W = exact_solution(x, case.t_end, case.WL, case.WR, case.x0, case.gamma)

    fig, axes = profile_axes()
    plot_profiles(axes, x, W, case.gamma, **exact())
    failures = []
    for flux, label in (("rusanov", "Rusanov"), ("hllc", "HLLC"),
                        ("roe", "Roe + Harten fix"), ("roe-nofix", "Roe, no fix")):
        try:
            res = solve(case, N=N, flux=flux)
        except PositivityError as err:
            failures.append(f"{label}: FAILED at $t$ = {err.t:.3g}, first step "
                            f"($x$ = {err.x:.3f}, $\\rho$ = {err.rho:.3g}, $p$ = {err.p:.3g})")
            print(f"  {label}: {err}")
            continue
        plot_profiles(axes, res.x, res.W, case.gamma,
                      **points(FLUX_STYLE[flux], label=f"{label}, $N$ = {N}"))
    label_axes(axes)
    if failures:   # below the panels, so the note covers no curve
        fig.supxlabel("\n".join(failures), color=OI["vermillion"], fontsize=hs.current().font_pt)
    hs.title(fig, f'"123" double rarefaction, $t$ = {case.t_end}: first-order schemes '
                  f"(CFL 0.8, {NONDIM % case.gamma})")
    top_legend(fig, axes)
    hs.save(fig, FIG_DIR / "positivity_123")


def fig_first_vs_second_order_sod(N=100, preset="web", out=None):
    """HLLC on Sod: first order vs. MUSCL + SSP-RK2 with van Leer and superbee (milestone 4)."""
    case = CASES["sod"]
    x = np.linspace(0.0, 1.0, 4001)
    W = exact_solution(x, case.t_end, case.WL, case.WR, case.x0, case.gamma)

    social = preset != "web"
    if social:
        fig, axes = plt.subplots(2, 2, figsize=hs.figsize(preset), sharex=True)
    else:
        fig, axes = profile_axes(preset)
    plot_profiles(axes, x, W, case.gamma, **exact())
    for limiter, style, label in (
            ("none", FIRST_ORDER, "1st order" + ("" if social else ", CFL 0.8")),
            ("vanleer", VANLEER, "MUSCL van Leer" + ("" if social else " + SSP-RK2, CFL 0.5")),
            ("superbee", SUPERBEE, "MUSCL superbee" + ("" if social else " + SSP-RK2, CFL 0.5"))):
        res = solve(case, N=N, flux="hllc", limiter=limiter)
        plot_profiles(axes, res.x, res.W, case.gamma,
                      **points(style, label=label))
    label_axes(axes)
    if social:
        for ax in axes[-1]:
            ax.set_xticks([0, 0.5, 1.0])
    if social:
        fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))   # bottom strip for the address
        fig.text(0.99, 0.003, "github.com/badrelsayedNYU/shock-tube-solver", ha="right",
                 va="bottom", color=hs.GREY, fontsize=hs.current().font_pt - 4)
        fig.suptitle("Sod shock tube: HLLC Euler solver vs. exact Riemann solution\n"
                     f"$N$ = {N} cells, $t$ = {case.t_end}, {NONDIM % case.gamma}",
                     fontweight="bold")
    else:
        hs.title(fig, f"Sod, $t$ = {case.t_end}, $N$ = {N}: first vs. second order, HLLC flux "
                      f"({NONDIM % case.gamma})")
    top_legend(fig, axes, ncol=2)
    hs.save(fig, out or FIG_DIR / "sod_first_vs_second_order", preset)


def fig_overlay(case_name, N=100, limiter="vanleer"):
    """§6.1: rho, u, p, e (rows) for each flux (columns): exact, first order, second order."""
    case = CASES[case_name]
    g = case.gamma
    x = np.linspace(0.0, 1.0, 4001)
    We = exact_solution(x, case.t_end, case.WL, case.WR, case.x0, g)
    fluxes = (("rusanov", "Rusanov"), ("roe", "Roe (+ Harten fix)"), ("hllc", "HLLC"))
    lim_name = {"vanleer": "van Leer", "minmod": "minmod", "superbee": "superbee"}[limiter]

    def rows(W):
        return W[0], W[1], W[2], internal_energy(W[0], W[2], g)

    w = hs.figsize("web")[0]
    fig, axes = plt.subplots(4, 3, figsize=(w, w * 1.02), sharex=True, sharey="row")
    for col, (flux, title) in enumerate(fluxes):
        failures = []
        for ax, y in zip(axes[:, col], rows(We)):
            ax.plot(x, y, **exact())
        for lim, style, label in (("none", FIRST_ORDER, "1st order"),
                                  (limiter, VANLEER, f"MUSCL {lim_name} + SSP-RK2")):
            try:
                res = solve(case, N=N, flux=flux, limiter=lim)
            except PositivityError as err:
                failures.append(f"{'1st order' if lim == 'none' else '2nd order'} FAILED: $p$ < 0 at $t$ = {err.t:.2g}")
                continue
            for ax, y in zip(axes[:, col], rows(res.W)):
                ax.plot(res.x, y, **points(style, label=label, ms=hs.current().line_scale * 2.8))
        if failures:   # in the column header, so the note covers no curve
            axes[0, col].text(0.5, 1.03, "\n".join(failures), transform=axes[0, col].transAxes, ha="center",
                              va="bottom", color=OI["vermillion"], fontsize=hs.current().font_pt - 1)
        axes[0, col].set_title(title, pad=6 + 11 * len(failures))
    for ax, lab in zip(axes[:, 0], VAR_LABELS):
        ax.set_ylabel(lab)
    for ax in axes[-1]:
        ax.set_xlabel(X_LABEL)
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    hs.title(fig, f"{case.description}, $t$ = {case.t_end}, $N$ = {N} "
                  f"({NONDIM % g}; $e = p/((\\gamma-1)\\rho)$)")
    top_legend(fig, axes)
    hs.save(fig, FIG_DIR / f"overlay_{case_name}")


def social_exports():
    """LinkedIn (4:5) and 16:9 slide versions of the headline figure."""
    for preset, name in (("linkedin", "linkedin_sod_first_vs_second_order"),
                         ("slides", "slides_sod_first_vs_second_order")):
        hs.use(preset)
        fig_first_vs_second_order_sod(preset=preset, out=FIG_DIR / "social" / name)
    hs.use("web")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    hs.use("web")
    for name in CASES:
        fig_exact(name)
        fig_overlay(name)
    fig_first_order_rusanov_sod()
    fig_expansion_shock()
    fig_positivity_123()
    fig_first_vs_second_order_sod()
    social_exports()
    convergence.main()
    comparison.main()


if __name__ == "__main__":
    main()
