"""One plot per function, drawn on a given axis.

scripts/report.py puts several of them on a page; scripts/plot_results.py saves each one as
its own PDF for the article. `variants` are nsmatter.variants.Variant, `colors` one per variant.
Labels follow the paper (labels.py).
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import spherical_jn

from . import labels as lab
from .benchmarks import AFDMC_RHO_MAX, POINTS_RHO0, REFERENCE, afdmc_energy
from .constants import HBAR2_2M
from .eos import RHO0, thermodynamics
from .plotting import NEUTRON, PROTON
from .potentials.nv2_vmc import GROUPS
from .results import component, structure
from .variants import afdmc_star

R_MIN_PLOT = 0.15  # fm, pair-distribution bins below this are not plotted (too few pairs)
QUANTITY_STYLE = {"kinetic": ("^", "--"), "potential": ("v", ":"), "total": ("o", "-")}  # marker, line
PAIR_STYLE = {"nn": ("-", NEUTRON), "np": ("--", "#2ca02c"), "pp": (":", PROTON)}
LINES = ("-", "--", ":", "-.")


def free_gas_energy(rho):
    """E/N of the free neutron gas (MeV)."""
    kf = (3 * np.pi**2 * rho) ** (1 / 3)
    return 0.6 * HBAR2_2M * kf**2


def legend_above_data(ax, ncol=1, fontsize=7.5):
    """Frameless legend in the upper left, with the y range extended so that it sits above the data."""
    leg = ax.legend(fontsize=fontsize, ncol=ncol, loc="upper left", frameon=False, handlelength=1.8,
                    columnspacing=1.0, labelspacing=0.3, borderaxespad=0.3)
    ax.figure.canvas.draw()
    frac = leg.get_window_extent().height / ax.get_window_extent().height  # legend height / axes height
    lo, hi = ax.get_ylim()
    if ax.get_yscale() != "log":
        ax.set_ylim(lo, hi + (hi - lo) * min(frac, 0.6) / max(1 - min(frac, 0.6), 0.4))
    return leg


# =============================================================================
# equation of state
# =============================================================================
def rho_max(variants):
    """Largest computed density."""
    return max([v.rho.max() for v in variants if len(v.rho)] + [0.24])


def energy(ax, variants, colors):
    """E/N(rho) with fit, free gas and published benchmarks, over the computed densities only."""
    rmax = rho_max(variants)
    r = np.linspace(0.01, 1.06 * rmax, 200)
    r_afdmc = r[r <= AFDMC_RHO_MAX]  # only where AFDMC was computed, not its extrapolation
    fit = afdmc = points = False
    for v, c in zip(variants, colors):
        if not len(v.rho):
            continue
        ax.errorbar(v.rho, v.E, v.err, fmt="o", color=c, ms=5, label=v.name)
        if v.fit is not None:
            ax.plot(r, v.fit(r)[0], color=c, lw=1.3)
            fit = True
        bench = afdmc_energy(v.model, v.three_body, r_afdmc) if v.wavefunction == "basic" else None
        if bench is not None:  # once per interaction, not again for the LS-correlated variant
            ax.plot(r_afdmc, bench, color=c, ls="--", lw=1.3)
            afdmc = True
        for e, de in POINTS_RHO0.get((v.model, v.three_body), {}).values():
            ax.errorbar([RHO0], [e], [de], fmt="s", mfc="none", ms=7, mew=1, color=c)
            points = True
    ax.plot(r, free_gas_energy(r), color="gray", ls="-.", lw=1.2)
    # two frameless legends in the two empty corners: models top left, line styles bottom right
    models = ax.get_legend_handles_labels()
    styles = [ax.plot([], [], color="gray", ls="-.", lw=1.2, label="free Fermi gas")[0]]
    if fit:
        styles += ax.plot([], [], color="k", lw=1.3, label="fit to the VMC points")
    if afdmc:
        styles += ax.plot([], [], color="k", ls="--", lw=1.3, label=f"AFDMC ({REFERENCE.split(',')[0]})")
    if points:
        styles += ax.plot([], [], color="k", marker="s", mfc="none", ls="none", ms=7, label="published, N = 66")
    top = max([v.E.max() for v in variants if len(v.E)] + [10.0])
    ax.set(xlabel=lab.DENSITY, ylabel=lab.ENERGY, title="energy per neutron", xlim=(0, 1.06 * rmax), ylim=(0, 1.08 * top))
    first = ax.legend(*models, fontsize=8, loc="upper left", frameon=False, labelspacing=0.3)
    ax.add_artist(first)
    ax.legend(handles=styles, fontsize=7.5, loc="lower right", frameon=False, labelspacing=0.3)


def residuals(ax, variants, colors):
    """(VMC - fit) / error of every point, side by side."""
    for k, (v, c) in enumerate(zip(variants, colors)):
        if v.fit is not None:
            dodge = 0.004 * (k - (len(variants) - 1) / 2)
            ax.errorbar(v.rho + dodge, (v.E_fit_data - v.fit(v.rho)[0]) / v.err, 1, fmt="o", ms=4, color=c, label=v.name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel=lab.DENSITY, ylabel="(VMC - fit) / error", title="residuals of the EOS fit")
    legend(ax)


def _fit_curve(ax, variants, colors, key):
    """thermodynamics()[key] of every fit, computed range and grey extrapolation beyond rho_max."""
    rmax = rho_max(variants)
    r = np.linspace(0.01, max(0.5, 1.3 * rmax), 300)
    for v, c in zip(variants, colors):
        if v.fit is not None:
            ax.plot(r, thermodynamics(v.fit, r)[key], color=c, lw=1.6, label=v.name)
    ax.axvspan(rmax, r[-1], color="gray", alpha=0.12)
    ax.text(0.98, 0.04, "extrapolated", transform=ax.transAxes, ha="right", fontsize=8, color="gray")
    ax.set_xlabel(lab.DENSITY)


def pressure(ax, variants, colors):
    """P(rho) of the fits, log scale."""
    _fit_curve(ax, variants, colors, "P")
    ax.set(ylabel=lab.PRESSURE, yscale="log", title="pressure (fit)")
    legend(ax)


def sound_speed(ax, variants, colors):
    """c_s^2(rho) of the fits; red line: causal limit."""
    _fit_curve(ax, variants, colors, "cs2")
    ax.axhline(1, color="r", lw=0.8, ls=":")
    ax.set(ylabel=lab.SOUND_SPEED, ylim=(0, 1.3), title="speed of sound squared (fit)")
    legend(ax)


def legend(ax, fontsize=8, **kw):
    """Legend only if something is labelled (avoids the matplotlib warning)."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=fontsize, **kw)


# =============================================================================
# neutron stars
# =============================================================================
def mass_radius(ax, variants, colors, benchmark=True):
    """Mass-radius curves with the bootstrap band; dashed: the published AFDMC fit through the same TOV code."""
    dashed = False
    for v, c in zip(variants, colors):
        if v.star is None:
            continue
        for b in v.boots[:40]:
            ax.plot(b["R"], b["M"], color=c, alpha=0.07, lw=1)
        ax.plot(v.star["R"], v.star["M"], color=c, lw=2, label=v.name)
        ref = afdmc_star(v) if benchmark and v.wavefunction == "basic" else None
        if ref is not None:
            ax.plot(ref["R"], ref["M"], color=c, lw=1, ls="--")
            dashed = True
    if dashed:
        ax.plot([], [], color="gray", lw=1, ls="--", label="AFDMC fit, same model")
    ax.axhline(2.0, color="gray", ls=":", lw=1)
    ax.set(xlabel=lab.RADIUS, ylabel=lab.MASS, xlim=(8, 16), ylim=(0, 2.8), title="mass-radius")
    legend(ax, 7.5, loc="lower left", frameon=False)


def mass_density(ax, variants, colors):
    """Mass against central density."""
    for v, c in zip(variants, colors):
        if v.star is None:
            continue
        ax.plot(v.star["rho_c"], v.star["M"], color=c, lw=2, label=v.name)
        ax.axvline(v.rho.max(), color=c, ls=":", lw=1)
        if np.isfinite(v.star["rho_cap"]):
            ax.axvline(v.star["rho_cap"], color=c, ls="--", lw=0.8)
    ax.set(xlabel=lab.CENTRAL_DENSITY, ylabel=lab.MASS, xscale="log", title="mass vs central density")
    ax.plot([], [], color="gray", ls=":", lw=1, label="largest computed density")
    ax.plot([], [], color="gray", ls="--", lw=0.8, label="start of $c_s^2 = 1$ continuation")
    legend(ax, 7, loc="lower right")


def tidal(ax, variants, colors):
    """Tidal deformability against mass."""
    for v, c in zip(variants, colors):
        if v.star is not None:
            ok = np.isfinite(v.star["Lambda"]) & (v.star["M"] > 0.8)
            ax.plot(v.star["M"][ok], v.star["Lambda"][ok], color=c, lw=2, label=v.name)
    ax.axvline(1.4, color="gray", ls=":", lw=1)
    ax.axhline(720, color="r", ls=":", lw=1)
    ax.text(0.02, 0.04, r"red dotted: GW170817 bound at 1.4 $M_\odot$ (~720)", transform=ax.transAxes, fontsize=7, color="r")
    ax.set(xlabel=lab.MASS, ylabel=lab.TIDAL, yscale="log", title="tidal deformability")
    legend(ax)


# =============================================================================
# energy decomposition
# =============================================================================
def _single(recs):
    """Marker options: open markers without lines for a case computed at one density only."""
    return (True, dict(mfc="white", mew=1.3, ms=7)) if len(recs) == 1 else (False, dict(ms=5))


def terms(ax, variants, colors):
    """Kinetic, potential and total energy per neutron."""
    for v, c in zip(variants, colors):
        recs = [r for r in v.recs if "components" in r]
        if not recs:
            continue
        rho = np.array([r["density"] for r in recs])
        single, style = _single(recs)
        for key, (mk, ls) in QUANTITY_STYLE.items():
            m, e = component(recs, key)
            ax.errorbar(rho, m, e, marker=mk, ls="none" if single else ls, color=c, lw=1.3, **style)
        ax.plot([], [], color=c, lw=6, label=v.name + (f" ({lab.rho(rho[0])} only)" if single else ""))
    for key, (mk, ls) in QUANTITY_STYLE.items():
        ax.plot([], [], color="k", marker=mk, ls=ls, lw=1.3, ms=5, label=key)
    ax.set(xlabel=lab.DENSITY, ylabel="energy per neutron (MeV)", title="kinetic and potential energy")
    legend_above_data(ax)


def groups(ax, variants):
    """Potential energy by operator group; one line style per variant."""
    labelled = set()  # one legend entry per operator group
    many = len(variants) > 1
    for n, v in enumerate(variants):
        recs = [r for r in v.recs if "components" in r]
        if not recs:
            continue
        rho = np.array([r["density"] for r in recs])
        single, style = _single(recs)
        ls = "none" if single else LINES[n % len(LINES)]
        for k, g in enumerate(GROUPS):
            m, e = component(recs, f"group_{g}")
            if np.all(np.isnan(m)):
                continue
            ax.errorbar(rho, m, e, marker="os^vDP"[k % 6], ls=ls, color=f"C{k}", lw=1.3, **style,
                        label=g if g not in labelled else None)
            labelled.add(g)
        if single:
            ax.plot([], [], "o", mfc="white", mec="k", ms=7, ls="none", label=f"{v.name} ({lab.rho(rho[0])} only)")
        elif many:
            ax.plot([], [], ls=ls, color="k", lw=1.3, label=v.name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel=lab.DENSITY, ylabel=r"$\langle V\rangle/N$ (MeV)", title="potential by operator group")
    legend_above_data(ax, ncol=2)


def channel_densities(variants):
    """The lowest, the closest to saturation and the highest density with an energy decomposition."""
    dens = sorted({round(r["density"], 6) for v in variants for r in v.recs if "components" in r})
    return sorted({dens[0], min(dens, key=lambda d: abs(d - RHO0)), dens[-1]}) if dens else []


def channels(ax, variants, colors, rho, names=True):
    """Every operator channel of the potential at one density, as bars."""
    here = [(v, c, r) for v, c in zip(variants, colors) for r in v.recs
            if "components" in r and np.isclose(r["density"], rho)]
    shown = [ch for g in GROUPS.values() for ch in g if any(f"v_{ch}" in r["components"] for v in variants
                                                            for r in v.recs if "components" in r)]
    width = 0.8 / max(1, len(here))
    y = np.arange(len(shown))
    for n, (v, c, rec) in enumerate(here):
        vals = np.array([rec["components"].get(f"v_{ch}", [np.nan, np.nan]) for ch in shown], dtype=float)
        ax.barh(y + (n + 0.5) * width - 0.4, vals[:, 0], width, xerr=vals[:, 1], color=c, label=v.name,
                error_kw=dict(lw=0.8))
    ax.axvline(0, color="k", lw=0.5)
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    ax.set(xlabel=r"$\langle V\rangle/N$ (MeV)", title=f"{lab.rho(rho)} {lab.DENSITY_UNIT}")
    ax.set_ylim(len(shown) - 0.5, -0.5)
    ax.set_yticks(y, [lab.CHANNELS.get(ch, ch) for ch in shown] if names else [], fontsize=8)


# =============================================================================
# structure
# =============================================================================
def _pairs(ax, recs, quantity, scaled, normalize=False, only=None):
    """One quantity of structure() against r (or k_F r), one shade per density, one line style per pair type."""
    cmap = plt.get_cmap("viridis")
    several = any(r["populations"][2] + r["populations"][3] for r in recs)
    for n, rec in enumerate(recs):
        color = cmap(n / max(1, len(recs) - 1))
        r, values = structure(rec, quantity)
        far = r >= R_MIN_PLOT  # the first bins hold a handful of pairs in a tiny volume: pure noise
        degeneracy = 1.5 if several else 3  # k_F^3 = 3 pi^2 rho in neutron matter, 3 pi^2 rho / 2 in symmetric
        x = (degeneracy * np.pi**2 * rec["density"]) ** (1 / 3) * r if scaled else r
        for cls, (m, e) in values.items():
            if np.all(np.isnan(m)) or np.nansum(np.abs(m)) == 0 or (only and cls != only):
                continue
            f = rec["N"] / (rec["N"] - 1) if normalize else 1.0
            ax.errorbar(x[far], f * m[far], None if scaled else f * e[far], ls=PAIR_STYLE[cls][0], color=color, lw=1.2,
                        label=(f"{cls}, " if several else "") + lab.rho(rec["density"]))
    ax.set_xlabel("$k_F r$" if scaled else "$r$ (fm)")


def pair_distribution(ax, recs, scaled=False):
    """g(r); scaled: against k_F r, normalized to 1 at large distance, with the free Fermi gas."""
    neutrons = all(sum(r["populations"][2:]) == 0 for r in recs)
    _pairs(ax, recs, "g", scaled, normalize=scaled)
    if scaled and neutrons:
        x = np.linspace(0.05, 6, 200)
        ax.plot(x, 1 - 0.5 * (3 * spherical_jn(1, x) / x) ** 2, "k--", lw=1, label="free Fermi gas")
    g = "g_{nn}" if neutrons else "g"
    ax.set(ylabel=f"${g}\\,N/(N-1)$" if scaled else f"${g}(r)$",
           title="scaled with the Fermi momentum" if scaled else "pair distribution")
    legend(ax, 7)


def spin_correlation(ax, recs, scaled=False):
    """<sigma_i.sigma_j>(r): -3 singlet, +1 triplet, 0 uncorrelated."""
    _pairs(ax, recs, "C_sigma", scaled)
    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(-3, color="gray", lw=0.5, ls=":")
    ax.set(ylabel=lab.SPIN_CORRELATION, title="scaled with the Fermi momentum" if scaled
           else "spin correlation (-3: singlet, +1: triplet)")
    legend(ax, 7)


def isospin_correlation(ax, recs):
    """Neutron-proton pairs only: for nn and pp it is 1."""
    _pairs(ax, recs, "C_tau", False, only="np")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(ylabel=lab.ISOSPIN_CORRELATION, title="isospin correlation, np pairs")
    legend(ax, 7)
