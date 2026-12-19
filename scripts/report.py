"""Complete report of the VMC neutron-matter results in one PDF.

Pages (in this order):
  overview        what was computed (models, densities, settings) and a table of all runs:
                  E/N, kinetic, potential, three-body energy (per particle) and quality flags
  EOS             E/N(rho) with fit, free gas and published benchmarks (Lovato et al. 2022);
                  fit residuals; pressure P(rho); speed of sound c_s^2(rho)
  decomposition   per NV2 model: kinetic / potential vs rho, potential by operator group vs rho,
                  every channel at the density closest to rho0, table at rho0
  channels        per NV2 model: every channel at lowest / ~rho0 / highest density
  structure       g_nn(r) and <sigma.sigma>(r) at all densities, vs r and vs k_F r
  neutron star    M(R) with bootstrap band, M(rho_c), Lambda(M), table of star properties
  systematics     NV2+3 error budget (error_budget)
  snapshots       3D walker configurations at the lowest density and near rho0
  quality         summary table and one page per run (see below)
Each "variant" is an NV2 model with or without an NV3 force (e.g. Ib, Ib+3-Ib*); all
variants present in the results are compared on the same pages (pure neutron matter).

Finite-size correction (--fs-correct): E/N -> E/N - (T_FG,box - T_FG,inf), the shell
effect of the free Fermi gas of the same N in the same box (stored in every record);
shown on the EOS page in any case, used for the fit and the star with --fs-correct.

Quality pages, per run: optimization history and drift, measurement series with the
integrated autocorrelation time tau_int and the corrected error sigma/sqrt(n) sqrt(2 tau_int),
variance and acceptances, <S^2>.
Flags (also listed on the summary page):
  DRIFT   last two optimization quarters differ by > max(0.5 MeV, 3 sigma): not converged
  OFFSET  measured E/N differs from the end of the optimization by > max(1 MeV, 4 sigma)
  ACC     an acceptance outside [0.25, 0.75]: step sizes badly tuned
  TAU     tau_int > 2: the recorded error is underestimated (use the corrected one)
  FEW     fewer than 30 measurements or 20 iterations
  S2      <S^2> deviates by more than 1 from S(S+1)
  OLD     record without the measurement series (run with the earlier code)

Usage (from ~/projects/nsmatter, venv active):
    python scripts/report.py --results results/vmc_Ib.jsonl
    python scripts/report.py --results "results/vmc_*.jsonl" --bootstrap 30 --fs-correct
    python scripts/report.py --results results/vmc_Ib.jsonl --quality-only   # seconds: quality pages only
Output: results/reports/report.pdf (quality-only: results/reports/quality.pdf), or --out.
The full report takes about a minute (bootstrap of the TOV solutions), longer while a scan runs.
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.special import spherical_jn  # noqa: E402

from nsmatter.benchmarks import AFDMC_RHO_MAX, POINTS_RHO0, REFERENCE, afdmc_energy, afdmc_fit  # noqa: E402
from nsmatter.eos import (  # noqa: E402
    CRUST_CORE_DENSITY, RHO0, attach_crust, causal_cap, eos_table, fit_pnm, fit_powers, thermodynamics)
from nsmatter.plotting import draw_walker  # noqa: E402
from nsmatter.potentials.nv2_vmc import GROUPS  # noqa: E402
from nsmatter.results import component, configs, load, select, structure, wavefunction  # noqa: E402
from nsmatter.stats import integrated_autocorrelation_time  # noqa: E402
from nsmatter.tov import TabulatedEOS, mass_radius  # noqa: E402

PNM = (7, 7, 0, 0)
A4 = (11.7, 8.3)  # landscape, in
RHO_TABLE_MAX = 2.0  # fm^-3, end of the EOS table for the stars
R_MIN_PLOT = 0.15  # fm, pair-distribution bins below this are not plotted (too few pairs)
MODEL_ORDER = {"Ia": 0, "Ib": 1, "IIa": 2, "IIb": 3}
CRUST = True  # SLy crust below CRUST_CORE_DENSITY under the neutron-matter core (--no-crust: none)


# =============================================================================
# data
# =============================================================================
class Variant:
    """Runs of one NV2 model with or without an NV3 force, with fit and stars.

    fit/star stay None with < 5 densities; boots = stars from the bootstrap refits.
    """

    def __init__(self, runs, model, three_body, wf, fs_correct, n_boot, rng):
        self.model, self.three_body, self.wavefunction = model, three_body, wf
        self.name = f"NV2-{model}" + (f"+3-{three_body}" if three_body else "") + (" (LS corr.)" if wf == "LS" else "")
        self.recs = select(runs, model=model, populations=PNM, three_body=three_body, wavefunction_kind=wf)
        self.rho = np.array([r["density"] for r in self.recs])
        self.E = np.array([r["E_per_N"] for r in self.recs])
        self.err = np.array([max(r["error"], 1e-3) for r in self.recs])
        self.fs_shift = np.array([r.get("free_gas_box", np.nan) - r.get("free_gas_infinite", np.nan)
                                  for r in self.recs])
        self.E_fit_data = self.E - np.nan_to_num(self.fs_shift) if fs_correct else self.E
        self.fit = self.star = None
        self.boots = []
        if len(self.rho) >= 5:
            self.fit, _ = fit_pnm(self.rho, self.E_fit_data, self.err)
            self.star = build_star(self.fit)
            for _ in range(n_boot):
                try:
                    f, _ = fit_pnm(self.rho, self.E_fit_data + self.err * rng.standard_normal(len(self.E)),
                                   self.err, p0=self.fit.params)
                    self.boots.append(build_star(f))
                except (RuntimeError, ValueError):
                    continue

    def spread(self, key):
        vals = [b[key] for b in self.boots if np.isfinite(b.get(key, np.nan))]
        return float(np.std(vals)) if len(vals) > 1 else np.nan


def build_star(fit, crust=None):
    """M(R) sequence of pure neutron matter for a fit, with c_s^2 <= 1 continuation; adds rho_c per star.

    crust: SLy crust below CRUST_CORE_DENSITY (default: the module setting CRUST).
    Also stores E/N and P of neutron matter at rho0 ("E_rho0", "P_rho0") for the error budget.
    """
    crust = CRUST if crust is None else crust
    rho_grid = np.geomspace(1e-4, RHO_TABLE_MAX, 500)
    th = thermodynamics(fit, rho_grid)
    eps, P = eos_table(th)
    start = int(np.searchsorted(th["eps"], eps[0]))
    rho = rho_grid[start:start + len(eps)].copy()
    eps, P, eps_t = causal_cap(eps, P)
    if eps_t is not None:
        k = int(np.searchsorted(eps, eps_t))
        dlog = np.diff(eps[k:]) / (0.5 * (eps[k:-1] + eps[k + 1:]) + 0.5 * (P[k:-1] + P[k + 1:]))
        rho[k + 1:] = rho[k] * np.exp(np.cumsum(dlog))
    if crust:
        eps, P, rho, _ = attach_crust(eps, P, rho)
    star = mass_radius(TabulatedEOS(eps, P))
    star["rho_c"] = np.exp(np.interp(np.log(star["p_c"]), np.log(P), np.log(rho)))
    star["rho_c_max"] = float(star["rho_c"][int(np.argmax(star["M"]))])
    # heaviest star at the end of the table: the true maximum lies beyond it, M_max is a lower bound
    star["at_edge"] = bool(star["p_c_max"] >= 0.999 * P[-1])
    th0 = thermodynamics(fit, np.array([RHO0]))
    star["E_rho0"], star["P_rho0"] = float(th0["E"][0]), float(th0["P"][0])
    star["rho_cap"] = float(np.exp(np.interp(np.log(eps_t), np.log(eps), np.log(rho)))) if eps_t else np.nan
    return star


# =============================================================================
# pages
# =============================================================================
def page_overview(pdf, variants, runs, args):
    fig = plt.figure(figsize=A4)
    fig.text(0.05, 0.94, "VMC neutron matter with the Norfolk (NV2 / NV2+3) interactions", fontsize=16, weight="bold")
    s = next((r.get("settings") for v in variants for r in v.recs if r.get("settings")), {}) or {}
    commit = next((r.get("commit") for v in variants for r in v.recs if r.get("commit")), None)
    lines = [
        f"variants: {', '.join(v.name for v in variants)}   (pure neutron matter, 7 up + 7 down neutrons, periodic box)",
        "wavefunction: exp(J) [1 + sum U_ij] Phi (central Jastrow + spin-isospin-tensor correlations, plane-wave Slater;"
        " 'LS corr.': also spin-orbit correlations)",
        f"settings: {s.get('walkers', '?')} walkers, {s.get('iterations', '?')} SR iterations, "
        f"{s.get('measurements', '?')} measurements, n_terms {s.get('n_terms', '?')}; code {commit or '?'}",
        f"finite-size correction in fits: {'yes' if args.fs_correct else 'no'};  bootstrap samples: {args.bootstrap}",
        "energies per particle in MeV; errors are statistical (VMC); E/N is a variational upper bound",
    ]
    for k, ln in enumerate(lines):
        fig.text(0.05, 0.88 - 0.035 * k, ln, fontsize=9.5)
    head = ["variant", "rho", "E/N", "kinetic", "potential", "three-body", "FG box - inf", "flags"]
    cells, bad = [], []
    for v in variants:
        for r in v.recs:
            c = r.get("components", {})
            f = lambda k: f"{c[k][0]:.2f} +- {c[k][1]:.2f}" if k in c else "-"  # noqa: E731
            flags = analyse(r)[0]["flags"]
            cells.append([v.name, f"{r['density']:.3f}", f"{r['E_per_N']:.3f} +- {r['error']:.3f}", f("kinetic"),
                          f("potential"), f("group_three-body"),
                          f"{r.get('free_gas_box', np.nan) - r.get('free_gas_infinite', np.nan):+.2f}",
                          ", ".join(flags) or "ok"])
            bad.append(bool([x for x in flags if x != "OLD"]))
    paged_table(pdf, fig, 0.66, cells, head, [0.14, 0.06, 0.13, 0.13, 0.13, 0.13, 0.1, 0.12], bad)


def page_eos(pdf, variants, colors):
    fig, ax = plt.subplots(2, 2, figsize=A4)
    rmax = max([v.rho.max() for v in variants if len(v.rho)] + [0.24])
    r_plot = np.linspace(0.01, max(0.5, 1.3 * rmax), 300)
    styles = {}  # line and marker styles used, explained once in the legend
    # the energy panel shows only the computed range (the extrapolation is on the pressure panels);
    # finite-size corrections are in the run table (FG box - inf), not drawn here
    r_near = np.linspace(0.01, 1.06 * rmax, 200)
    for v, c in zip(variants, colors):
        if not len(v.rho):
            continue
        ax[0, 0].errorbar(v.rho, v.E, v.err, fmt="o", color=c, ms=5, label=v.name)
        if v.fit is not None:
            ax[0, 0].plot(r_near, v.fit(r_near)[0], color=c, lw=1.3)
            styles["fit"] = True
            dodge = 0.004 * (colors.index(c) - (len(colors) - 1) / 2)  # side by side, not on top of each other
            ax[0, 1].errorbar(v.rho + dodge, (v.E_fit_data - v.fit(v.rho)[0]) / v.err, 1, fmt="o", ms=4, color=c,
                              label=v.name)
            th = thermodynamics(v.fit, r_plot)
            ax[1, 0].plot(r_plot, th["P"], color=c, lw=1.6, label=v.name)
            ax[1, 1].plot(r_plot, th["cs2"], color=c, lw=1.6, label=v.name)
        r_afdmc = r_near[r_near <= AFDMC_RHO_MAX]  # only where AFDMC was computed, not its extrapolation
        bench = afdmc_energy(v.model, v.three_body, r_afdmc) if v.wavefunction == "basic" else None
        if bench is not None:  # once per interaction, not again for the LS-correlated variant
            ax[0, 0].plot(r_afdmc, bench, color=c, ls="--", lw=1.3)
            styles["afdmc"] = True
        for e, de in POINTS_RHO0.get((v.model, v.three_body), {}).values():
            ax[0, 0].errorbar([RHO0], [e], [de], fmt="s", mfc="none", ms=7, mew=1, color=c)
            styles["points"] = True
    fg = thermodynamics_free_gas(r_near)
    ax[0, 0].plot(r_near, fg, color="gray", ls="-.", lw=1.2)
    style_handles = [ax[0, 0].plot([], [], color="gray", ls="-.", lw=1.2, label="free Fermi gas")[0]]
    for key, kw, lab in (("fit", dict(color="k", lw=1.3), "solid: fit to the VMC points"),
                         ("afdmc", dict(color="k", ls="--", lw=1.3), f"dashed: AFDMC ({REFERENCE.split(',')[0]}), rho <= {AFDMC_RHO_MAX}"),
                         ("points", dict(color="k", marker="s", mfc="none", ls="none", ms=7),
                          "open squares: published 66-n values")):
        if styles.get(key):
            style_handles.append(ax[0, 0].plot([], [], label=lab, **kw)[0])
    top = max([v.E.max() for v in variants if len(v.E)] + [10.0])
    ax[0, 0].set(xlabel=r"$\rho$ (fm$^{-3}$)", ylabel="E/N (MeV)", title="energy per neutron",
                 xlim=(0, 1.06 * rmax), ylim=(0, 1.08 * top))
    ax[0, 1].axhline(0, color="k", lw=0.5)
    ax[0, 1].set(xlabel=r"$\rho$ (fm$^{-3}$)", ylabel="(data - fit) / error", title="fit residuals")
    for x in (ax[1, 0], ax[1, 1]):
        x.axvspan(rmax, r_plot[-1], color="gray", alpha=0.12)
        x.text(0.98, 0.04, "extrapolated", transform=x.transAxes, ha="right", fontsize=8, color="gray")
    ax[1, 0].set(xlabel=r"$\rho$ (fm$^{-3}$)", ylabel=r"P (MeV fm$^{-3}$)", yscale="log", title="pressure (fit)")
    ax[1, 1].axhline(1, color="r", lw=0.8, ls=":")
    ax[1, 1].set(xlabel=r"$\rho$ (fm$^{-3}$)", ylabel=r"$c_s^2$", ylim=(0, 1.3), title="speed of sound (fit)")
    for x in ax.flat[1:]:
        if x.get_legend_handles_labels()[0]:
            x.legend(fontsize=8)
    # two frameless legends in the two empty corners: models top left, line styles bottom right
    models = [(h, lab) for h, lab in zip(*ax[0, 0].get_legend_handles_labels()) if h not in style_handles]
    first = ax[0, 0].legend([h for h, _ in models], [lab for _, lab in models], fontsize=8, loc="upper left",
                            frameon=False, labelspacing=0.3)
    ax[0, 0].add_artist(first)
    ax[0, 0].legend(style_handles, [h.get_label() for h in style_handles], fontsize=7.5, loc="lower right",
                    frameon=False, labelspacing=0.3)
    fig.suptitle("Equation of state of pure neutron matter", fontsize=13)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def thermodynamics_free_gas(rho):
    # just E/N of the free neutron gas, despite the name
    from nsmatter.constants import HBAR2_2M
    kf = (3 * np.pi**2 * rho) ** (1 / 3)
    return 0.6 * HBAR2_2M * kf**2


def legend_above_data(ax, ncol=1, fontsize=7.5):
    """Frameless legend in the upper left, with the y range extended so that it sits above the data."""
    leg = ax.legend(fontsize=fontsize, ncol=ncol, loc="upper left", frameon=False, handlelength=1.8,
                    columnspacing=1.0, labelspacing=0.3, borderaxespad=0.3)
    fig = ax.figure
    fig.canvas.draw()
    frac = leg.get_window_extent().height / ax.get_window_extent().height  # legend height / axes height
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "log":
        return leg
    ax.set_ylim(lo, hi + (hi - lo) * min(frac, 0.6) / max(1 - min(frac, 0.6), 0.4))
    return leg


def page_channels(pdf, variants, colors):
    """Every channel of the potential at the lowest, the saturation and the highest computed density."""
    data = [(v, c, {round(r["density"], 6): r for r in v.recs if "components" in r}) for v, c in zip(variants, colors)]
    dens = sorted({d for _, _, recs in data for d in recs})
    if not dens:
        return
    picks = sorted({dens[0], min(dens, key=lambda d: abs(d - RHO0)), dens[-1]})
    chans = [ch for g in GROUPS.values() for ch in g]
    fig, ax = plt.subplots(1, len(picks), figsize=A4, sharey=True, squeeze=False)
    ax = ax[0]
    for a, rho in zip(ax, picks):
        here = [(v, c, recs[rho]) for v, c, recs in data if rho in recs]
        width = 0.8 / max(1, len(here))
        for n, (v, c, rec) in enumerate(here):
            vals = np.array([rec["components"].get(f"v_{ch}", [np.nan, np.nan]) for ch in chans], dtype=float)
            a.barh(np.arange(len(chans)) + n * width, vals[:, 0], width, xerr=vals[:, 1], color=c, label=v.name,
                   error_kw=dict(lw=0.8))
        a.axvline(0, color="k", lw=0.5)
        a.set(xlabel=r"$\langle V_p\rangle/N$ (MeV)", title=f"rho = {rho} fm$^{{-3}}$")
        a.grid(axis="x", lw=0.3, alpha=0.5)
    ax[0].set_yticks(np.arange(len(chans)) + 0.4 - 0.4 / max(1, len(variants)), chans, fontsize=8)
    ax[0].invert_yaxis()
    handles = {}
    for a in ax:
        for h, lab in zip(*a.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.suptitle(f"Every channel of the potential, NV2-{variants[0].model}: low density, saturation, high density",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    pdf.savefig(fig)
    plt.close(fig)


QUANTITY_STYLE = {"kinetic": ("^", "--"), "potential": ("v", ":"), "total": ("o", "-")}  # marker, line


def page_decomposition(pdf, variants, colors):
    fig = plt.figure(figsize=A4)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    ax = np.empty((2, 2), dtype=object)
    ax[0, 0], ax[0, 1] = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax[1, 1] = fig.add_subplot(gs[1, :])
    at_rho0 = []
    labelled = set()  # one legend entry per operator group
    for v, c in zip(variants, colors):
        recs = [r for r in v.recs if "components" in r]
        if not recs:
            continue
        rho = np.array([r["density"] for r in recs])
        single = len(rho) == 1  # one density only: open markers, no lines
        note = f" (rho = {rho[0]} only)" if single else ""
        open_ = dict(mfc="white", mew=1.3, ms=7) if single else dict(ms=5)
        for key, (mk, ls) in QUANTITY_STYLE.items():
            m, e = component(recs, key)
            ax[0, 0].errorbar(rho, m, e, marker=mk, ls="none" if single else ls, color=c, lw=1.3, **open_)
        ax[0, 0].plot([], [], color=c, lw=6, label=f"{v.name}{note}")
        ls = "none" if single else ["-", "--", ":", "-."][colors.index(c) % 4]
        for k, g in enumerate(GROUPS):
            m, e = component(recs, f"group_{g}")
            if np.all(np.isnan(m)):
                continue
            ax[0, 1].errorbar(rho, m, e, marker="os^vDP"[k % 6], ls=ls, color=f"C{k}", lw=1.3, **open_,
                              label=g if g not in labelled else None)
            labelled.add(g)
        if single:
            ax[0, 1].plot([], [], "o", mfc="white", mec="k", ms=7, ls="none", label=f"open markers: {v.name}{note}")
        else:
            ax[0, 1].plot([], [], ls=ls, color="k", lw=1.3, label=f"line: {v.name}")
        at_rho0.append((v, c, recs[int(np.argmin(np.abs(rho - RHO0)))]))
    for key, (mk, ls) in QUANTITY_STYLE.items():
        ax[0, 0].plot([], [], color="k", marker=mk, ls=ls, lw=1.3, ms=5, label=key)
    ax[0, 0].set(xlabel=r"$\rho$ (fm$^{-3}$)", ylabel="MeV per neutron", title="kinetic and potential energy")
    ax[0, 1].axhline(0, color="k", lw=0.5)
    ax[0, 1].set(xlabel=r"$\rho$ (fm$^{-3}$)", ylabel=r"$\langle V\rangle/N$ (MeV)", title="potential by operator group")

    ax[1, 1].axis("off")
    if at_rho0:
        keys = ["total", "kinetic", "potential"] + [f"group_{g}" for g in GROUPS]
        cells = []
        for k in keys:
            row = [k.replace("group_", "")]
            for v, c, rec in at_rho0:
                m = rec["components"].get(k)
                row.append(f"{m[0]:.2f} +- {m[1]:.2f}" if m else "-")
            cells.append(row)
        t = ax[1, 1].table(cellText=cells, colLabels=["per neutron (MeV)"]
                           + [v.name.replace(" (", "\n(") for v, _, _ in at_rho0], loc="center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.scale(0.75, 1.25)
        for (row, _), cell in t.get_celld().items():
            if row == 0:  # header: room for the two-line variant names
                cell.set_height(1.8 * cell.get_height())
        ax[1, 1].set_title(f"values near rho0 = {RHO0} fm^-3 (every channel: next page)", fontsize=10)
    for x, ncol in ((ax[0, 0], 1), (ax[0, 1], 2)):
        if x.get_legend_handles_labels()[0]:
            legend_above_data(x, ncol=ncol)
    fig.suptitle(f"Energy decomposition, NV2-{variants[0].model} (in neutron matter only the group sums of c/t and "
                 "s/st are basis-independent)", fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_structure(pdf, variants):
    fig, ax = plt.subplots(2, 2, figsize=A4)
    v = variants[0]
    recs = [r for r in v.recs if "structure" in r]
    cmap = plt.get_cmap("viridis")
    for n, rec in enumerate(recs):
        col = cmap(n / max(1, len(recs) - 1))
        r, g = structure(rec, "g")
        _, cs = structure(rec, "C_sigma")
        # the first bins (r < R_MIN_PLOT) hold a handful of pairs in a tiny volume: pure noise
        far = r >= R_MIN_PLOT
        r = r[far]
        g = {c: (m[far], e[far]) for c, (m, e) in g.items()}
        cs = {c: (m[far], e[far]) for c, (m, e) in cs.items()}
        kf = (3 * np.pi**2 * rec["density"]) ** (1 / 3)
        lab = f"rho = {rec['density']}"
        ax[0, 0].errorbar(r, g["nn"][0], g["nn"][1], color=col, lw=1.2, label=lab)
        ax[0, 1].plot(kf * r, g["nn"][0] * rec["N"] / (rec["N"] - 1), color=col, lw=1.2, label=lab)
        ax[1, 0].errorbar(r, cs["nn"][0], cs["nn"][1], color=col, lw=1.2, label=lab)
        ax[1, 1].plot(kf * r, cs["nn"][0], color=col, lw=1.2, label=lab)
    x = np.linspace(0.05, 6, 200)
    ax[0, 1].plot(x, 1 - 0.5 * (3 * spherical_jn(1, x) / x) ** 2, "k--", lw=1, label="free Fermi gas")
    ax[0, 0].set(xlabel="r (fm)", ylabel=r"$g_{nn}(r)$", title=f"pair distribution ({v.name})")
    ax[0, 1].set(xlabel=r"$k_F r$", ylabel=r"$g_{nn}\,N/(N-1)$", title="scaled with the Fermi momentum")
    for a in (ax[1, 0], ax[1, 1]):
        a.axhline(0, color="k", lw=0.5)
        a.axhline(-3, color="gray", lw=0.5, ls=":")
    ax[1, 0].set(xlabel="r (fm)", ylabel=r"$\langle\sigma_i\cdot\sigma_j\rangle(r)$",
                 title="spin correlation (-3: singlet, +1: aligned)")
    ax[1, 1].set(xlabel=r"$k_F r$", ylabel=r"$\langle\sigma_i\cdot\sigma_j\rangle$", title="scaled with the Fermi momentum")
    for a in ax.flat:
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    fig.suptitle("Structure of neutron matter: correlation hole and spin pairing", fontsize=13)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def afdmc_star(variant):
    """Stars of the published AFDMC fit for this variant's interaction, or None."""
    fit = afdmc_fit(variant.model, variant.three_body)
    return None if fit is None else build_star(fit)


QUANTITIES = (("E_rho0", "E/N(rho0)\n(MeV)", 2), ("P_rho0", "P(rho0)\n(MeV fm^-3)", 2), ("M_max", "M_max\n(M_sun)", 2),
              ("R_1.4", "R_1.4\n(km)", 2), ("Lambda_1.4", "Lambda_1.4", 0))


def error_budget(variants):
    """Statistical and systematic uncertainties of the NV2+3 results.

    For every NV2+3 model with a fit (standard wavefunction):
      stat       bootstrap spread (VMC error bars propagated through fit and TOV)
      fit form   alternative fit a u^2/3 + b u + c u^2 minus the default a u^alpha + b u^beta
                 (how much the extrapolation beyond the computed densities depends on the fit)
      crust      SLy crust minus no crust
      many-body  published AFDMC fit minus our VMC (the variational bias; one-sided: VMC is an upper bound)
    Combined over the models: central value = mean, interaction = half of the max-min range
    (the cutoff and fit dependence of the Norfolk family), the other systematics = largest
    |shift| over the models (many-body too; signed if every model shifts the same way,
    else +-). total = quadrature sum. Returns (rows per model, combined).
    """
    rows = []
    for v in variants:
        if v.three_body is None or v.wavefunction != "basic" or v.star is None:
            continue
        base = v.star
        alt = build_star(fit_powers(v.rho, v.E_fit_data, v.err))
        bare = build_star(v.fit, crust=False)
        ref = afdmc_star(v)
        q = {}
        for key, _, _ in QUANTITIES:
            q[key] = {"value": base[key], "stat": v.spread(key), "fit form": alt[key] - base[key],
                      "crust": base[key] - bare[key], "many-body": ref[key] - base[key] if ref else np.nan}
        rows.append((v, q))
    if not rows:
        return rows, {}
    combined = {}
    for key, _, _ in QUANTITIES:
        vals = np.array([q[key]["value"] for _, q in rows])
        mb = np.array([q[key]["many-body"] for _, q in rows])
        c = {"value": float(vals.mean()),
             "stat": float(np.sqrt(np.nanmean([q[key]["stat"] ** 2 for _, q in rows]))),
             "interaction": float(0.5 * (vals.max() - vals.min())) if len(vals) > 1 else np.nan,
             "fit form": float(np.max([abs(q[key]["fit form"]) for _, q in rows])),
             "crust": float(np.max([abs(q[key]["crust"]) for _, q in rows])),
             "many-body": np.nan, "many-body one-sided": False}
        mb = mb[np.isfinite(mb)]
        if len(mb):
            # the largest |shift| over the models; the mean would let opposite shifts cancel.
            # One-sided (all shifts of the same sign) keeps its sign, otherwise it is a +- band.
            one_sided = bool(np.all(mb > 0) or np.all(mb < 0))
            big = float(mb[np.argmax(np.abs(mb))])
            c["many-body"], c["many-body one-sided"] = (big if one_sided else abs(big)), one_sided
        parts = [abs(c[k]) for k in ("stat", "interaction", "fit form", "crust", "many-body")]
        c["total"] = float(np.sqrt(np.nansum(np.square(parts))))
        combined[key] = c
    return rows, combined


def mb_text(c, d):
    """The many-body uncertainty: signed if one-sided (same sign for every model), else a +- band."""
    x = c["many-body"]
    if not np.isfinite(x):
        return "-"
    return f"{x:+.{d}f}" if c["many-body one-sided"] else f"+- {x:.{d}f}"


def page_systematics(pdf, variants, colors):
    rows, combined = error_budget(variants)
    if not rows:
        return
    color = {id(v): c for v, c in zip(variants, colors)}
    # --- page 1: bands --------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=A4)
    r_plot = np.linspace(0.02, 0.5, 200)
    vmc = np.array([v.fit(r_plot)[0] for v, _ in rows])
    ax[0].fill_between(r_plot, vmc.min(0), vmc.max(0), color="gray", alpha=0.25, label="VMC fits, all models (this work)")
    afd = [afdmc_fit(v.model, v.three_body) for v, _ in rows]
    afd = np.array([f(r_plot)[0] for f in afd if f is not None])
    if len(afd):
        ax[0].fill_between(r_plot, afd.min(0), afd.max(0), facecolor="none", hatch="///", edgecolor="k", lw=0.5,
                           label=f"AFDMC fits, same models ({REFERENCE.split(',')[0]})")
    for v, _ in rows:
        ax[0].errorbar(v.rho, v.E, v.err, fmt="o", ms=3, color=color[id(v)], alpha=0.8, label=v.name)
    ax[0].set(xlabel=r"$\rho$ (fm$^{-3}$)", ylabel="E/N (MeV)", title="neutron-matter EOS: spread of the NV2+3 models")
    ax[0].legend(fontsize=7)
    for v, _ in rows:
        ax[1].plot(v.star["R"], v.star["M"], color=color[id(v)], lw=1.8, label=f"VMC {v.name}")
        ref = afdmc_star(v)
        if ref is not None:
            ax[1].plot(ref["R"], ref["M"], color=color[id(v)], lw=1, ls="--")
    ax[1].plot([], [], color="gray", ls="--", lw=1, label=f"AFDMC fit, same model\n(extrapolated beyond {AFDMC_RHO_MAX} fm$^{{-3}}$)")
    ax[1].axhline(2.0, color="gray", ls=":", lw=1)
    ax[1].set(xlabel="R (km)", ylabel=r"M (M$_\odot$)", xlim=(8, 16), ylim=(0, 2.8),
              title="mass-radius: models (colours) and method (solid/dashed)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Uncertainties: interaction model and many-body method", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- page 2: tables -------------------------------------------------------
    fig = plt.figure(figsize=A4)
    fmt = lambda x, d: "-" if not np.isfinite(x) else f"{x:+.{d}f}"  # noqa: E731
    head = ["", *[lab for _, lab, _ in QUANTITIES]]
    top = []
    for v, q in rows:
        top.append([v.name, *[f"{q[k]['value']:.{d}f} +- {q[k]['stat']:.{d}f}" for k, _, d in QUANTITIES]])
    c = combined
    top.append(["combined (mean)", *[f"{c[k]['value']:.{d}f}" for k, _, d in QUANTITIES]])
    for src, lab in (("stat", "statistical (VMC)"), ("interaction", "interaction (half range of models)"),
                     ("fit form", "EOS fit form (largest)"), ("crust", "crust (largest)"),
                     ("many-body", "many-body: AFDMC - VMC (largest)"), ("total", "total (in quadrature)")):
        top.append([lab, *[mb_text(c[k], d) if src == "many-body" else f"+- {c[k][src]:.{d}f}"
                           for k, _, d in QUANTITIES]])
    ax = fig.add_axes([0.04, 0.47, 0.92, 0.45])
    ax.axis("off")
    t = ax.table(cellText=top, colLabels=head, loc="upper center", cellLoc="center",
                 colWidths=[0.26] + [0.148] * len(QUANTITIES))
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.45)
    for (row, col), cell in t.get_celld().items():
        if row == 0:
            cell.set_height(1.7 * cell.get_height())
        if row == len(rows) + 1 or row == len(top):
            cell.set_text_props(weight="bold")
    ax.set_title("Results of the NV2+3 models with uncertainties (pure neutron matter, 14 neutrons)", fontsize=11)

    detail = []
    for v, q in rows:
        for src in ("fit form", "crust", "many-body"):
            detail.append([v.name if src == "fit form" else "", src, *[fmt(q[k][src], d) for k, _, d in QUANTITIES]])
    ax = fig.add_axes([0.04, 0.03, 0.92, 0.40])
    ax.axis("off")
    t = ax.table(cellText=detail, colLabels=["model", "shift", *[lab for _, lab, _ in QUANTITIES]], loc="upper center",
                 cellLoc="center", colWidths=[0.17, 0.09] + [0.148] * len(QUANTITIES))
    t.auto_set_font_size(False)
    t.set_fontsize(7)
    t.scale(1, 1.15)
    for (row, _), cell in t.get_celld().items():
        if row == 0:
            cell.set_height(1.7 * cell.get_height())
    ax.set_title("systematic shifts per model (alternative minus default; many-body: AFDMC fit minus VMC, '-' if not "
                 f"published;\nfor the stars the AFDMC fit is extrapolated beyond {AFDMC_RHO_MAX} fm^-3, ours beyond the "
                 "largest computed density)", fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def page_star(pdf, variants, colors):
    fig, ax = plt.subplots(2, 2, figsize=A4)
    rows = []
    dashed = False
    for v, c in zip(variants, colors):
        if v.star is None:
            continue
        for b in v.boots[:40]:
            ax[0, 0].plot(b["R"], b["M"], color=c, alpha=0.07, lw=1)
        s = v.star
        ax[0, 0].plot(s["R"], s["M"], color=c, lw=2, label=v.name)
        ax[0, 1].plot(s["rho_c"], s["M"], color=c, lw=2, label=v.name)
        ax[0, 1].axvline(v.rho.max(), color=c, ls=":", lw=1)
        if np.isfinite(s["rho_cap"]):
            ax[0, 1].axvline(s["rho_cap"], color=c, ls="--", lw=0.8)
        ok = np.isfinite(s["Lambda"]) & (s["M"] > 0.8)
        ax[1, 0].plot(s["M"][ok], s["Lambda"][ok], color=c, lw=2, label=v.name)
        f = lambda k, d=2: f"{s[k]:.{d}f} +- {v.spread(k):.{d}f}"  # noqa: E731
        edge = " (>)" if s["at_edge"] else ""
        rows.append([v.name, f("M_max") + edge, f("R_at_Mmax"), f("R_1.4"), f("Lambda_1.4", 0),
                     f"{s['rho_c_max']:.2f}" + edge,
                     f"{s['rho_cap']:.2f}" if np.isfinite(s["rho_cap"]) else "-", f"{v.rho.max():.2f}"])
        ref = afdmc_star(v)
        if ref is not None and v.wavefunction == "basic":
            ax[0, 0].plot(ref["R"], ref["M"], color=c, lw=1, ls="--")
            dashed = True
    if dashed:
        ax[0, 0].plot([], [], color="gray", lw=1, ls="--", label="dashed: AFDMC fit, same model")
    ax[0, 0].axhline(2.0, color="gray", ls=":", lw=1)
    ax[0, 0].set(xlabel="R (km)", ylabel=r"M (M$_\odot$)", xlim=(8, 16), ylim=(0, 2.8), title="mass-radius")
    ax[0, 1].set(xlabel=r"central density $\rho_c$ (fm$^{-3}$)", ylabel=r"M (M$_\odot$)", xscale="log",
                 title="mass vs central density")
    ax[0, 1].text(0.02, 0.95, "dotted: largest computed density\ndashed: start of c_s^2 = 1 continuation",
                  transform=ax[0, 1].transAxes, fontsize=7, va="top")
    ax[1, 0].axvline(1.4, color="gray", ls=":", lw=1)
    ax[1, 0].axhline(720, color="r", ls=":", lw=1)
    ax[1, 0].text(0.02, 0.04, "red dotted: GW170817 bound Lambda_1.4 < ~720", transform=ax[1, 0].transAxes,
                  fontsize=7, color="r")
    ax[1, 0].set(xlabel=r"M (M$_\odot$)", ylabel=r"$\Lambda$", yscale="log", title="tidal deformability")
    ax[1, 1].axis("off")
    if rows:
        t = ax[1, 1].table(cellText=rows, colLabels=["variant", "M_max", "R(M_max)", "R_1.4", "Lambda_1.4",
                                                     "rho_c\n(M_max)", "c_s^2 = 1\nfrom", "largest\nrun rho"],
                           loc="center", cellLoc="center",
                           colWidths=[0.2, 0.13, 0.13, 0.13, 0.12, 0.1, 0.1, 0.1])
        t.auto_set_font_size(False)
        t.set_fontsize(7)
        t.scale(1.15, 1.9)
        ax[1, 1].set_title("pure neutron stars (masses in M_sun, radii km, densities fm^-3)", fontsize=9)
        ax[1, 1].text(0.5, 0.0, f"(>): heaviest star at the end of the EOS table (rho = {RHO_TABLE_MAX} fm^-3), "
                      "M_max is a lower bound\nAFDMC values: see the uncertainty pages", transform=ax[1, 1].transAxes,
                      ha="center", fontsize=7)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    crust = (f"SLy crust below {CRUST_CORE_DENSITY} fm^-3 (Haensel & Potekhin 2004)" if CRUST else "no crust")
    fig.suptitle(f"Neutron stars from the VMC equation of state\n(pure neutron matter core, {crust}; beyond the "
                 "largest computed density the EOS is the fit's extrapolation)", fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_snapshots(pdf, variants):
    recs = [r for r in variants[0].recs if r.get("configs")]
    if not recs:
        return
    picks = [recs[0], min(recs, key=lambda r: abs(r["density"] - RHO0))]
    fig = plt.figure(figsize=A4)
    for k, rec in enumerate(picks):
        try:
            data = configs(rec)
        except (FileNotFoundError, OSError):
            continue
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        draw_walker(ax, data["r"][0], data["spin"][0], np.asarray(data["t"]), float(data["L"]))
        ax.set_title(f"{variants[0].name}, rho = {rec['density']} fm$^{{-3}}$, L = {float(data['L']):.2f} fm", fontsize=10)
    fig.suptitle("Monte Carlo configurations (one walker; arrows: spin direction of each neutron)", fontsize=12)
    pdf.savefig(fig)
    plt.close(fig)


# =============================================================================
# quality of each run
# =============================================================================
def analyse(rec):
    """Numbers and flags of one run. Returns (dict, configs npz or None)."""
    out = {"flags": []}
    h = np.asarray(rec.get("history", []), dtype=float)
    out["history"] = h
    if len(h) >= 8:
        q = len(h) // 4
        last, prev = h[-q:], h[-2 * q:-q]
        out["opt_end"] = last.mean()
        out["drift"] = last.mean() - prev.mean()
        sig = np.hypot(last.std(ddof=1) / np.sqrt(q), prev.std(ddof=1) / np.sqrt(q))
        if abs(out["drift"]) > max(0.5, 3 * sig):
            out["flags"].append("DRIFT")
        if abs(rec["E_per_N"] - out["opt_end"]) > max(1.0, 4 * np.hypot(rec["error"], last.std(ddof=1) / np.sqrt(q))):
            out["flags"].append("OFFSET")
    else:
        out["opt_end"] = out["drift"] = np.nan
    if len(h) < 20:
        out["flags"].append("FEW")

    data = None
    try:
        data = configs(rec)
    except (FileNotFoundError, OSError):
        data = None
    if data is None or "series_total" not in data:
        out["flags"].append("OLD")
        out["tau"] = out["err_corr"] = np.nan
        return out, None
    e = np.asarray(data["series_total"])
    out["series"] = {k[7:]: np.asarray(data[k]) for k in data.files if k.startswith("series_")}
    out["tau"] = max(integrated_autocorrelation_time(e), 0.5)  # 0.5 = uncorrelated
    out["err_corr"] = e.std(ddof=1) / np.sqrt(len(e)) * np.sqrt(max(2 * out["tau"], 1.0))
    if out["tau"] > 2:
        out["flags"].append("TAU")
    if len(e) < 30:
        out["flags"].append("FEW")
    for k in ("acc_r", "acc_s"):
        a = out["series"].get(k)
        if a is not None and not (0.25 <= a.mean() <= 0.75):
            out["flags"].append("ACC")
            break
    nu, nd, pu, pd = rec["populations"]
    S = abs(nu + pu - nd - pd) / 2
    out["S2_expected"] = S * (S + 1)
    if "S2" in out["series"] and abs(out["series"]["S2"].mean() - out["S2_expected"]) > 1:
        out["flags"].append("S2")
    out["flags"] = sorted(set(out["flags"]))
    return out, data


def label(rec):
    tb = f"+3-{rec['three_body']}" if rec.get("three_body") else ""
    ls = " LS" if wavefunction(rec) == "LS" else ""
    return f"NV2-{rec['model']}{tb}{ls}  rho = {rec['density']:.3f}  pops {''.join(map(str, rec['populations']))}"


def run_page(pdf, rec, a):
    fig, ax = plt.subplots(2, 2, figsize=(11.7, 8.3))
    h = a["history"]
    ax[0, 0].plot(h, lw=1, color="C0")
    if len(h) >= 8:
        q = len(h) // 4
        ax[0, 0].axhline(a["opt_end"], color="C1", ls="--", lw=1, label=f"last quarter {a['opt_end']:.2f}")
        ax[0, 0].axvspan(len(h) - 2 * q, len(h) - q, color="gray", alpha=0.15)
        ax[0, 0].axvspan(len(h) - q, len(h), color="C1", alpha=0.12)
    ax[0, 0].axhline(rec["E_per_N"], color="C3", lw=1, label=f"measured {rec['E_per_N']:.3f}")
    ax[0, 0].set(xlabel="SR iteration", ylabel="E/N (MeV)", title="optimization")
    ax[0, 0].legend(fontsize=8)

    s = a.get("series")
    if s is not None:
        e = s["total"]
        ax[0, 1].plot(e, "o-", ms=3, lw=0.8)
        ax[0, 1].axhline(e.mean(), color="C3", lw=1)
        ax[0, 1].axhspan(e.mean() - a["err_corr"], e.mean() + a["err_corr"], color="C3", alpha=0.15,
                         label=f"mean +- corrected error ({a['err_corr']:.3f})")
        ax[0, 1].set(xlabel="measurement", ylabel="E/N (MeV)", title=f"measurement (tau_int = {a['tau']:.2f})")
        ax[0, 1].legend(fontsize=8)
        ax[1, 0].plot(s["variance"], color="C2", lw=1, label="var(E_L)/N^2")
        ax[1, 0].set(xlabel="measurement", ylabel=r"var$(E_L)/N^2$ (MeV$^2$)", title="sampling")
        ax2 = ax[1, 0].twinx()
        ax2.plot(s["acc_r"], color="C0", lw=1, label="acc positions")
        ax2.plot(s["acc_s"], color="C1", lw=1, label="acc spins")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("acceptance")
        lines = ax[1, 0].get_lines() + ax2.get_lines()
        ax[1, 0].legend(lines, [ln.get_label() for ln in lines], fontsize=8)
        if "S2" in s:
            ax[1, 1].plot(s["S2"], color="C4", lw=1, label=r"$\langle S^2\rangle$")
            ax[1, 1].axhline(a["S2_expected"], color="k", ls=":", lw=1, label=f"S(S+1) = {a['S2_expected']:g}")
            ax[1, 1].set(xlabel="measurement", ylabel=r"$\langle S^2 \rangle$", title="total spin")
            ax[1, 1].legend(fontsize=8)
    else:
        for x in (ax[0, 1], ax[1, 0], ax[1, 1]):
            x.text(0.5, 0.5, "no measurement series\n(record from the earlier code)", ha="center", va="center",
                   transform=x.transAxes)
    flags = ", ".join(a["flags"]) or "none"
    fig.suptitle(f"{label(rec)}\nE/N = {rec['E_per_N']:.3f} +- {rec['error']:.3f} (recorded)"
                 f"   corrected error {a['err_corr']:.3f}   drift {a['drift']:+.2f}   flags: {flags}", fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def summary_page(pdf, rows):
    fig = plt.figure(figsize=A4)
    fig.text(0.5, 0.95, "VMC run quality (flags: see the report.py docstring)", fontsize=12, ha="center")
    head = ["run", "E/N", "err", "err corr.", "tau", "opt. end", "drift", "flags"]
    cells = [[label(r).replace("  ", " "), f"{r['E_per_N']:.3f}", f"{r['error']:.3f}",
              f"{a['err_corr']:.3f}", f"{a['tau']:.2f}", f"{a['opt_end']:.2f}", f"{a['drift']:+.2f}",
              ", ".join(a["flags"]) or "ok"] for r, a in rows]
    bad = [bool([f for f in a["flags"] if f != "OLD"]) for _, a in rows]
    paged_table(pdf, fig, 0.92, cells, head, [0.36, 0.08, 0.07, 0.08, 0.06, 0.08, 0.07, 0.2], bad)


def paged_table(pdf, fig, top, cells, head, widths, bad, row_h=0.026):
    """A table with a fixed row height, continued on new pages (header repeated) instead of being cut.

    fig: the first page, already holding whatever goes above the table; top: where the table starts on it
    (figure fraction). Rows with bad[k] are shaded. Saves and closes every page.
    """
    start = 0
    while True:
        n = max(1, int((top - 0.03) / row_h) - 1)
        chunk, chunk_bad = cells[start:start + n], bad[start:start + n]
        if chunk:
            ax = fig.add_axes([0.03, top - (len(chunk) + 1) * row_h, 0.94, (len(chunk) + 1) * row_h])
            ax.axis("off")
            t = ax.table(cellText=chunk, colLabels=head, bbox=[0, 0, 1, 1], cellLoc="center", colWidths=widths)
            t.auto_set_font_size(False)
            t.set_fontsize(8)
            for k, b in enumerate(chunk_bad, start=1):
                if b:
                    for col in range(len(head)):
                        t[k, col].set_facecolor("#fde2e2")
        pdf.savefig(fig)
        plt.close(fig)
        start += n
        if start >= len(cells):
            return
        fig, top = plt.figure(figsize=A4), 0.95


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/vmc_*.jsonl")
    p.add_argument("--bootstrap", type=int, default=20)
    p.add_argument("--fs-correct", action="store_true", help="fit the finite-size corrected energies")
    p.add_argument("--no-quality", action="store_true", help="skip the per-run quality pages")
    p.add_argument("--quality-only", action="store_true", help="only the quality table and pages (fast)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-crust", action="store_true", help="stars without the SLy crust")
    p.add_argument("--out", default=None, help="default results/reports/report.pdf (or quality.pdf)")
    args = p.parse_args()
    global CRUST
    CRUST = not args.no_crust
    out = pathlib.Path(args.out or ("results/reports/quality.pdf" if args.quality_only else "results/reports/report.pdf"))
    out.parent.mkdir(parents=True, exist_ok=True)

    runs = load(args.results)
    if args.quality_only:
        recs = sorted(select(runs, three_body="any", static_only=None, wavefunction_kind="any"),
                      key=lambda r: (r.get("three_body") or "", r["model"], tuple(r["populations"]), r["density"]))
        rows = [(r, analyse(r)[0]) for r in recs]
        with PdfPages(out) as pdf:
            summary_page(pdf, rows)
            for r, a in rows:
                run_page(pdf, r, a)
        print(f"{'run':52s} {'E/N':>8s} {'err':>6s} {'corr':>6s} {'tau':>5s} {'drift':>6s}  flags")
        for r, a in rows:
            print(f"{label(r):52s} {r['E_per_N']:8.3f} {r['error']:6.3f} {a['err_corr']:6.3f} {a['tau']:5.2f} "
                  f"{a['drift']:+6.2f}  {', '.join(a['flags']) or 'ok'}")
        print(f"\nsaved {out}")
        return
    keys = sorted({(r["model"], r.get("three_body"), wavefunction(r)) for r in runs
                   if tuple(r["populations"]) == PNM and not r.get("static_only")},
                  key=lambda k: (MODEL_ORDER.get(k[0], 9), k[1] is not None, k[2] != "basic"))
    if not keys:
        raise SystemExit("no pure neutron matter runs found")
    rng = np.random.default_rng(args.seed)
    print("variants:", ", ".join(f"{m}{'+3-' + t if t else ''}{' LS' if w == 'LS' else ''}" for m, t, w in keys))
    variants = []
    for m, t, w in keys:
        print(f"  fitting and solving TOV for NV2-{m}{'+3-' + t if t else ''}{' LS' if w == 'LS' else ''} ...",
              flush=True)
        variants.append(Variant(runs, m, t, w, args.fs_correct, args.bootstrap, rng))
    colors = [f"C{k}" for k in range(len(variants))]

    with PdfPages(out) as pdf:
        page_overview(pdf, variants, runs, args)
        page_eos(pdf, variants, colors)
        for model in dict.fromkeys(v.model for v in variants):  # one page per NV2 model
            sub = [(v, c) for v, c in zip(variants, colors) if v.model == model]
            page_decomposition(pdf, [v for v, _ in sub], [c for _, c in sub])
            page_channels(pdf, [v for v, _ in sub], [c for _, c in sub])
        page_structure(pdf, variants)
        page_star(pdf, variants, colors)
        page_systematics(pdf, variants, colors)
        page_snapshots(pdf, variants)
        if not args.no_quality:
            rows = [(r, analyse(r)[0]) for v in variants for r in v.recs]
            summary_page(pdf, rows)
            for r, a in rows:
                run_page(pdf, r, a)
    for v in variants:
        if v.star is not None:
            s = v.star
            print(f"{v.name:16s} M_max {s['M_max']:.2f}  R_1.4 {s['R_1.4']:.2f} km  Lambda_1.4 {s['Lambda_1.4']:.0f}  "
                  f"rho_c(Mmax) {s['rho_c_max']:.2f}" + ("  (end of table: M_max is a lower bound)" if s["at_edge"] else ""))
            ref = afdmc_star(v) if v.wavefunction == "basic" else None
            if ref is not None:
                print(f"{'  AFDMC fit':16s} M_max {ref['M_max']:.2f}  R_1.4 {ref['R_1.4']:.2f} km  "
                      f"Lambda_1.4 {ref['Lambda_1.4']:.0f}  rho_c(Mmax) {ref['rho_c_max']:.2f}")
        else:
            print(f"{v.name:16s} {len(v.rho)} densities (>= 5 needed for the EOS fit and the star)")
    rows, combined = error_budget(variants)
    if combined:
        print("\nNV2+3 models combined (mean +- stat +- interaction +- fit form +- crust; many-body = AFDMC - VMC):")
        for key, _, d in QUANTITIES:
            c = combined[key]
            print(f"  {key:11s} {c['value']:8.{d}f} +- {c['stat']:.{d}f} +- {c['interaction']:.{d}f} "
                  f"+- {c['fit form']:.{d}f} +- {c['crust']:.{d}f}   many-body {mb_text(c, d)}   "
                  f"total +- {c['total']:.{d}f}")
        summary = pathlib.Path("results/summary") / f"{out.stem}_errors.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps({"combined": combined,
                                       "models": {v.name: q for v, q in rows},
                                       "crust": CRUST}, indent=2, default=float))
        print(f"saved {summary}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
