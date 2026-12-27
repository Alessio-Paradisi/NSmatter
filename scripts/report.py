"""The two PDF reports of the VMC neutron-matter results: physics and checks.

results/reports/report.pdf -- physics
  overview        what was computed and a table of all runs (E/N, kinetic, potential, three-body)
  EOS             E/N(rho) with fit, free gas and published benchmarks (Lovato et al. 2022);
                  pressure and speed of sound of the fit
  decomposition   per NV2 model: kinetic / potential and operator groups vs rho, table at rho0,
                  every operator channel at the lowest / ~rho0 / highest density
  structure       per case: pair distribution and spin correlation, vs r and vs k_F r
  neutron stars   mass-radius with bootstrap band, central density, tidal deformability, table
  uncertainties   bands of the NV2+3 models and error budget (variants.error_budget)

results/reports/quality.pdf -- checks
  summary         one line per run, with flags (below)
  EOS fit         residuals of the fit
  convergence     the longer optimizations in results/checks/ against the production runs
  runs            one page per run: optimization, measurement series with tau_int and the corrected
                  error sigma/sqrt(M) sqrt(2 tau_int), variance and acceptance, total spin
  configurations  3D walkers of every case at the lowest density and near rho0

The physics report needs only the run records (results/data/). The checks also need results/configs/:
when configurations are missing the file is called quality_partial.pdf, so that a complete
quality.pdf is never replaced by an incomplete one.

A case is an NV2 model with or without an NV3 force and spin-orbit correlations ("Ib", "Ib+Ibs",
"Ib+Ibs_LS"; see nsmatter/outputs.py). All cases found are compared on the same pages; --cases picks some.
Also written: results/summary/report_errors.json (error budget) and runs.csv (table of all runs).
Single plots for the article: scripts/plot_results.py.

Finite-size correction (--fs-correct): E/N -> E/N - (E_FG,box - E_FG,inf)/N, the shell effect of the
free Fermi gas of the same N in the same box; used for the fit and the stars.

Flags:
  DRIFT   last two optimization quarters differ by > max(0.5 MeV, 3 sigma): not converged
  OFFSET  measured E/N differs from the end of the optimization by > max(1 MeV, 4 sigma)
  ACC     an acceptance outside [0.25, 0.75]: step sizes badly tuned
  TAU     tau_int > 2: the recorded error is underestimated (use the corrected one)
  FEW     fewer than 30 measurements or 20 iterations
  S2      <S^2> deviates by more than 1 from S(S+1)
  NOSER   no measurement series (configuration file missing): TAU cannot be checked

Usage (from ~/projects/nsmatter, venv active):
    python scripts/report.py                                # both reports, all cases
    python scripts/report.py --only checks                  # seconds
    python scripts/report.py --cases Ib+Ibs Ib+Ibs_LS       # report_Ib+Ibs_vs_Ib+Ibs_LS.pdf, ...
    python scripts/report.py --results "results/data/remeasured/*.jsonl" --tag remeasured
"""

import argparse
import csv
import datetime
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from nsmatter import labels as lab  # noqa: E402
from nsmatter import panels  # noqa: E402
from nsmatter.benchmarks import AFDMC_RHO_MAX, REFERENCE, afdmc_fit  # noqa: E402
from nsmatter.eos import CRUST_CORE_DENSITY, RHO0  # noqa: E402
from nsmatter.outputs import ALL_DATA, CHECKS, REPORTS, SUMMARY, code_version, record_case  # noqa: E402
from nsmatter.plotting import draw_walker  # noqa: E402
from nsmatter.potentials.nv2_vmc import GROUPS  # noqa: E402
from nsmatter.results import configs, has_configs, load, select, wavefunction  # noqa: E402
from nsmatter.stats import integrated_autocorrelation_time  # noqa: E402
from nsmatter.variants import QUANTITIES, RHO_TABLE_MAX, afdmc_star, error_budget, make_variants  # noqa: E402

A4 = (11.7, 8.3)  # landscape, in


def generated():
    """Footer line: date and code commit."""
    return f"generated {datetime.date.today():%Y-%m-%d}, code {code_version() or '?'}"


def finish(pdf, fig, title=None):
    """Title, tight_layout, save the page, close the figure."""
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# =============================================================================
# physics
# =============================================================================
def page_overview(pdf, variants, args):
    """Settings and the table of all runs (E/N, T, V, 3N), flags marked."""
    fig = plt.figure(figsize=A4)
    fig.text(0.05, 0.94, "VMC neutron matter with the Norfolk (NV2 / NV2+3) interactions", fontsize=16, weight="bold")
    fig.text(0.95, 0.94, generated(), fontsize=8.5, ha="right")
    records = [r for v in variants for r in v.recs]
    s = next((r["settings"] for r in records if r.get("settings")), {})
    lines = [
        f"cases: {', '.join(v.name for v in variants)}   (pure neutron matter, 7 up + 7 down neutrons, periodic box)",
        "wavefunction: exp(J) [1 + sum U_ij] Phi (central Jastrow + spin-isospin-tensor correlations, plane-wave Slater;"
        " 'LS corr.': also spin-orbit correlations)",
        f"settings: {s.get('walkers', '?')} walkers, {s.get('iterations', '?')} optimization iterations, "
        f"{s.get('measurements', '?')} measurements, {s.get('n_terms', '?')} radial terms; "
        f"{len(records)} runs, code versions in runs.csv",
        f"finite-size correction in fits: {'yes' if args.fs_correct else 'no'};  bootstrap samples: {args.bootstrap}",
        "energies per neutron in MeV; errors are statistical (VMC); E/N is a variational upper bound."
        "  Checks of every run: quality.pdf",
    ]
    for k, ln in enumerate(lines):
        fig.text(0.05, 0.88 - 0.035 * k, ln, fontsize=9)
    head = ["case", "density (1/fm\u00b3)", "E/N", "kinetic", "potential", "three-body", "free gas: box - infinite"]
    cells = []
    for v in variants:
        for r in v.recs:
            c = r.get("components", {})
            f = lambda k: f"{c[k][0]:.2f} +- {c[k][1]:.2f}" if k in c else "-"  # noqa: E731
            cells.append([v.name, f"{r['density']:.3f}", f"{r['E_per_N']:.3f} +- {r['error']:.3f}", f("kinetic"),
                          f("potential"), f("group_three-body"),
                          f"{r.get('free_gas_box', np.nan) - r.get('free_gas_infinite', np.nan):+.2f}"])
    paged_table(pdf, fig, 0.69, cells, head, [0.2, 0.1, 0.14, 0.14, 0.14, 0.14, 0.14], [False] * len(cells))


def page_eos(pdf, variants, colors):
    """E/N with fit and benchmarks; P(rho) and c_s^2(rho) of the fit."""
    fig = plt.figure(figsize=A4)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    panels.energy(fig.add_subplot(gs[:, 0]), variants, colors)
    panels.pressure(fig.add_subplot(gs[0, 1]), variants, colors)
    panels.sound_speed(fig.add_subplot(gs[1, 1]), variants, colors)
    finish(pdf, fig, "Equation of state of pure neutron matter")


def page_decomposition(pdf, variants, colors):
    """One NV2 model: T, V and operator groups vs rho, table at rho0."""
    fig = plt.figure(figsize=A4)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    panels.terms(ax[0], variants, colors)
    panels.groups(ax[1], variants)
    ax[2].axis("off")
    at_rho0 = [(v, min(recs, key=lambda r: abs(r["density"] - RHO0))) for v in variants
               if (recs := [r for r in v.recs if "components" in r])]
    if at_rho0:
        cells = []
        for k in ["total", "kinetic", "potential"] + [f"group_{g}" for g in GROUPS]:
            m = [rec["components"].get(k) for _, rec in at_rho0]
            cells.append([k.replace("group_", "")] + [f"{x[0]:.2f} +- {x[1]:.2f}" if x else "-" for x in m])
        t = ax[2].table(cellText=cells, colLabels=["per neutron (MeV)"]
                        + [v.name.replace(" (", "\n(") for v, _ in at_rho0], loc="center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.scale(0.75, 1.25)
        for (row, _), cell in t.get_celld().items():
            if row == 0:  # header: room for the two-line names
                cell.set_height(1.8 * cell.get_height())
        ax[2].set_title(f"values at the density closest to {RHO0} {lab.DENSITY_UNIT} (every channel: next page)", fontsize=10)
    finish(pdf, fig, f"Energy decomposition, NV2-{variants[0].model}")


def page_channels(pdf, variants, colors):
    """One NV2 model: every channel at the lowest, ~rho0 and highest density."""
    picks = panels.channel_densities(variants)
    if not picks:
        return
    fig, ax = plt.subplots(1, len(picks), figsize=A4, squeeze=False)
    for k, (a, rho) in enumerate(zip(ax[0], picks)):
        panels.channels(a, variants, colors, rho, names=k == 0)
    handles = {name: h for a in ax[0] for h, name in zip(*a.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.suptitle(f"Every operator channel of the potential, NV2-{variants[0].model}: low density, saturation, high density\n"
                 r"(in neutron matter $\tau_i\cdot\tau_j = 1$: only sums over isospin channels are basis-independent)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    pdf.savefig(fig)
    plt.close(fig)


def page_structure(pdf, variant):
    """One case: g(r) and C_sigma(r) at all densities, vs r and vs k_F r."""
    recs = [r for r in variant.recs if "structure" in r]
    if not recs:
        return
    fig, ax = plt.subplots(2, 2, figsize=A4)
    for k in (0, 1):
        panels.pair_distribution(ax[0, k], recs, scaled=bool(k))
        panels.spin_correlation(ax[1, k], recs, scaled=bool(k))
    finish(pdf, fig, f"Structure of neutron matter, {variant.name}: correlation hole and spin pairing")


def page_star(pdf, variants, colors, crust):
    """M(R) with bootstrap band, M(rho_c), Lambda(M), table of M_max, R_1.4, Lambda_1.4."""
    fig, ax = plt.subplots(2, 2, figsize=A4)
    panels.mass_radius(ax[0, 0], variants, colors)
    panels.mass_density(ax[0, 1], variants, colors)
    panels.tidal(ax[1, 0], variants, colors)
    rows = []
    for v in variants:
        if v.star is None:
            continue
        s = v.star
        f = lambda k, d=2: f"{s[k]:.{d}f} +- {v.spread(k):.{d}f}"  # noqa: E731
        edge = " (>)" if s["at_edge"] else ""
        rows.append([v.name, f("M_max") + edge, f("R_at_Mmax"), f("R_1.4"), f("Lambda_1.4", 0),
                     f"{s['rho_c_max']:.2f}" + edge,
                     f"{s['rho_cap']:.2f}" if np.isfinite(s["rho_cap"]) else "-", f"{v.rho.max():.2f}"])
    ax[1, 1].axis("off")
    if rows:
        t = ax[1, 1].table(cellText=rows, colLabels=["case", "maximum\nmass", "radius at\nmax. mass", "radius at\n1.4 M_sun",
                                                     "tidal def.\nat 1.4 M_sun", "central\ndensity\n(max. mass)",
                                                     "c_s^2 = 1\nfrom", "largest\ncomputed\ndensity"],
                           loc="center", cellLoc="center", colWidths=[0.2, 0.13, 0.13, 0.13, 0.12, 0.1, 0.1, 0.1])
        t.auto_set_font_size(False)
        t.set_fontsize(6.5)
        t.scale(1.15, 1.9)
        for (row, _), cell in t.get_celld().items():
            if row == 0:
                cell.set_height(1.5 * cell.get_height())
        ax[1, 1].set_title("pure neutron stars (masses in M_sun, radii in km, densities in 1/fm\u00b3)", fontsize=9)
        ax[1, 1].text(0.5, 0.0, f"(>): heaviest star at the end of the EOS table ({RHO_TABLE_MAX} 1/fm\u00b3), "
                      "a lower bound\nAFDMC values: see the uncertainty pages", transform=ax[1, 1].transAxes,
                      ha="center", fontsize=7)
    crust = f"SLy crust below {CRUST_CORE_DENSITY} 1/fm\u00b3 (Haensel & Potekhin 2004)" if crust else "no crust"
    finish(pdf, fig, f"Neutron stars from the VMC equation of state\n(pure neutron matter core, {crust};\n"
           "beyond the largest computed density the EOS is the fit's extrapolation)")


def mb_text(c, d):
    """The many-body uncertainty: signed if one-sided (same sign for every model), else a +- band."""
    x = c["many-body"]
    if not np.isfinite(x):
        return "-"
    return f"{x:+.{d}f}" if c["many-body one-sided"] else f"+- {x:.{d}f}"


def page_systematics(pdf, variants, colors):
    """NV2+3 only: bands of the models (page 1) and the error budget tables (page 2)."""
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
    ax[0].set(xlabel=lab.DENSITY, ylabel=lab.ENERGY, title="neutron-matter EOS: spread of the NV2+3 models")
    ax[0].legend(fontsize=7)
    for v, _ in rows:
        ax[1].plot(v.star["R"], v.star["M"], color=color[id(v)], lw=1.8, label=f"VMC {v.name}")
        ref = afdmc_star(v)
        if ref is not None:
            ax[1].plot(ref["R"], ref["M"], color=color[id(v)], lw=1, ls="--")
    ax[1].plot([], [], color="gray", ls="--", lw=1, label=f"AFDMC fit, same model\n(extrapolated beyond {AFDMC_RHO_MAX} {lab.DENSITY_UNIT})")
    ax[1].axhline(2.0, color="gray", ls=":", lw=1)
    ax[1].set(xlabel=lab.RADIUS, ylabel=lab.MASS, xlim=(8, 16), ylim=(0, 2.8),
              title="mass-radius: models (colours) and method (solid/dashed)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Uncertainties: interaction model and many-body method", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- page 2: tables -------------------------------------------------------
    fig = plt.figure(figsize=A4)
    fmt = lambda x, d: "-" if not np.isfinite(x) else f"{x:+.{d}f}"  # noqa: E731
    head = ["", *[text for _, text, _ in QUANTITIES]]
    top = []
    for v, q in rows:
        top.append([v.name, *[f"{q[k]['value']:.{d}f} +- {q[k]['stat']:.{d}f}" for k, _, d in QUANTITIES]])
    c = combined
    top.append(["combined (mean)", *[f"{c[k]['value']:.{d}f}" for k, _, d in QUANTITIES]])
    for src, text in (("stat", "statistical (VMC)"), ("interaction", "interaction (half range of models)"),
                     ("fit form", "EOS fit form (largest)"), ("crust", "crust (largest)"),
                     ("many-body", "many-body: AFDMC - VMC (largest)"), ("total", "total (in quadrature)")):
        top.append([text, *[mb_text(c[k], d) if src == "many-body" else f"+- {c[k][src]:.{d}f}"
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
    t = ax.table(cellText=detail, colLabels=["model", "shift", *[text for _, text, _ in QUANTITIES]], loc="upper center",
                 cellLoc="center", colWidths=[0.17, 0.09] + [0.148] * len(QUANTITIES))
    t.auto_set_font_size(False)
    t.set_fontsize(7)
    t.scale(1, 1.15)
    for (row, _), cell in t.get_celld().items():
        if row == 0:
            cell.set_height(1.7 * cell.get_height())
    ax.set_title("systematic shifts per model (alternative minus default; many-body: AFDMC fit minus VMC, '-' if not "
                 f"published;\nfor the stars the AFDMC fit is extrapolated beyond {AFDMC_RHO_MAX} 1/fm\u00b3, ours beyond the "
                 "largest computed density)", fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def write_physics(out, variants, colors, args):
    """report.pdf: overview, EOS, per-model decomposition, structure, stars, uncertainties."""
    with PdfPages(out) as pdf:
        page_overview(pdf, variants, args)
        page_eos(pdf, variants, colors)
        for model in dict.fromkeys(v.model for v in variants):  # two pages per NV2 model
            sub = [(v, c) for v, c in zip(variants, colors) if v.model == model]
            page_decomposition(pdf, [v for v, _ in sub], [c for _, c in sub])
            page_channels(pdf, [v for v, _ in sub], [c for _, c in sub])
        for v in variants:
            page_structure(pdf, v)
        page_star(pdf, variants, colors, not args.no_crust)
        page_systematics(pdf, variants, colors)


# =============================================================================
# checks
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
    except OSError:
        data = None
    if data is None or "series_total" not in data:
        out["flags"].append("NOSER")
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
    """Run name for titles and tables, e.g. NV2-Ib+3-Ib* LS  rho = 0.160  N = 7+7."""
    tb = f"+3-{rec['three_body']}" if rec.get("three_body") else ""
    ls = " LS" if wavefunction(rec) == "LS" else ""
    return f"NV2-{rec['model']}{tb}{ls}  rho = {rec['density']:.3f}  N = {'+'.join(str(n) for n in rec['populations'] if n)}"


def run_page(pdf, rec, a, note=""):
    """Checks of one run (a = analyse(rec)[0]): optimization, series with tau_int, variance, acceptances, S^2."""
    fig, ax = plt.subplots(2, 2, figsize=A4)
    h = a["history"]
    ax[0, 0].plot(h, lw=1, color="C0")
    if len(h) >= 8:
        q = len(h) // 4
        ax[0, 0].axhline(a["opt_end"], color="C1", ls="--", lw=1, label=f"last quarter {a['opt_end']:.2f}")
        ax[0, 0].axvspan(len(h) - 2 * q, len(h) - q, color="gray", alpha=0.15)
        ax[0, 0].axvspan(len(h) - q, len(h), color="C1", alpha=0.12)
    ax[0, 0].axhline(rec["E_per_N"], color="C3", lw=1, label=f"measured {rec['E_per_N']:.3f}")
    ax[0, 0].set(xlabel="optimization iteration", ylabel=lab.ENERGY, title="optimization")
    ax[0, 0].legend(fontsize=8)

    s = a.get("series")
    if s is not None:
        e = s["total"]
        ax[0, 1].plot(e, "o-", ms=3, lw=0.8)
        ax[0, 1].axhline(e.mean(), color="C3", lw=1)
        ax[0, 1].axhspan(e.mean() - a["err_corr"], e.mean() + a["err_corr"], color="C3", alpha=0.15,
                         label=f"mean +- corrected error ({a['err_corr']:.3f})")
        ax[0, 1].set(xlabel="measurement $m$", ylabel="$E_m/N$ (MeV)", title=f"measurement ({lab.TAU_INT} = {a['tau']:.2f})")
        ax[0, 1].legend(fontsize=8)
        ax[1, 0].plot(s["variance"], color="C2", lw=1, label=r"variance of $E_L/N$")
        ax[1, 0].set(xlabel="measurement $m$", ylabel=r"variance of $E_L/N$ (MeV$^2$)", title="sampling")
        ax2 = ax[1, 0].twinx()
        ax2.plot(s["acc_r"], color="C0", lw=1, label="acceptance, positions")
        ax2.plot(s["acc_s"], color="C1", lw=1, label="acceptance, spinors")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("acceptance")
        lines = ax[1, 0].get_lines() + ax2.get_lines()
        ax[1, 0].legend(lines, [ln.get_label() for ln in lines], fontsize=8)
        if "S2" in s:
            ax[1, 1].plot(s["S2"], color="C4", lw=1, label="measured")
            ax[1, 1].axhline(a["S2_expected"], color="k", ls=":", lw=1, label=f"exact, S(S+1) = {a['S2_expected']:g}")
            ax[1, 1].set(xlabel="measurement $m$", ylabel="total spin squared", title="total spin")
            ax[1, 1].legend(fontsize=8)
    else:  # the record still has the averages
        c = rec.get("components", {})
        f = lambda k, d: f"{c[k][0]:.{d}f} +- {c[k][1]:.{d}f}" if k in c else "-"  # noqa: E731
        texts = (f"E/N = {rec['E_per_N']:.3f} +- {rec['error']:.3f} MeV",
                 f"variance of E_L/N: {f('variance', 1)} MeV\u00b2\nacceptance, positions: {f('acc_r', 3)}\n"
                 f"acceptance, spinors: {f('acc_s', 3)}", f"total spin squared: {f('S2', 3)}")
        for x, text, title in zip((ax[0, 1], ax[1, 0], ax[1, 1]), texts, ("measurement", "sampling", "total spin")):
            x.text(0.5, 0.5, f"{text}\n\n(averages only: the series was in the\nmissing configuration file)",
                   ha="center", va="center", transform=x.transAxes)
            x.set(title=title, xticks=[], yticks=[])
    fig.suptitle(f"{label(rec)}{note}\nE/N = {rec['E_per_N']:.3f} +- {rec['error']:.3f} (recorded)   corrected error "
                 f"{number(a['err_corr'], '.3f')}   drift {a['drift']:+.2f}   flags: {', '.join(a['flags']) or 'none'}", fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def number(x, fmt):
    """NaN printed as "-" in the tables."""
    return format(x, fmt) if np.isfinite(x) else "-"


def summary_page(pdf, rows):
    """One line per run with E/N, naive and corrected error, tau_int, drift, flags; rows = [(rec, analyse(rec)[0])]."""
    fig = plt.figure(figsize=A4)
    n = sum("series" in a for _, a in rows)
    fig.text(0.5, 0.95, "Checks of the VMC runs (flags: see the docstring of scripts/report.py)", fontsize=12, ha="center")
    fig.text(0.5, 0.925, f"{generated()}; configuration files available for {n} of {len(rows)} runs"
             + ("" if n == len(rows) else " (without them: no measurement series, tau_int or snapshots)"), fontsize=8.5, ha="center")
    head = ["run", "E/N", "error", "corrected", "\u03c4_int", "opt. end", "drift", "flags"]
    cells = [[label(r).replace("  ", " "), f"{r['E_per_N']:.3f}", f"{r['error']:.3f}", number(a["err_corr"], ".3f"),
              number(a["tau"], ".2f"), number(a["opt_end"], ".2f"), number(a["drift"], "+.2f"),
              ", ".join(a["flags"]) or "ok"] for r, a in rows]
    paged_table(pdf, fig, 0.90, cells, head, [0.36, 0.08, 0.07, 0.08, 0.06, 0.08, 0.07, 0.2],
                [bool(set(a["flags"]) - {"NOSER"}) for _, a in rows])


def page_convergence(pdf, runs, checks):
    """Each longer optimization in results/checks/ against the production run of the same point."""
    if not checks:
        return
    fig, ax = plt.subplots(1, len(checks), figsize=A4, squeeze=False)
    for x, rec in zip(ax[0], checks):
        same = select(runs, rec["model"], rec["populations"], rec["density"], three_body=rec.get("three_body"),
                      wavefunction_kind=wavefunction(rec))
        for r, c, name in [(rec, "C3", "test")] + [(r, "C0", "production") for r in same]:
            x.plot(r["history"], color=c, lw=1, alpha=0.8)
            x.axhspan(r["E_per_N"] - r["error"], r["E_per_N"] + r["error"], color=c, alpha=0.3,
                      label=f"{name}: {len(r['history'])} iterations, measured {r['E_per_N']:.2f} +- {r['error']:.2f}")
        x.set(xlabel="optimization iteration", ylabel=lab.ENERGY, title=label(rec))
        x.legend(fontsize=8)
    finish(pdf, fig, "Convergence with the number of optimization iterations (bands: measured energies)")


def page_snapshots(pdf, variant):
    """Walker 0 at the lowest density and near rho0 (needs the configs)."""
    recs = [r for r in variant.recs if has_configs(r)]
    if not recs:
        return
    picks = [recs[0], min(recs, key=lambda r: abs(r["density"] - RHO0))]
    picks = picks[:1] if picks[0] is picks[1] else picks
    fig = plt.figure(figsize=A4)
    for k, rec in enumerate(picks):
        data = configs(rec)
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        draw_walker(ax, data["r"][0], data["spin"][0], np.asarray(data["t"]), float(data["L"]))
        ax.set_title(f"{lab.rho(rec['density'])} {lab.DENSITY_UNIT}, $L$ = {float(data['L']):.2f} fm", fontsize=10)
    fig.suptitle(f"Configurations, {variant.name} (one walker; arrows: spin direction of each neutron)", fontsize=12)
    pdf.savefig(fig)
    plt.close(fig)


def write_checks(out, runs, variants, colors, checks, rows):
    """quality.pdf: summary, fit residuals, convergence, one page per run, snapshots."""
    with PdfPages(out) as pdf:
        summary_page(pdf, rows)
        if any(v.fit is not None for v in variants):
            fig, ax = plt.subplots(figsize=A4)
            panels.residuals(ax, variants, colors)
            finish(pdf, fig)
        page_convergence(pdf, runs, checks)
        for r, a in rows:
            run_page(pdf, r, a)
        for v in variants:
            page_snapshots(pdf, v)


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


def write_summary(name, variants, rows, combined, crust):
    """The numbers behind the report as text: error budget (JSON) and one line per run (CSV)."""
    SUMMARY.mkdir(parents=True, exist_ok=True)
    paths = []
    if combined:
        paths.append(SUMMARY / f"report_errors{name}.json")
        paths[-1].write_text(json.dumps({"combined": combined, "models": {v.name: q for v, q in rows},
                                         "crust": crust}, indent=2, default=float))
    paths.append(SUMMARY / f"runs{name}.csv")
    keys = ("kinetic", "potential", *(f"group_{g}" for g in GROUPS))
    with paths[-1].open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "density_fm-3", "N", "E_per_N_MeV", "error"]
                   + [x for k in keys for x in (k.replace("group_", ""), k.replace("group_", "") + "_error")]
                   + ["free_gas_box", "free_gas_infinite", "code", "date"])
        for v in variants:
            for r in v.recs:
                c = r.get("components", {})
                w.writerow([record_case(r), r["density"], r.get("N", sum(r["populations"])), r["E_per_N"], r["error"]]
                           + [x for k in keys for x in c.get(k, ["", ""])]
                           + [r.get("free_gas_box"), r.get("free_gas_infinite"), r.get("commit"), r.get("date")])
    return paths


def main():
    """Parse, build the variants, write the requested report(s) and the summary files."""
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=ALL_DATA)
    p.add_argument("--cases", nargs="+", default=None, help="e.g. Ib+Ibs Ib+Ibs_LS; default all")
    p.add_argument("--only", choices=("physics", "checks"), default=None, help="write one of the two reports")
    p.add_argument("--tag", default=None, help="added to the file names, to keep a variant of the reports apart")
    p.add_argument("--bootstrap", type=int, default=20)
    p.add_argument("--fs-correct", action="store_true", help="fit the finite-size corrected energies")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-crust", action="store_true", help="stars without the SLy crust")
    args = p.parse_args()
    name = (f"_{'_vs_'.join(args.cases)}" if args.cases else "") + (f"_{args.tag}" if args.tag else "")
    REPORTS.mkdir(parents=True, exist_ok=True)

    runs = load(args.results)
    print("fitting and solving TOV for every case ...", flush=True)
    variants = make_variants(runs, args.cases, args.fs_correct, 0 if args.only == "checks" else args.bootstrap,
                             args.seed, not args.no_crust)
    colors = [v.color for v in variants]
    saved = []

    if args.only != "checks":
        saved.append(REPORTS / f"report{name}.pdf")
        write_physics(saved[-1], variants, colors, args)
        for v in variants:
            if v.star is None:
                print(f"{v.name:24s} {len(v.rho)} densities (>= 5 needed for the EOS fit and the star)")
                continue
            for title, s in ((v.name, v.star), ("  AFDMC fit", afdmc_star(v) if v.wavefunction == "basic" else None)):
                if s is not None:
                    print(f"{title:24s} M_max {s['M_max']:.2f}  R_1.4 {s['R_1.4']:.2f} km  Lambda_1.4 {s['Lambda_1.4']:.0f}  "
                          f"rho_c(Mmax) {s['rho_c_max']:.2f}" + ("  (end of table: M_max is a lower bound)" if s["at_edge"] else ""))
        rows, combined = error_budget(variants)
        if combined:
            print("\nNV2+3 models combined (mean +- stat +- interaction +- fit form +- crust; many-body = AFDMC - VMC):")
            for key, _, d in QUANTITIES:
                c = combined[key]
                print(f"  {key:11s} {c['value']:8.{d}f} +- {c['stat']:.{d}f} +- {c['interaction']:.{d}f} "
                      f"+- {c['fit form']:.{d}f} +- {c['crust']:.{d}f}   many-body {mb_text(c, d)}   "
                      f"total +- {c['total']:.{d}f}")
        saved += write_summary(name, variants, rows, combined, not args.no_crust)

    if args.only != "physics":
        # every run, also those that are not pure neutron matter
        recs = select(runs, three_body="any", static_only=None, wavefunction_kind="any")
        if args.cases:
            recs = [r for r in recs if record_case(r) in args.cases]
        order = {v.case: k for k, v in enumerate(variants)}
        recs.sort(key=lambda r: (order.get(record_case(r), 99), record_case(r), tuple(r["populations"]), r["density"]))
        rows = [(r, analyse(r)[0]) for r in recs]
        checks = [r for f in sorted(glob.glob(str(CHECKS / "*.jsonl"))) for r in load(f)
                  if not args.cases or record_case(r) in args.cases]
        complete = all("series" in a for _, a in rows)
        saved.append(REPORTS / f"quality{name}{'' if complete else '_partial'}.pdf")
        write_checks(saved[-1], runs, variants, colors, checks, rows)
        print(f"\n{'run':52s} {'E/N':>8s} {'err':>6s} {'corr':>6s} {'tau':>5s} {'drift':>6s}  flags")
        for r, a in rows:
            print(f"{label(r):52s} {r['E_per_N']:8.3f} {r['error']:6.3f} {number(a['err_corr'], '.3f'):>6s} "
                  f"{number(a['tau'], '.2f'):>5s} {number(a['drift'], '+.2f'):>6s}  {', '.join(a['flags']) or 'ok'}")
        if not complete:
            print("configuration files are missing: written as a partial report, a complete quality.pdf is left untouched")
    print()
    for path in saved:
        print(f"saved {path}")


if __name__ == "__main__":
    main()
