"""The computed cases of pure neutron matter, each with its EOS fit, its stars and their uncertainties.

A Variant is one NV2 model with or without an NV3 force and spin-orbit correlations. Used by
scripts/report.py and scripts/plot_results.py, so that both draw exactly the same curves.
"""

import numpy as np

from .benchmarks import afdmc_fit
from .eos import RHO0, attach_crust, causal_cap, eos_table, fit_pnm, fit_powers, thermodynamics
from .outputs import case_name
from .results import select, wavefunction
from .tov import TabulatedEOS, mass_radius

PNM = (7, 7, 0, 0)
RHO_TABLE_MAX = 2.0  # fm^-3, end of the EOS table for the stars
MODEL_ORDER = {"Ia": 0, "Ib": 1, "IIa": 2, "IIb": 3}


class Variant:
    """Runs of one NV2 model with or without an NV3 force, with fit and stars.

    fit/star stay None with < 5 densities; boots = stars from the bootstrap refits.
    """

    def __init__(self, runs, model, three_body, wf, fs_correct, n_boot, rng, crust=True):
        self.model, self.three_body, self.wavefunction = model, three_body, wf
        self.crust = crust
        self.case = case_name(model, three_body, wf)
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
            self.star = build_star(self.fit, crust)
            for _ in range(n_boot):
                try:
                    f, _ = fit_pnm(self.rho, self.E_fit_data + self.err * rng.standard_normal(len(self.E)),
                                   self.err, p0=self.fit.params)
                    self.boots.append(build_star(f, crust))
                except (RuntimeError, ValueError):
                    continue

    def spread(self, key):
        """Bootstrap std of a star quantity (NaN with < 2 samples)."""
        vals = [b[key] for b in self.boots if np.isfinite(b.get(key, np.nan))]
        return float(np.std(vals)) if len(vals) > 1 else np.nan


def build_star(fit, crust=True):
    """M(R) sequence of pure neutron matter for a fit, with c_s^2 <= 1 continuation; adds rho_c per star.

    crust: SLy crust below CRUST_CORE_DENSITY.
    Also stores E/N and P of neutron matter at rho0 ("E_rho0", "P_rho0") for the error budget.
    """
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


def make_variants(runs, cases=None, fs_correct=False, n_boot=0, seed=0, crust=True):
    """One Variant per case found in the pure-neutron-matter runs, in a fixed order; cases: only these."""
    keys = sorted({(r["model"], r.get("three_body"), wavefunction(r)) for r in runs
                   if tuple(r["populations"]) == PNM and not r.get("static_only")},
                  key=lambda k: (MODEL_ORDER.get(k[0], 9), k[1] is not None, k[2] != "basic"))
    colors = {k: f"C{n}" for n, k in enumerate(keys)}  # a case keeps its colour also when drawn alone
    if cases:
        found = {case_name(*k) for k in keys}
        if set(cases) - found:
            raise SystemExit(f"no neutron-matter runs for {sorted(set(cases) - found)}; available: {sorted(found)}")
        keys = [k for k in keys if case_name(*k) in cases]
    if not keys:
        raise SystemExit("no pure neutron matter runs found")
    rng = np.random.default_rng(seed)
    variants = [Variant(runs, *k, fs_correct, n_boot, rng, crust) for k in keys]
    for v, k in zip(variants, keys):
        v.color = colors[k]
    return variants


def afdmc_star(variant):
    """Stars of the published AFDMC fit for this variant's interaction, or None."""
    fit = afdmc_fit(variant.model, variant.three_body)
    return None if fit is None else build_star(fit, variant.crust)


QUANTITIES = (  # key, label, decimals
    ("E_rho0", "E/N at 0.16 1/fm\u00b3\n(MeV)", 2), ("P_rho0", "P at 0.16 1/fm\u00b3\n(MeV/fm\u00b3)", 2),
    ("M_max", "maximum mass\n(M_sun)", 2), ("R_1.4", "radius at\n1.4 M_sun (km)", 2),
    ("Lambda_1.4", "tidal deformability\nat 1.4 M_sun", 0))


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
        alt = build_star(fit_powers(v.rho, v.E_fit_data, v.err), v.crust)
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
