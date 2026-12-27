"""Single plots for the article: every plot is saved as its own PDF in results/figures/.

The curves are the same as in scripts/report.py (both use nsmatter/panels.py).

Modes and files (<cases>: the --cases drawn together, or "all"):
  eos      eos_energy, eos_pressure, eos_sound_speed _<cases>
  star     star_mass_radius, star_central_density, star_tidal _<cases>
  energy   energy_terms (kinetic, potential, total) and energy_groups (by operator) _<cases>;
           energy_channels_<cases>_rho<density> (every operator channel)
  pairs    pairs_g, pairs_spin _<case> (one line per density) and pairs_*_kF (against k_F r);
           with --densities <one value>: pairs_g_<case>_rho<density>; pairs_isospin with protons
  config   config_<case>_rho<density>: walker in the periodic box (neutrons blue, protons orange, arrows:
           spin directions; --images: with the neighbouring copies); --animate: trajectory_*.gif
           needs the configuration file of the run
  all      eos, star, energy and pairs, for all cases together and for each case

A case is written as in the file names: Ib, Ib+Ibs (with the NV3 force Ib*), Ib+Ibs_LS (also
spin-orbit correlations). Default: all cases in results/data/.

Usage (from ~/projects/nsmatter, venv active):
    python scripts/plot_results.py all
    python scripts/plot_results.py star --cases Ib Ib+Ibs
    python scripts/plot_results.py pairs --cases Ib+Ibs_LS --densities 0.16
    python scripts/plot_results.py config --cases Ib+Ibs --density 0.16 --images
Options: --format png or svg, --titles (none by default: the article has captions).
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from nsmatter import labels as lab  # noqa: E402
from nsmatter import panels  # noqa: E402
from nsmatter.outputs import ALL_DATA, FIGURES, record_case, run_name  # noqa: E402
from nsmatter.plotting import draw_walker  # noqa: E402
from nsmatter.results import configs, has_configs, load, select  # noqa: E402
from nsmatter.variants import PNM, make_variants  # noqa: E402

SIZE = (4.8, 3.8)  # in


def save(a, name, draw, size=SIZE):
    """Draw one plot on its own figure and save it."""
    fig, ax = plt.subplots(figsize=size)
    draw(ax)
    if not a.titles:
        ax.set_title("")
    write(a, fig, name)


def write(a, fig, name):
    """Save to results/figures/<name>.<format> and close."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.{a.format}"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def plot_eos(a, variants, colors, tag):
    """eos_energy, eos_pressure, eos_sound_speed (the last two only with a fit)."""
    save(a, f"eos_energy_{tag}", lambda ax: panels.energy(ax, variants, colors), (5.6, 4.6))
    if any(v.fit is not None for v in variants):
        save(a, f"eos_pressure_{tag}", lambda ax: panels.pressure(ax, variants, colors))
        save(a, f"eos_sound_speed_{tag}", lambda ax: panels.sound_speed(ax, variants, colors))


def plot_star(a, variants, colors, tag):
    """star_mass_radius, star_central_density, star_tidal."""
    if any(v.star is not None for v in variants):
        save(a, f"star_mass_radius_{tag}", lambda ax: panels.mass_radius(ax, variants, colors))
        save(a, f"star_central_density_{tag}", lambda ax: panels.mass_density(ax, variants, colors))
        save(a, f"star_tidal_{tag}", lambda ax: panels.tidal(ax, variants, colors))


def plot_energy(a, variants, colors, tag):
    """energy_terms, energy_groups (few cases only), energy_channels at the chosen densities."""
    save(a, f"energy_terms_{tag}", lambda ax: panels.terms(ax, variants, colors), (5.6, 4.6))
    if len(variants) <= 2:  # operator groups x cases: unreadable with more
        save(a, f"energy_groups_{tag}", lambda ax: panels.groups(ax, variants), (5.6, 4.6))

    def channels(ax):
        panels.channels(ax, variants, colors, rho)
        panels.legend(ax, 7)

    for rho in [a.density] if a.density else panels.channel_densities(variants):
        save(a, f"energy_channels_{tag}_rho{rho:.3f}", channels, (4.8, 5.2))


def plot_pairs(a, runs, case):
    """pairs_g and pairs_spin of one case, vs r and vs k_F r; pairs_isospin with protons."""
    recs = [r for r in case_runs(a, runs, case) if "structure" in r]
    if a.densities:
        recs = [r for r in recs if np.any(np.isclose(r["density"], a.densities))]
    if not recs:
        print(f"{case}: no records with pair observables for these settings")
        return
    tag = case + (f"_rho{recs[0]['density']:.3f}" if len(recs) == 1 else "")
    if tuple(a.populations) != PNM:
        tag += "_" + "".join(map(str, a.populations))
    save(a, f"pairs_g_{tag}", lambda ax: panels.pair_distribution(ax, recs))
    save(a, f"pairs_g_kF_{tag}", lambda ax: panels.pair_distribution(ax, recs, scaled=True))
    save(a, f"pairs_spin_{tag}", lambda ax: panels.spin_correlation(ax, recs))
    save(a, f"pairs_spin_kF_{tag}", lambda ax: panels.spin_correlation(ax, recs, scaled=True))
    if sum(a.populations[:2]) and sum(a.populations[2:]):
        save(a, f"pairs_isospin_{tag}", lambda ax: panels.isospin_correlation(ax, recs))


def case_runs(a, runs, case, density=None):
    """Latest run of a case at each density."""
    return [r for r in select(runs, populations=a.populations, density=density, three_body="any", wavefunction_kind="any")
            if record_case(r) == case]


def plot_config(a, runs, case):
    """Snapshot of one walker (or GIF with --animate), from --npz or the latest matching run."""
    density = a.density or 0.16
    if a.npz:
        data = np.load(a.npz)
        title = name = pathlib.Path(a.npz).stem
    else:
        recs = [r for r in case_runs(a, runs, case, density) if has_configs(r)]
        if not recs:
            print(f"{case}, density {density}: no saved configurations")
            return
        data = configs(recs[-1])
        name = run_name(case, density, a.populations)
        title = f"{case}, {lab.rho(density)} {lab.DENSITY_UNIT}, $N$ = {len(data['t'])}"
    name += f"_w{a.walker}"
    L, t = float(data["L"]), np.asarray(data["t"])

    if not a.animate:
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(projection="3d")
        draw_walker(ax, data["r"][a.walker], data["spin"][a.walker], t, L, images=a.images, spins=not a.no_spins)
        if a.titles:
            ax.set_title(f"{title}\nwalker {a.walker}", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
        write(a, fig, f"config_{name}" + ("_images" if a.images else ""))
        return

    traj_r, traj_s = data["traj_r"][:, a.walker], data["traj_spin"][:, a.walker]  # (frames, N, 3)
    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(projection="3d")

    def frame(n):
        ax.clear()
        draw_walker(ax, traj_r[n], traj_s[n], t, L, images=a.images, spins=not a.no_spins)
        ax.view_init(elev=20, azim=30 + 2 * n)
        ax.set_title(f"{title}\nwalker {a.walker}, measurement {n + 1}/{len(traj_r)}", fontsize=10)

    anim = FuncAnimation(fig, frame, frames=len(traj_r))
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"trajectory_{name}{'_images' if a.images else ''}.gif"
    anim.save(path, writer=PillowWriter(fps=a.fps))
    print(f"saved {path}")


def main():
    """Parse, pick the cases, dispatch to the plot_* of the mode."""
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("eos", "star", "energy", "pairs", "config", "all"))
    p.add_argument("--results", default=ALL_DATA)
    p.add_argument("--cases", nargs="+", default=None, help="e.g. Ib Ib+Ibs Ib+Ibs_LS; default all")
    p.add_argument("--density", type=float, default=None,
                   help="energy: density of the channel plot (default: lowest, ~rho0, highest); config: default 0.16")
    p.add_argument("--densities", nargs="+", type=float, default=None, help="pairs: only these")
    p.add_argument("--populations", nargs=4, type=int, default=list(PNM), metavar=("NU", "ND", "PU", "PD"),
                   help="pairs, config: other than neutron matter")
    p.add_argument("--bootstrap", type=int, default=20, help="star: samples of the statistical band")
    p.add_argument("--fs-correct", action="store_true", help="fit the finite-size corrected energies")
    p.add_argument("--npz", default=None, help="config: a configuration file directly")
    p.add_argument("--walker", type=int, default=0, help="config: walker index (--animate: one of the tracked ones)")
    p.add_argument("--images", action="store_true", help="config: draw the 26 neighbouring periodic copies")
    p.add_argument("--no-spins", action="store_true")
    p.add_argument("--animate", action="store_true", help="config: GIF of the walker's trajectory")
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--titles", action="store_true", help="keep the titles of the plots")
    p.add_argument("--format", default="pdf", choices=("pdf", "png", "svg"))
    a = p.parse_args()

    if a.mode == "config" and a.npz:
        plot_config(a, [], None)
        return
    runs = load(a.results)
    cases = a.cases or sorted({record_case(r) for r in runs if r["populations"] == a.populations})
    if a.mode in ("eos", "star", "energy", "all"):
        n_boot = a.bootstrap if a.mode in ("star", "all") else 0
        variants = make_variants(runs, a.cases, a.fs_correct, n_boot)
        colors = [v.color for v in variants]
        together = [(variants, colors, "_vs_".join(a.cases) if a.cases else "all")]
        if a.mode == "all" and len(variants) > 1:
            together += [([v], [c], v.case) for v, c in zip(variants, colors)]
        for mode, plot in (("eos", plot_eos), ("star", plot_star), ("energy", plot_energy)):
            if a.mode in (mode, "all"):
                for group in together:
                    plot(a, *group)
    for case in cases:
        if a.mode in ("pairs", "all"):
            plot_pairs(a, runs, case)
        if a.mode == "config":
            plot_config(a, runs, case)


if __name__ == "__main__":
    main()
