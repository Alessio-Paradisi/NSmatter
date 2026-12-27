# NSmatter

Variational Monte Carlo (VMC) for neutron matter with the local chiral Norfolk potentials
NV2 and NV3. This is the code of the paper *Variational Monte Carlo for Nuclear Matter with
Local Chiral Interactions*; the method is described there in detail, and this file only
summarizes it and explains how to run the code.

The aim is the equation of state (EOS) of the matter inside neutron stars, here the energy
per particle as a function of the density at zero temperature, and the structure of the
stars that follows from it: mass–radius relation, tidal deformability, pressure. The
interaction is the Norfolk family of local potentials derived from chiral effective field
theory with Δ(1232) intermediate states, in its four models Ia, Ib, IIa, IIb, with the
three-nucleon force of the starred models (Ia\*, …, IIb\*). Comparing the four models gives
an estimate of how much the results depend on the details of the interaction.

The production runs are pure neutron matter (PNM). The code keeps the four populations
n↑, n↓, p↑, p↓ as separate inputs, so it also runs matter with protons and spin-polarized
matter, but the three-body force is implemented for PNM only.

---

## Method in short

Section numbers refer to the paper.

**Hamiltonian (Sec. II).** Non-relativistic nucleons with two- and three-body forces,

```
H = -ħ²/2m Σ_i ∇_i²  +  Σ_{i<j} v_ij  +  Σ_{i<j<k} V_ijk,      ħ²/2m = 20.7355 MeV fm²
```

v_ij = Σ_p v^p(r_ij) O^p_ij with the sixteen operators of NV2: static spin-isospin
operators, the momentum-dependent L·S, L², (L·S)² and their variants, and the
charge-dependent terms. Only the strong part is kept. In PNM τ_i·τ_j = 1 and the sixteen
operators reduce to seven: 1, σ_i·σ_j, S_ij, L·S, (L·S)², L², L² σ_i·σ_j. The radial
functions are computed once from the published formulas and constants and interpolated
with cubic splines during the run.

| Model | R_L (fm) | R_S (fm) | E_lab (MeV) | c_D | c_E |
|---|---|---|---|---|---|
| Ia  | 1.2 | 0.8 | 125 | −0.635 | −0.090 |
| Ib  | 1.0 | 0.7 | 125 | −4.71  | 0.55   |
| IIa | 1.2 | 0.8 | 200 | −0.61  | −0.35  |
| IIb | 1.0 | 0.7 | 200 | −5.25  | 0.05   |

NV3 has two-pion exchange (c₁, c₃, Δ), a one-pion exchange with a contact (c_D) and a
three-nucleon contact (c_E). In PNM every term acts on the spins of only two of the three
neutrons, so it is evaluated with the same machinery as the two-body force (App. D).
Only the starred models are used: with the first-generation c_D, c_E PNM collapses.

**Trial wavefunction (Sec. IV).**

```
Ψ_T(X) = exp[J(X)] [1 + Σ_{i<j} U_ij] Φ(X),      U_ij = u_1(r_ij) + u_2(r_ij) σ_i·σ_j + u_3(r_ij) S_ij
```

Φ is the Slater determinant of plane waves in the box, with closed shells (7 neutrons per
spin, N = 14, in the runs), J = Σ u(r_ij) a central Jastrow factor, and U_ij the operator
correlations. With `--spin-orbit-corr` a term u_4(r_ij) L·S is added. All the radial
functions are expanded on

```
u(r) = (1 − x²)³ Σ_{ν<n} a_ν x^{2ν},   x = r / r_c,   r_c = L/2
```

with an extra x² for the tensor function. The coefficients a_ν are the variational
parameters. The code stores the general form valid also with protons (two Jastrow channels,
nn/pp and np, and the operators with τ_i·τ_j), 21 parameters with n = 3, or 27 with the
spin-orbit correlation; in PNM it reduces to the 12 (15) of the paper.

The spin of each particle is a coordinate, a continuous spinor ξ ∈ ℂ², sampled together
with the positions. The tensor and spin-orbit correlations change the spins of a pair, so
Ψ_T has components with different numbers of spins up, which the sampling must reach.

**Sampling and local energy (Secs. III, V).** Configurations X = {r_i, ξ_i} are sampled
from |Ψ_T|² with Metropolis: a Gaussian move of all the positions and a random SU(2)
rotation of all the spinors, each with its own acceptance test, step sizes tuned to about
50% during thermalization only. The energy is the average of the local energy
E_L = (HΨ_T)/Ψ_T over the walkers and the measurements.

- Kinetic energy: ∇² ln Ψ_T + (∇ ln Ψ_T)², by automatic differentiation.
- Static operators: a 4×4 matrix in the spin space of the pair, contracted with the ratios
  Ψ_T(X′)/Ψ_T(X) at the four intermediate configurations X′ of the pair. The ratios are
  computed once per pair and reused for every channel.
- L·S, L², (L·S)²: the spin part as above, the orbital part from the first and second
  derivatives of ln Ψ_T in the relative coordinate of the pair, at each intermediate
  configuration (App. C).
- The intermediate configurations change only two columns of the Slater matrix, so every
  ratio is a 2×2 determinant (rank-2 update, App. A): O(N²) per pair instead of O(N³).

Every channel of the potential is stored separately, so the energy can be decomposed.

**Optimization (Sec. VI).** Stochastic reconfiguration, p → p − η (S + ε 1)⁻¹ g, with g the
energy gradient and S the metric from the log-derivatives O_k = ∂ ln Ψ_T/∂p_k. η is in
MeV⁻¹ because E_L is the energy of the whole box. After the optimization the parameters
are frozen and a separate measurement phase gives the reported energy.

**Errors (Sec. III C).** Blocking analysis (Flyvbjerg–Petersen). The quoted error is the
largest σ_b among the levels with at least 32 blocks; τ_int is estimated alongside, with
Sokal's window.

**Box (Sec. VII).** Cubic box of side L = (N/ρ)^{1/3} with periodic boundary conditions.
Positions are wrapped into the box and pairs use the minimum image; the potential is summed
over the periodic images of the partner up to a tail below 10⁻¹⁰ MeV. `--fs-correct` in the
analysis scripts adds the difference between the free-gas energy in the box and in the
thermodynamic limit.

---

## From the EOS to neutron stars

This part is not yet in the paper; the code is in `eos.py`, `tov.py` and `variants.py`.

- E/N(ρ) of PNM is fitted to a u^α + b u^β, u = ρ/ρ₀. From the fit: P = ρ² dE/dρ,
  ε = ρ(m + E/N), c_s² = dP/dε. Where the fit becomes acausal, c_s² = 1 is used.
- TOV and the l = 2 tidal perturbation give M(R), M_max, R₁.₄ and Λ(M).
- Below 0.08 fm⁻³ the core is replaced by the SLy crust (Haensel–Potekhin analytic form);
  `--no-crust` switches it off.
- The statistical errors go to the star by a parametric bootstrap of the fit.
- `report.py` lists the uncertainties separately: statistical, EOS fit form (against
  a u^{2/3} + b u + c u²), crust, many-body method (published AFDMC fit minus ours, through
  the same TOV code) and interaction (half the spread of the models).
- `neutron_star.py --beta` adds β-equilibrium with protons, electrons and muons, which needs
  symmetric-matter energies, from VMC runs with protons or from a table (`--snm-file`).

The chiral models are fitted up to 125 or 200 MeV: above about 2ρ₀ the results are an
extrapolation of the interaction.

---

## Installation and usage

The project uses [uv](https://docs.astral.sh/uv/), Python 3.12, JAX in double precision.

```bash
git clone https://github.com/Alessio-Paradisi/NSmatter.git
cd NSmatter
uv sync                  # environment from uv.lock
uv run pytest -q         # all the tests
```

JAX runs on the CPU by default (`JAX_PLATFORMS=cpu`, set in `nsmatter/__init__.py`): on
workstation GPUs double precision is slow and complex128 products can fail. Set
`JAX_PLATFORMS=cuda` to try a data-centre GPU. The walkers are spread over all CPU cores, so
their number must be a multiple of the number of cores.

```bash
# one point: PNM, 14 neutrons, NV2-Ib, then with NV3-Ib*
uv run python scripts/run_nv2.py --model Ib --density 0.16 --walkers 132 --iterations 60 --measurements 40
uv run python scripts/run_nv2.py --model Ib --three-body "Ib*" --density 0.16 --walkers 132

# a density scan, one process per point; finished points are skipped on restart
uv run python scripts/eos_scan.py --models Ib --densities 0.04 0.08 0.12 0.16 0.20 0.24 \
    -- --walkers 132 --iterations 60 --measurements 40

# new configurations for stored runs, without optimizing again
uv run python scripts/eos_scan.py --models Ib --densities 0.08 0.16 -- --three-body "Ib*" --remeasure

# reports, single plots, neutron stars
uv run python scripts/report.py                     # report.pdf and quality.pdf
uv run python scripts/report.py --only checks
uv run python scripts/plot_results.py all
uv run python scripts/plot_results.py config --cases Ib+Ibs --density 0.16 --animate
uv run python scripts/neutron_star.py --models Ib --three-body "Ib*"
```

**Cost.** One local energy costs O(N⁴): every pair needs a rank-2 update of an N×N matrix.
A PNM point with 14 neutrons and the settings above takes about 40 minutes on a 12-core
workstation. Beyond about 20 neutrons use `--pair-chunk 16` to fit in memory (same results).

---

## Outputs

```
results/
├── data/        <case>.jsonl: one JSON record per run (E/N, decomposition, pair observables,
│                <S²>, settings, optimized parameters, optimization history, code version);
│                data/remeasured/ for --remeasure runs
├── configs/     <run>.npz: walkers, trajectories, the series of every measured quantity
├── logs/        <run>_<date>.log: terminal output of the runs of a scan
├── reports/     report.pdf (physics), quality.pdf (checks of every run)
├── figures/     single plots, one per file, and animations
├── summary/     runs.csv, report_errors.json, neutron_star_<case>.json
├── checks/      convergence tests
└── archive/     older outputs that cannot be remade (see its README)
```

A *case* is an interaction and a trial wavefunction: `Ib` (NV2-Ib), `Ib+Ibs` (with NV3-Ib\*,
"s" for the star), `Ib+Ibs_LS` (also spin-orbit correlations). The files of one run add the
density and the populations, `Ib+Ibs_LS_rho0.160_7700`; logs also the date. `--cases` in the
scripts uses the same names. Plots are named by content and case, e.g. `eos_energy_Ib+Ibs.pdf`,
`pairs_spin_kF_Ib.pdf`, `energy_channels_Ib_rho0.160.pdf`; `_all` holds every case.

Commit `data/`, `configs/` and `logs/` after a run: reports and plots are remade from them, not
the other way round. `report.py` needs only `data/`. `quality.pdf` also needs the
configurations; when some are missing it is written as `quality_partial.pdf`.

Symbols and units in the plots come from `src/nsmatter/labels.py`, as in the paper.

---

## Repository layout

```
src/nsmatter/
  constants.py, system.py, geometry.py, spin.py     constants, populations and box, spinors
  wavefunctions/   slater.py, jastrow.py, correlations.py (operator correlations, rank-2 moves)
  hamiltonian/     kinetic.py, radial.py, central.py, pair_operators.py (static operators),
                   momentum.py (L·S, L², (L·S)²), three_body.py (PNM),
                   exchange.py (older σ·σ, τ·τ by exchange, kept as a cross-check)
  potentials/      nv2.py (radial functions, LECs), nv2_vmc.py (tables, potential term),
                   nv3.py, two_body.py (deuteron, ¹S₀ scattering length)
  local_energy.py, observables.py, sampler.py, optimize.py, stats.py
  eos.py, tov.py                                    fits, thermodynamics, crust, TOV
  outputs.py, results.py, variants.py               file names, loading runs, cases with fits and stars
  panels.py, labels.py, plotting.py, benchmarks.py  plots, notation, configurations, published results
scripts/
  run_nv2.py        one VMC run: optimization and measurement
  eos_scan.py       density scans, restartable
  report.py         report.pdf and quality.pdf
  plot_results.py   single plots for the article, animations
  neutron_star.py   EOS fit and stars, β-equilibrium, comparisons
tests/              23 files, each against exact or independent references
```

The tests check every component against an exact result, since a bug in VMC usually gives a
smooth, plausible and wrong energy: the free gas as an exact eigenstate, operators against
explicit Pauli matrices and the full 2^N spin space, rank-2 updates against full evaluations,
NV2 against the deuteron and the ¹S₀ scattering length, NV3 against explicit three-body
matrices for 8 neutrons, TOV against the Schwarzschild interior solution, and so on.

---

## Units and conventions

- MeV, fm, fm⁻³; ħc = 197.3269804 MeV fm, ħ²/2m = 20.7355 MeV fm² (average nucleon mass).
- Spin label +1 up, −1 down; isospin +1 proton, −1 neutron; particles in the order n↑, n↓, p↑, p↓.
- Pair spin states |a b⟩ have index 2·idx(a) + idx(b), with idx(↑) = 0, idx(↓) = 1.
- Energies are printed per particle; inside the code E_L is the energy of the whole box.

---

## Main references

- M. Piarulli *et al.*, Phys. Rev. C **91**, 024003 (2015); Phys. Rev. C **94**, 054007 (2016);
  Phys. Rev. Lett. **120**, 052503 (2018). A. Baroni *et al.*, Phys. Rev. C **98**, 044003 (2018).
- A. Lovato *et al.*, Phys. Rev. C **105**, 055808 (2022); M. Piarulli *et al.*, Phys. Rev. C
  **101**, 045801 (2020).
- J. Carlson *et al.*, Rev. Mod. Phys. **87**, 1067 (2015); F. Becca, S. Sorella, *Quantum Monte
  Carlo Approaches for Correlated Systems* (CUP, 2017).
- H. Flyvbjerg, H. G. Petersen, J. Chem. Phys. **91**, 461 (1989); S. Sorella, Phys. Rev. Lett.
  **80**, 4558 (1998).
- P. Haensel, A. Y. Potekhin, Astron. Astrophys. **428**, 191 (2004); T. Hinderer, Astrophys. J.
  **677**, 1216 (2008).

The full list is in the paper.
