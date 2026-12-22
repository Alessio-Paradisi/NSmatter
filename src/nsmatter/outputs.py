"""Where the scripts save their outputs, and how the files are named.

    results/data/<case>.jsonl          run records, one JSON line per run
    results/configs/<run>.npz          walker configurations and measurement series of each run
    results/logs/<run>.log             terminal output of each run of a scan
    results/reports/                   report.pdf (physics), quality.pdf (checks)
    results/figures/                   single plots, one per PDF
    results/summary/                   numbers as text (JSON, CSV)
    results/checks/                    convergence tests
    results/archive/                   earlier outputs that cannot be remade

A "case" is a potential and a trial wavefunction: "Ib" (NV2-Ib), "Ib+Ibs" (with the
three-nucleon force Ib*; "s" stands for the star), "Ib+Ibs_LS" (also spin-orbit correlations).
"""

import pathlib
import subprocess

RESULTS = pathlib.Path("results")
DATA = RESULTS / "data"
REPORTS = RESULTS / "reports"
FIGURES = RESULTS / "figures"
SUMMARY = RESULTS / "summary"
CHECKS = RESULTS / "checks"
ALL_DATA = str(DATA / "*.jsonl")  # default --results of the analysis scripts


def case_name(model, three_body=None, wavefunction="basic"):
    """File-name form of a case: ("Ib", "Ib*", "LS") -> "Ib+Ibs_LS"."""
    return (model + (f"+{three_body.replace('*', 's')}" if three_body else "")
            + ("_LS" if wavefunction == "LS" else ""))


def record_case(record):
    """The case of a run record."""
    return case_name(record["model"], record.get("three_body"), record.get("wavefunction", "basic"))


def run_name(case, density, populations):
    """Common part of the names of one run's files: "Ib+Ibs_rho0.160_7700"."""
    return f"{case}_rho{density:.3f}_{''.join(map(str, populations))}"


def data_file(case, remeasured=False):
    """Default results file of a case (re-measured runs are kept apart from the original ones)."""
    return (DATA / "remeasured" if remeasured else DATA) / f"{case}.jsonl"


def results_root(data_path):
    """The folder that holds configs/ and logs/ for a results file.

    results/data/Ib.jsonl and results/data/remeasured/Ib.jsonl -> results; for a file
    outside a data/ or checks/ folder, its own folder.
    """
    parent = pathlib.Path(data_path).parent
    for p in (parent, *parent.parents):
        if p.name in ("data", "checks"):
            return p.parent
    return parent


def code_version():
    """Short git commit of the code, or None outside a repository."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=pathlib.Path(__file__).parent,
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
