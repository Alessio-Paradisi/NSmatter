"""Run run_nv2.py on a grid of models x densities (the EOS scan).

Each point runs in its own process (clean memory, one crash does not stop the
scan) and appends to the results file of its case, results/data/<case>.jsonl (e.g.
Ib+Ibs.jsonl); its terminal output goes to results/logs/, its configurations to
results/configs/. Points already in the results file are skipped, so an
interrupted scan can be restarted with the same command.
Options not listed below are passed on to run_nv2.py unchanged.

Usage (from ~/projects/nsmatter, venv active):
    python scripts/eos_scan.py --models Ib IIb --densities 0.04 0.08 0.12 0.16 0.20 0.24 \\
        -- --walkers 132 --iterations 100
    # with the NV3 three-nucleon force (neutron matter):
    python scripts/eos_scan.py --models Ib -- --three-body Ib* --walkers 132 --iterations 60
    # symmetric nuclear matter (28 nucleons):
    python scripts/eos_scan.py --models Ib --populations 7 7 7 7 --densities 0.12 0.16 0.20
    # new configurations for existing runs, without optimizing again (see run_nv2.py --remeasure):
    python scripts/eos_scan.py --models Ib --densities 0.04 0.08 0.16 -- --three-body Ib* --remeasure
"""

import argparse
import datetime
import json
import pathlib
import subprocess
import sys
import time

from nsmatter.outputs import case_name, data_file, results_root, run_name

HERE = pathlib.Path(__file__).resolve().parent


def done_points(path):
    """(model, density, populations, three_body, wavefunction) already in the results file (full Hamiltonian only)."""
    points = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("static_only"):
                    points.add((rec["model"], round(rec["density"], 6), tuple(rec["populations"]),
                                rec.get("three_body"), rec.get("wavefunction", "basic")))
    return points


def main():
    """Skip the points already in the results file, run the rest one subprocess each."""
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["Ia", "Ib", "IIa", "IIb"])
    p.add_argument("--densities", nargs="+", type=float, default=[0.04, 0.08, 0.12, 0.16, 0.20, 0.24])
    p.add_argument("--populations", nargs=4, type=int, default=[7, 7, 0, 0], metavar=("NU", "ND", "PU", "PD"))
    p.add_argument("--out", default=None, help="one results file for everything; default results/data/<case>.jsonl")
    a, extra = p.parse_known_args()
    extra = [x for x in extra if x != "--"]
    three_body = extra[extra.index("--three-body") + 1] if "--three-body" in extra else None
    wf = "LS" if "--spin-orbit-corr" in extra else "basic"

    pops = tuple(a.populations)
    nu, nd, pu, pd = pops

    def out_file(model):
        return pathlib.Path(a.out) if a.out else data_file(case_name(model, three_body, wf), "--remeasure" in extra)

    todo = [(m, d) for m in a.models for d in a.densities
            if (m, round(d, 6), pops, three_body, wf) not in done_points(out_file(m))]
    print(f"{len(todo)} points to run (populations {pops}); extra options: {' '.join(extra) or '-'}")
    for k, (model, rho) in enumerate(todo):
        out = out_file(model)
        logs = results_root(out) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")  # a repeated run keeps the older log
        log = logs / f"{run_name(case_name(model, three_body, wf), rho, pops)}_{stamp}.log"
        cmd = [sys.executable, str(HERE / "run_nv2.py"), "--model", model, "--density", str(rho),
               "--n-up", str(nu), "--n-down", str(nd), "--p-up", str(pu), "--p-down", str(pd),
               "--out", str(out), *extra]
        t0 = time.time()
        print(f"[{k + 1}/{len(todo)}] NV2-{model} rho = {rho} ... ", end="", flush=True)
        with log.open("w") as f:
            status = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        last = log.read_text().strip().splitlines()
        result = next((x for x in reversed(last) if x.startswith("E/N (variational)")), "no result")
        print(f"{'ok' if status == 0 else 'FAILED'} ({(time.time() - t0) / 60:.1f} min)  {result}")
    print("scan finished")


if __name__ == "__main__":
    main()
