"""File names, folders and the stored results: names round-trip, no run is lost or doubled, parameters restore."""

import json
import pathlib

import jax.numpy as jnp
import numpy as np
import pytest

from nsmatter import labels
from nsmatter.outputs import case_name, record_case, results_root, run_name
from nsmatter.potentials.nv2_vmc import GROUPS
from nsmatter.results import configs, has_configs, load, select
from nsmatter.system import System
from nsmatter.wavefunctions.correlations import make_correlated

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def test_names():
    assert case_name("Ib") == "Ib"
    assert case_name("Ib", "Ib*") == "Ib+Ibs"
    assert case_name("Ib", "Ib*", "LS") == "Ib+Ibs_LS"
    assert run_name("Ib+Ibs", 0.16, (7, 7, 0, 0)) == "Ib+Ibs_rho0.160_7700"


def test_results_root():
    for path in ("results/data/Ib.jsonl", "results/data/remeasured/Ib.jsonl", "results/checks/x.jsonl"):
        assert results_root(path) == pathlib.Path("results")
    assert results_root("other/runs.jsonl") == pathlib.Path("other")


def test_configs_found_from_the_results_folder(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "configs").mkdir()
    np.savez(tmp_path / "configs" / "a.npz", r=np.ones(3))
    rec = {"configs": "results/configs/a.npz", "_file": str(tmp_path / "data" / "Ib.jsonl")}
    assert has_configs(rec) and configs(rec)["r"].sum() == 3
    assert not has_configs({**rec, "configs": "results/configs/b.npz"})
    assert not has_configs({"_file": rec["_file"]})


def test_every_channel_has_a_label():
    assert {c for g in GROUPS.values() for c in g} <= set(labels.CHANNELS)


@pytest.mark.skipif(not (RESULTS / "data").exists(), reason="no stored results")
def test_stored_data_files_hold_one_case_each():
    for path in (RESULTS / "data").glob("*.jsonl"):
        recs = load(path)
        assert {record_case(r) for r in recs} == {path.stem}
        # one record per point: superseded runs are in the archive
        assert len(select(recs, three_body="any", static_only=None, wavefunction_kind="any")) == len(recs)


@pytest.mark.parametrize("spin_orbit", [False, True])
def test_parameters_survive_the_record(spin_orbit):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_nv2", RESULTS.parent / "scripts" / "run_nv2.py")
    run_nv2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_nv2)
    params, _ = make_correlated(System(7, 7, 0, 0, 0.16), spin_orbit=spin_orbit)
    rng = np.random.default_rng(0)
    params = {k: jnp.asarray(rng.standard_normal(v.shape)) for k, v in params.items()}
    stored = json.loads(json.dumps({k: np.asarray(v).tolist() for k, v in params.items()}))
    back = run_nv2.restore_params(params, stored)
    assert all(np.array_equal(back[k], params[k]) for k in params)
    with pytest.raises(ValueError):
        run_nv2.restore_params(params, {**stored, "jastrow": stored["corr"]})
