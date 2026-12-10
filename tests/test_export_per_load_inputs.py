"""File > Export > Script with its inputs when the same dataset name is loaded twice (a baseline file, then a scenario
file into the same name): each load step reads its own bundled copy of the data it read, every copy is in the script's
SHA-256 check, the sender's files are not read, and a changed copy stops the script before it writes anything."""

import ast
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import AdjustRound, FitEquation, MakeRound, SaveRound, Session
from pymetrix.commands.builtin import Forecast, LoadData
from pymetrix.commands.script_export import export_script, script_inputs
from pymetrix.script_inputs import InputFileChanged, file_sha256

pytest.importorskip("pyarrow")


def _frame(scenario=False, revise=0.0):
    idx = pd.period_range("2015Q1", "2025Q4", freq="Q")
    rng = np.random.default_rng(2611)
    cost = rng.normal(size=len(idx))
    gdp = 0.3 + 0.8 * cost + rng.normal(scale=0.2, size=len(idx))
    gdp[-4:] = np.nan
    if scenario:
        cost[-4] += 0.5
    gdp[5] += revise
    return pd.DataFrame({"gdp": gdp, "cost": cost}, index=idx)


def _write(path, frame):
    from pymetrix.io.parquet import write_parquet

    write_parquet(Dataset.from_frame(frame), str(path))


def _workflow(folder: Path) -> Session:
    base, scen = folder / "baseline.parquet", folder / "scenario.parquet"
    _write(base, _frame())
    _write(scen, _frame(scenario=True))
    s = Session()
    s.run(LoadData(str(base), name="data"))
    s.run(FitEquation("gdp ~ cost", data="data", start="2015Q1", end="2024Q4", name="ols"))
    s.run(Forecast("ols", "2025Q1", "2025Q4", data="data", dynamic=True, coefficients=False, name="live_baseline"))
    s.run(MakeRound("live_baseline", "Baseline", data="data", as_name="gdp", made="2026-03-05", name="baseline"))
    s.run(SaveRound("baseline", folder="rounds"))
    s.run(LoadData(str(scen), name="data"))  # the same name: the fit above used the baseline data
    s.run(Forecast("ols", "2025Q1", "2025Q4", data="data", dynamic=True, coefficients=False, name="live_scenario"))
    s.run(MakeRound("live_scenario", "Signed off", data="data", as_name="gdp", made="2026-03-20", name="signed"))
    s.run(AdjustRound("signed", "gdp", "2025Q1=-0.25", "Committee override"))
    s.run(SaveRound("signed", folder="rounds"))
    return s


def _manifest(script: Path) -> dict[str, str]:
    tree = ast.parse(script.read_text(encoding="utf-8"))
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "check_inputs")
    return ast.literal_eval(call.args[0])


def _reads(script: Path) -> list[str]:
    tree = ast.parse(script.read_text(encoding="utf-8"))
    return [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "read" and getattr(n.func.value, "id", "") == "Dataset"]


@pytest.fixture
def exported(tmp_path, monkeypatch):
    sender = tmp_path / "sender"
    sender.mkdir()
    monkeypatch.chdir(sender)
    s = _workflow(sender)
    script = export_script(s, tmp_path / "bundle")
    return s, sender, script


def test_each_load_reads_its_own_bundled_copy(exported):
    s, sender, script = exported
    reads, manifest = _reads(script), _manifest(script)
    assert reads == ["inputs/data/data-1.parquet", "inputs/data/data-2.parquet"]
    assert set(reads) <= set(manifest)
    for rel in reads:
        assert manifest[rel] == file_sha256(script.parent / rel)
    literals = [n.value for n in ast.walk(ast.parse(script.read_text(encoding="utf-8")))
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [v for v in literals if str(sender) in v]  # the sender's paths are named only in comments
    loads = [r for r in s.history if isinstance(r.command, LoadData)]
    for rel, r in zip(reads, loads):  # each copy is the data its step read
        pd.testing.assert_frame_equal(Dataset.read(str(script.parent / rel)).frame, r.loaded.frame)


def test_the_plain_script_checks_each_load_at_its_own_file(exported):
    s, sender, _ = exported
    inputs = script_inputs(s)
    for name in ("baseline.parquet", "scenario.parquet"):
        assert inputs[str(sender / name)][0] == file_sha256(sender / name)


def test_the_bundle_ignores_the_senders_files(exported, tmp_path):
    s, sender, script = exported
    wanted = s["signed"].paths["gdp"].to_numpy()
    _write(sender / "baseline.parquet", _frame(revise=9.0))  # a revised first file where it was
    (sender / "scenario.parquet").unlink()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    code = ("import json, runpy, sys; ns = runpy.run_path(sys.argv[1], run_name='__main__'); "
            "print(json.dumps(ns['signed'].paths['gdp'].tolist()))")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop("PYMETRIX_SKIP_INPUT_CHECK", None)
    run = subprocess.run([sys.executable, "-c", code, str(script)], cwd=elsewhere, env=env, capture_output=True, check=False,
                         text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    np.testing.assert_allclose(json.loads(run.stdout.strip().splitlines()[-1]), wanted, atol=1e-12)
    assert (script.parent / "rounds").is_dir() and not (elsewhere / "rounds").exists()


@pytest.mark.parametrize("which", ["data-1", "data-2"])
def test_a_changed_bundled_input_stops_before_anything_is_written(exported, which, monkeypatch):
    _, _, script = exported
    _write(script.parent / "inputs" / "data" / f"{which}.parquet", _frame(scenario=which == "data-2", revise=9.0))
    monkeypatch.setenv("PYMETRIX_SKIP_INPUT_CHECK", "")
    monkeypatch.chdir(script.parent)
    with pytest.raises(InputFileChanged, match=f"inputs/data/{which}.parquet has changed"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (script.parent / "rounds").exists()


def test_csv_loads_into_one_name_are_bundled_by_version(tmp_path, monkeypatch):
    """Any file a load reads (CSV here): different data under one name gets its own copy; the same data shares one."""
    monkeypatch.chdir(tmp_path)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    quarters = ["2020Q1", "2020Q2", "2020Q3"]
    pd.DataFrame({"time": quarters, "x": [1.0, 2.0, 3.0]}).to_csv(a, index=False)
    pd.DataFrame({"time": quarters, "x": [1.0, 2.0, 4.0]}).to_csv(b, index=False)
    s = Session()
    for path, name in ((a, "d"), (b, "d"), (a, "e")):
        s.run(LoadData(str(path), time="time", freq="Q", name=name))
    script = export_script(s, tmp_path / "bundle")
    reads, manifest = _reads(script), _manifest(script)
    assert reads[:2] == ["inputs/data/d-1.parquet", "inputs/data/d-2.parquet"]
    # e read a.csv again: it shares d-1's copy when the data (with its metadata: the time read) is the same
    from pymetrix.commands.project import _parquet_bytes

    same = _parquet_bytes(s.history[0].loaded) == _parquet_bytes(s.history[2].loaded)
    assert reads[2] == ("inputs/data/d-1.parquet" if same else "inputs/data/e.parquet")
    assert set(manifest) == set(reads)
    monkeypatch.chdir(tmp_path / "bundle")
    a.unlink()
    b.unlink()
    ns = runpy.run_path(str(script), run_name="__main__")
    assert ns["d"].frame["x"].tolist() == [1.0, 2.0, 4.0] and ns["e"].frame["x"].tolist() == [1.0, 2.0, 3.0]


def test_a_reopened_project_exports_the_snapshots_it_keeps(exported, tmp_path):
    """The per-load data a project keeps (data/loads/...) is what its export bundles, with the sender's files gone."""
    import warnings

    from pymetrix.commands import load_project, save_project

    s, sender, script = exported
    project = save_project(s, tmp_path / "round.pymx")
    for name in ("baseline.parquet", "scenario.parquet"):
        (sender / name).unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        opened = load_project(project)
    again = export_script(opened, tmp_path / "again")
    assert _reads(again) == _reads(script)
    assert _manifest(again) == _manifest(script)
