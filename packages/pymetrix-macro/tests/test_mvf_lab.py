"""The multivariate filter's teaching lab (docs/design/multivariate-filter.md, section 11): an exercise pack the plugin
ships (``pymetrix_macro.exercises``, entry-point group ``pymetrix.exercises``). It loads without problems, every
exercise's steps complete it and pass its checks (as ``pymetrix-exercises check`` runs them), the dialogs and fields its
steps name are the app's, and its data are the simulation the script makes."""

from __future__ import annotations

import re
import tomllib
import warnings
from pathlib import Path

import pandas as pd
import pytest
from pymetrix_macro.exercises import mvf_lab

from pymetrix.exercises import load_pack
from pymetrix.exercises.cli import run_exercise

PLUGIN = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pack():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no CaseStudy-style warnings either: the pack is clean
        return load_pack(Path(str(mvf_lab())))


def test_the_pack_loads_and_the_plugin_ships_it(pack):
    assert pack.name == "mvf-lab" and pack.compatible and len(pack.exercises) == 5
    assert [ex.id for ex in pack.exercises] == ["01-hp-end-point", "02-mvf-reduced-to-hp", "03-variance-ratio",
                                                "04-real-time-revisions", "05-cyclically-adjusted-balance"]
    entry = tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))["project"]["entry-points"]
    assert entry["pymetrix.exercises"] == {"mvf-lab": "pymetrix_macro.exercises:mvf_lab"}
    assert sum(len(ex.checks) for ex in pack.exercises) == 20


@pytest.mark.parametrize("number", [1, 2, 3, 4, 5])
def test_each_exercise_completes_and_passes_its_checks(pack, number):
    ex = pack.exercise(number)
    _session, results, error = run_exercise(ex)
    assert not error, error
    failed = [f"{r.id}: {r.detail}" for r in results if not r.passed]
    assert results and not failed, failed


def test_the_steps_name_the_apps_dialogs_and_fields(pack):
    """Each "Choose <menu path>…, with <Field>: ..." names a dialog's menu path as the app shows it, and its fields."""
    import pymetrix_macro  # noqa: F401 - its dialogs

    from pymetrix.commands import COMMANDS
    from pymetrix.forms import form_spec
    from pymetrix.help import menu_path

    paths = {menu_path(i.cls): i.cls for i in list(COMMANDS.values())}
    named = 0
    for ex in pack.exercises:
        for step in ex.steps:
            text = re.sub(r"\s+", " ", step.text)
            for path in re.findall(r"((?:File|Data|Model|Estimate|Forecast|Test) → [^,;()]*?…)", text):
                assert path in paths, (ex.id, path)
                labels = {s.label for s in form_spec(paths[path])}
                after = text.split(path, 1)[1].split("…")[0]
                for label in re.findall(r"(?:with |, |and |; )([A-Z][A-Za-z -]+?): ", after):
                    assert label in labels or label == "Save as" or label == "Advanced", (ex.id, path, label)
                named += 1
    assert named >= 10


def test_the_data_are_the_scripts_simulation():
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_mvf_lab_data", PLUGIN / "scripts" / "make_mvf_lab_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    made = module.simulate()
    saved = pd.read_csv(Path(str(mvf_lab())) / "data" / "econ.csv", index_col="year")
    assert list(saved.columns) == ["obs_l_gdp", "obs_pi", "obs_u", "pb"] and list(saved.index) == list(range(1980, 2025))
    pd.testing.assert_frame_equal(saved.reset_index(drop=True), made.reset_index(drop=True), atol=1e-4, check_dtype=False)
