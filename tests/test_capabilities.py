"""The capabilities matrix (docs/reference/capabilities.md, .csv and .json; scripts/make_capabilities.py): its counts
are the code's, every public function and menu dialog is in exactly one group, and each row's examples name things
the code has, linked to help topics that exist."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("make_capabilities", ROOT / "scripts" / "make_capabilities.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the script's dataclasses look their module up
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def complete(script):
    """The matrix is the full one only with every first-party plugin and optional library installed (as in CI)."""
    missing = [m for m in script.NEEDS if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"the capabilities matrix counts what {', '.join(missing)} add")


# in a process of its own, as scripts/make_capabilities.py runs: other tests register dialogs and settings of their own
_BUILD = ("import json, sys; sys.path.insert(0, {scripts!r}); import make_capabilities as m; "
          "print(json.dumps({{'matrix': m.build(), 'dialogs': m.dialogs()}}))")


@pytest.fixture(scope="module")
def built(complete):
    done = subprocess.run([sys.executable, "-c", _BUILD.format(scripts=str(ROOT / "scripts"))], capture_output=True,
                          text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def matrix(built):
    return built["matrix"]


def test_the_matrix_is_up_to_date(script, matrix):
    folder = ROOT / "docs" / "reference"
    stale = "is out of date: run python scripts/make_capabilities.py"
    assert (folder / "capabilities.md").read_text(encoding="utf-8") == script.as_markdown(matrix), f"the page {stale}"
    assert (folder / "capabilities.csv").read_text(encoding="utf-8") == script.as_csv(matrix), f"the CSV {stale}"
    assert (folder / "capabilities.json").read_text(encoding="utf-8") == script.as_json(matrix), f"the JSON {stale}"
    assert "reference/capabilities.md" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")


def test_every_function_and_dialog_is_in_exactly_one_group(script, matrix, built):
    titles = {g.title for g in script.GROUPS.values()}
    misplaced = [(i["type"], i["name"], i["group"]) for i in matrix["items"] if i["group"] not in titles]
    assert not misplaced, (f"{misplaced}: add each to one group's modules, names or commands in "
                           "scripts/make_capabilities.py")
    # the totals add up, with nothing counted twice
    names = [(i["type"] == "dialog", i["name"]) for i in matrix["items"]]
    assert len(names) == len(set(names))
    t = matrix["totals"]
    assert t["functions"] + t["dialogs"] == len(matrix["items"]) and t["groups"] == len(script.GROUPS)
    assert all(r["functions"] > 0 and r["dialogs"] > 0 for r in matrix["rows"]), matrix["rows"]
    # every menu dialog is counted, and the groups list no dialog that does not exist
    dialogs = built["dialogs"]
    assert {i["name"] for i in matrix["items"] if i["type"] == "dialog"} == set(dialogs)
    listed = [c for g in script.GROUPS.values() for c in g.commands]
    assert not set(listed) - set(dialogs), sorted(set(listed) - set(dialogs))
    assert len(listed) == len(set(listed)), "a dialog listed in two groups"


def test_the_lists_name_real_things(script, complete):
    names = script.public_names()
    status = script.classify(names)
    listed = [n for g in script.GROUPS.values() for n in g.names]
    assert len(listed) == len(set(listed)), "a name listed in two groups"
    assert not [n for n in listed if status.get(n) != "counted"], [n for n in listed if status.get(n) != "counted"]
    for key in (*script.NOT_COUNTED, *script.RESULTS, *script.KEEP):
        assert key in names, f"{key} in scripts/make_capabilities.py is not a public name"
    assert all(reason.strip() for reason in script.NOT_COUNTED.values())
    # what is left out is left out for a reason: results are not counted, the estimators and tests are
    assert status["FittedVAR"] == status["JohansenResult"] == status["TestResult"] == "a result"
    for counted in ("OLS", "VAR", "ADF", "X13", "Model", "did", "pymetrix_finance.copula", "NeuralNetwork (test)"):
        assert status[counted] == "counted", counted


def test_the_examples_exist_and_belong_to_their_group(script, matrix):
    from pymetrix.help import topics

    topic_ids = {t.id for t in topics()}
    groups = {i["name"]: i["group"] for i in matrix["items"] if i["type"] != "dialog"}
    for row in matrix["rows"]:
        for level in ("basic", "mid", "cutting_edge"):
            ex = row[level]
            assert script._resolve(ex["name"]) is not None, f"{row['group']}: {ex['name']} is not in the API"
            head = ex["name"] if ex["name"] in groups else ex["name"].partition(".")[0]
            assert groups.get(head) == row["group"], f"{ex['name']} is counted in {groups.get(head)}, not {row['group']}"
            if ex["help_topic"]:
                assert ex["help_topic"] in topic_ids, f"{ex['name']}: no help topic {ex['help_topic']!r}"
            else:
                page = ex["page"].partition("#")[0]
                assert (ROOT / "docs" / "reference" / page).resolve().is_file(), page
        assert len({row[level]["name"] for level in ("basic", "mid", "cutting_edge")}) == 3, row["group"]
    assert all(len(g.examples) == 3 for g in script.GROUPS.values())


def test_the_json_carries_what_a_slide_needs():
    data = json.loads((ROOT / "docs" / "reference" / "capabilities.json").read_text(encoding="utf-8"))
    assert data["title"] == "Analytical tools" and data["count_definition"]
    assert data["totals"]["functions"] == sum(r["functions"] for r in data["rows"])
    assert data["totals"]["dialogs"] == sum(r["dialogs"] for r in data["rows"])
    for row in data["rows"]:
        assert {"group", "functions", "dialogs", "basic", "mid", "cutting_edge"} <= set(row)
        assert all(row[level]["label"] and row[level]["name"] for level in ("basic", "mid", "cutting_edge"))
