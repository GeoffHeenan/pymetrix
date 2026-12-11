"""The environment and sessions of a lab book: what each open and save records, the environment status beside the
replay, declared authors and handovers, the scope of a verification, and comparing two runs criterion by criterion."""

import getpass
import hashlib
import json
import re
import socket
import zipfile
from pathlib import Path

import pytest
from pymetrix_labbook import (
    Chain,
    Run,
    acknowledge_handover,
    compare_runs,
    declare_author,
    declare_branches,
    declare_environment,
    open_project,
    register,
    verify,
)
from pymetrix_labbook import environment as env_module
from pymetrix_labbook.cli import main
from pymetrix_labbook.compare import ARCHIVED, blocked_reason, run_of
from pymetrix_labbook.environment import DIFFERS, SAME, UNSPECIFIED, current_environment
from pymetrix_labbook.verify import describe_actor

from pymetrix import Dataset
from pymetrix.commands import FitEquation, LoadData, Session, load_project, save_project

register()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    from pymetrix.commands import events

    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "profile"))
    monkeypatch.delenv("PYMETRIX_LABBOOK_AUTHOR", raising=False)
    monkeypatch.setattr(events, "INTERFACE", "python")  # the app's tests, run earlier, set "app" for the process
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _csv(folder, name="macro.csv"):
    path = folder / name
    Dataset.example("sample_macro").write(str(path))
    return path


def _entries(path):
    with zipfile.ZipFile(path) as z:
        return Chain.from_bytes(z.read("attachments/labbook/labbook.jsonl")).entries


def _study(folder):
    s = Session()
    s.run(LoadData(str(_csv(folder)), time="time", freq="Q"))
    s.run(FitEquation("c ~ y", name="fit", cov="hac", hac_lags=4))
    return save_project(s, folder / "study")


def _login():
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return ""


@pytest.fixture
def numpy_changed(monkeypatch):
    """Pretend the next sessions run with another NumPy (and so another installed set), as Author B's did."""

    def change(version="2.6.0rc1"):
        real = current_environment()
        fake = json.loads(json.dumps(real))
        old = fake["packages"]["numpy"]
        fake["packages"]["numpy"] = version
        listed = [f"numpy=={version}" if d.startswith("numpy==") else d for d in real["distributions"]]
        fake["lock"]["sha256"] = hashlib.sha256("\n".join(sorted(listed)).encode()).hexdigest()
        monkeypatch.setitem(env_module._CACHE, "environment", {k: v for k, v in fake.items() if k != "distributions"})
        monkeypatch.setitem(env_module._CACHE, "distributions", listed)
        return old

    yield change
    env_module._CACHE.clear()


def test_each_open_and_save_records_the_session_and_its_environment(folder):
    path = _study(folder)
    b = load_project(path)
    save_project(b, path)
    entries = _entries(path)
    start, saved, opened, resaved = entries[0], entries[3], entries[4], entries[5]
    assert [saved["event"], opened["event"], resaved["event"]] == ["saved", "opened", "saved"]
    assert start["data"]["session"] == saved["data"]["session"] != opened["data"]["session"] == resaved["data"]["session"]
    env = saved["data"]["environment"]
    import numpy
    import pandas

    import pymetrix

    assert env["packages"]["numpy"] == numpy.__version__ and env["packages"]["pandas"] == pandas.__version__
    assert env["packages"]["pymetrix"] == pymetrix.__version__ and "pymetrix-labbook" in env["packages"]
    assert env["python"] and env["implementation"] and env["machine"] and env["platform"]
    listed = env["distributions"]  # the list, kept the first time its lock digest appears
    assert env["lock"] == {"sha256": hashlib.sha256("\n".join(sorted(listed)).encode()).hexdigest(),
                           "distributions": len(listed)}
    assert any(d.startswith("numpy==") for d in listed)
    assert "distributions" not in opened["data"]["environment"]  # the same lock: its digest only
    assert opened["data"]["environment"]["lock"] == env["lock"]
    text = json.dumps([e["data"].get("environment") for e in entries])
    tokens = set(re.split(r"[^\w.-]+", text))  # no host name, no file system path
    assert socket.gethostname() not in tokens and str(Path.home()) not in text and str(folder) not in text
    result = verify(path)
    assert result.ok and result.complete and result.environment == SAME
    assert "Environment: Same recorded environment" in str(result)


def test_a_dependency_changed_at_a_handover_is_named_but_never_fails(folder, numpy_changed):
    path = _study(folder)  # Author A
    old = numpy_changed("2.6.0rc1")  # Author B, with a release candidate of NumPy
    b = load_project(path)
    b.run(FitEquation("c ~ y", name="fit_b", start="2001Q1"))
    save_project(b, path)
    env_module._CACHE.clear()  # the editor: back to the real environment
    result = verify(path)
    assert result.ok and result.complete, str(result)  # context only
    assert result.environment == DIFFERS
    between = [c for c in result.environment_changes if "this replay" not in c]
    assert between and between[0].startswith(f"numpy {old} → 2.6.0rc1 (session ")
    assert any(c.startswith(f"numpy 2.6.0rc1 → {old}") and c.endswith("(this replay)") for c in result.environment_changes)
    line = result.environment_line
    assert line.startswith(f"Environment differs: numpy {old} → 2.6.0rc1") and "pymetrix and the recorder unchanged" in line
    assert "not a failure" in line and not any("numpy" in w for w in result.warnings + result.errors)
    assert not any("pymetrix " in c for c in result.environment_changes)
    quick = verify(path, replay=False)  # without the replay: the recorded sessions only
    assert quick.environment == DIFFERS and not any("this replay" in c for c in quick.environment_changes)


def test_a_lab_book_from_before_environments_were_recorded_is_unspecified(folder):
    path = _study(folder)
    chain = Chain()
    for e in _entries(path):
        data = {k: v for k, v in e["data"].items() if k not in ("session", "environment")}
        chain.append(e["event"], data, e["during"], by=e.get("by"))
    old = folder / "old.pymx"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(old, "w") as dst:
        for item in src.infolist():
            name = item.filename
            dst.writestr(item, chain.to_bytes() if name == "attachments/labbook/labbook.jsonl" else src.read(name))
    result = verify(old)
    assert result.ok and result.complete and result.environment == UNSPECIFIED and not result.sessions
    assert "Environment: Original environment unspecified" in str(result)


def test_an_author_declared_at_open_is_kept_apart_from_the_account_label(folder):
    path = _study(folder)
    b = open_project(path, author="Author B")
    b.run(FitEquation("c ~ y", name="fit_b", start="2001Q1"))
    save_project(b, path)
    entries = _entries(path)
    opened = next(e for e in entries if e["event"] == "opened")
    assert opened["by"] == {"kind": "person", "name": _login(), "via": "python"}  # the account it was opened under
    assert opened["data"]["author"] == {"declared": "Author B", "how": "open_project"}
    step = next(e for e in entries if e["event"] == "step" and e["seq"] > opened["seq"])
    assert step["by"] == {"kind": "person", "name": "Author B", "via": "python", "declared": True}
    assert describe_actor(step["by"]) == "declared author Author B (self-reported) · Python script"
    assert describe_actor(opened["by"]).startswith("Python script · local account ")
    assert describe_actor({"kind": "person", "name": "geoff", "via": "app"}) == "PyMetrix app · local account geoff"
    result = verify(path)
    assert result.ok and "declared author Author B (self-reported) · Python script" in result.actors
    (session_b,) = [line for line in result.sessions if f"opened at entry {opened['seq']}" in line]
    assert "local account" in session_b and "declared author Author B (self-reported)" in session_b
    assert "environment:" in session_b


def test_an_author_declared_after_open_and_by_the_environment_variable(folder, monkeypatch):
    path = _study(folder)
    b = load_project(path)
    entry = declare_author(b, "qa-declared-b", note="shared account")
    assert entry["event"] == "author" and entry["data"]["declared"] == "qa-declared-b"
    assert entry["by"]["name"] == _login() and "declared" not in entry["by"]  # declared under the account label
    b.run(FitEquation("c ~ y", name="fit_b", start="2001Q1"))
    assert b.actor.name == "qa-declared-b"
    save_project(b, path)
    assert _entries(path)[-2]["by"]["declared"] is True
    monkeypatch.setenv("PYMETRIX_LABBOOK_AUTHOR", "Author C")
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="fit"))
    from pymetrix_labbook import lab_book

    book = lab_book(s)
    assert book.entries[0]["data"]["author"] == {"declared": "Author C", "how": "PYMETRIX_LABBOOK_AUTHOR"}
    assert book.entries[1]["by"]["name"] == "Author C" and book.entries[1]["by"]["declared"] is True


def test_a_read_only_open_leaves_no_trace_and_a_handover_is_recorded_only_when_asked(folder, capsys):
    path = _study(folder)
    before = path.read_bytes()
    opened = load_project(path)
    from pymetrix_labbook import lab_book

    assert lab_book(opened).entries[-1]["event"] == "opened"  # in memory only
    del opened
    assert path.read_bytes() == before  # not saved: nothing in the file
    assert main(["handover", str(path), "--note", "Taking over the endpoint check", "--author", "Author B"]) == 0
    assert "Handover recorded at entry" in capsys.readouterr().out
    entries = _entries(path)
    handover = next(e for e in entries if e["event"] == "handover")
    acknowledged = handover["data"]["acknowledges"]
    assert acknowledged["entry"] == 3 and acknowledged["hash"] == entries[3]["hash"]
    assert acknowledged["session"] == entries[3]["data"]["session"] != handover["data"]["session"]
    assert handover["data"]["note"] == "Taking over the endpoint check" and handover["by"]["name"] == "Author B"
    assert entries[-1]["event"] == "saved"
    result = verify(path)
    assert result.ok and any("handover acknowledged at entry" in line for line in result.sessions)
    assert any("kept only when the project is saved" in line for line in result.sessions)
    assert main(["sessions", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Same recorded environment") and "declared author Author B" in out


def test_acknowledge_handover_from_python(folder):
    path = _study(folder)
    b = load_project(path)
    entry = acknowledge_handover(b, "took over")
    assert entry["event"] == "handover" and entry["data"]["acknowledges"]["entry"] == 3
    save_project(b, path)
    assert [e["event"] for e in _entries(path)][-3:] == ["opened", "handover", "saved"]


def test_a_single_workfile_verification_says_its_scope_and_lists_declared_branches(folder):
    path = _study(folder)
    b = load_project(path)
    b.run(FitEquation("c ~ y", name="fit_b", start="2001Q1"))
    declare_branches(b, ["study-k7.pymx", "study-r2.pymx", str(folder / "elsewhere" / "study-x.pymx")])
    save_project(b, path)
    save_project(load_project(path), folder / "study-r2.pymx")  # a sibling present beside it
    result = verify(path)
    assert result.ok and result.scope == "This workfile only" and result.fits == 2
    assert result.branches == {"study-k7.pymx": "missing", "study-r2.pymx": "present", "study-x.pymx": "missing"}
    assert ("Scope: This workfile only · 2 fits recorded in this workfile · declared branches: study-r2.pymx: same "
            "sample, identical results (2 shared fits); missing study-k7.pymx, study-x.pymx") in str(result)
    alone = verify(folder / "study-r2.pymx", replay=False)
    assert "Scope: This workfile only · 2 fits recorded in this workfile" in str(alone)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_each_declared_branch_present_is_compared_read_only(folder):
    path = _study(folder)
    branch = load_project(path)
    branch.run(FitEquation("c ~ y", name="fit", cov="hac", hac_lags=4, start="2000Q3"))  # another sample
    branch.run(FitEquation("c ~ y", name="fit_k", start="2001Q1"))
    save_project(branch, folder / "study-k7.pymx")
    same = load_project(path)
    save_project(same, folder / "study-r2.pymx")
    b = load_project(path)
    declare_branches(b, ["study-k7.pymx", "study-r2.pymx", "study-gone.pymx"])
    save_project(b, path)
    before = {n: (_digest(folder / n), (folder / n).stat().st_mtime_ns) for n in ("study-k7.pymx", "study-r2.pymx")}
    result = verify(path)
    assert result.ok
    k7 = result.branch_verdicts["study-k7.pymx"]
    assert k7.startswith("different sample (") and "dropped" in k7 and "different results (1 shared fit; 1 only there)" in k7
    assert result.branch_verdicts["study-r2.pymx"] == "same sample, identical results (1 shared fit)"
    line = result.scope_line
    assert line.startswith("This workfile only · 1 fit recorded in this workfile · declared branches: study-k7.pymx: ")
    assert line.endswith("study-r2.pymx: same sample, identical results (1 shared fit); missing study-gone.pymx")
    record = verify(path, replay=False)  # without a replay, from the two lab books' records
    assert record.branch_verdicts["study-r2.pymx"] == ("same sample, identical results (1 shared fit; from the lab book "
                                                       "records)")
    assert "different results" in record.branch_verdicts["study-k7.pymx"]
    after = {n: (_digest(folder / n), (folder / n).stat().st_mtime_ns) for n in ("study-k7.pymx", "study-r2.pymx")}
    assert after == before  # never written


def test_a_branch_that_is_not_a_workfile_is_reported_not_raised(folder):
    path = _study(folder)
    (folder / "notes.pymx").write_text("not a project")
    b = load_project(path)
    declare_branches(b, ["notes.pymx"])
    save_project(b, path)
    result = verify(path, replay=False)
    assert result.ok and result.branch_verdicts["notes.pymx"].startswith("not compared (")
    assert "declared branches: notes.pymx: not compared (" in result.scope_line and result.scope_line.endswith("missing none")


def test_a_preparation_environment_run_outside_pymetrix_can_be_declared(folder):
    lock = folder / "prep-requirements.txt"
    lock.write_text("numpy==2.5.5\npandas==3.1.2  # data frames\n# a comment\n")
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    entry = declare_environment(s, lock=lock, python="3.12.14", packages={"NumPy": "2.5.5"}, note="prepare.py")
    data = entry["data"]
    assert entry["event"] == "environment" and data["stage"] == "preparation" and data["declared"] is True
    assert data["lock"] == {"file": "prep-requirements.txt", "sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
                            "distributions": 2}
    assert data["distributions"] == ["numpy==2.5.5", "pandas==3.1.2"] and data["packages"] == {"numpy": "2.5.5"}
    s.run(FitEquation("c ~ y", name="fit"))
    path = save_project(s, folder / "study")
    result = verify(path)
    assert result.ok and any("preparation environment (declared, entry 1, run outside PyMetrix): Python 3.12.14"
                             in line for line in result.sessions)


def test_declarations_from_the_command_line_are_saved_in_place(folder, capsys):
    """Issue #88: declare-environment and declare-branches, as handover does, open the project, record the
    declaration and save it in place; a malformed package and a project saved meanwhile are refused."""
    path = _study(folder)
    lock = folder / "prep-requirements.txt"
    lock.write_text("numpy==2.5.5\npandas==3.1.2\n")
    assert main(["declare-environment", str(path), "--lock", str(lock), "--python", "3.12.14", "--package", "NumPy==2.5.5",
                 "--note", "prepare.py", "--author", "Author B"]) == 0
    said = capsys.readouterr().out
    assert said.startswith("Preparation environment declared, lock file prep-requirements.txt (2 pinned), 1 package(s) at entry")
    assert said.rstrip().endswith(f"saved {path}")
    declared = next(e for e in _entries(path) if e["event"] == "environment")
    assert declared["data"]["python"] == "3.12.14" and declared["data"]["packages"] == {"numpy": "2.5.5"}
    assert declared["data"]["note"] == "prepare.py" and declared["data"]["lock"]["distributions"] == 2
    assert main(["declare-branches", str(path), "study-k7.pymx", "study-r2.pymx", "--note", "two co-authors"]) == 0
    assert "Branches declared: study-k7.pymx, study-r2.pymx at entry" in capsys.readouterr().out
    branches = next(e for e in _entries(path) if e["event"] == "branches")
    assert branches["data"]["files"] == ["study-k7.pymx", "study-r2.pymx"] and branches["data"]["note"] == "two co-authors"
    result = verify(path)
    assert result.ok and result.branches == {"study-k7.pymx": "missing", "study-r2.pymx": "missing"}
    assert any("preparation environment (declared" in line for line in result.sessions)
    before = path.read_bytes()
    assert main(["declare-environment", str(path), "--package", "numpy"]) == 1
    assert "give NAME==VERSION" in capsys.readouterr().err and path.read_bytes() == before
    with pytest.raises(SystemExit):  # a file is required
        main(["declare-branches", str(path), "--note", "none"])
    capsys.readouterr()


def test_compare_runs_keeps_the_criteria_apart(folder):
    import pandas as pd

    exact_csv = _csv(folder)
    frame = pd.read_csv(exact_csv)
    numbers = frame.select_dtypes("number").columns
    frame[numbers] = frame[numbers] * (1 + 1e-15)
    frame.to_csv(folder / "rounded.csv", index=False, float_format="%.14g")  # precision only

    def run(csv, **kw):
        s = Session()
        s.run(LoadData(str(csv), time="time", freq="Q"))
        s.run(FitEquation("c ~ y", name="fit", cov="hac", hac_lags=4, **kw))
        return s

    exact = run(exact_csv)
    precision = compare_runs(run_of(exact, "exact"), run_of(run(folder / "rounded.csv"), "precision"))
    assert precision.summary == "same sample, numerically equivalent results, different input bytes"
    assert precision.samples == {"fit": "same membership (N 100)"}
    assert precision.files == {"input data": "different bytes"}
    assert precision.estimates["fit"].startswith("numerically equivalent (max |Δ| coefficients")
    assert precision.stages == ["exact: estimation ran", "precision: estimation ran"]
    assert "Internal fingerprints:" in str(precision) and "Sample membership:" in str(precision)
    sample = compare_runs(exact, run(exact_csv, start="2000Q2"))
    assert sample.summary == "different sample (2000Q1 dropped), different results, same input bytes"
    assert sample.samples["fit"] == "2000Q1 dropped (N 100 → 99)" and sample.fingerprints["fit"] == "differ"
    path = save_project(exact, folder / "study")
    archived = compare_runs(run_of(exact, "original"), run_of(path, "editor"))
    assert archived.summary == f"same sample, identical results, same input bytes; editor {ARCHIVED}"
    try:
        import pandas_not_installed_here  # noqa: F401
    except ModuleNotFoundError as exc:
        assert blocked_reason(exc) == "pandas_not_installed_here missing"
    assert blocked_reason(ModuleNotFoundError("No module named 'pandas'", name="pandas")) == "Pandas missing"
    blocked = compare_runs(exact, Run("prep-incomplete", stages={"preparation": "blocked: Pandas missing"}))
    assert blocked.summary == "Preparation blocked: Pandas missing; estimation from raw did not run"
    stages = run_of(exact, "x", stages={"preparation": ModuleNotFoundError("No module named 'pandas'", name="pandas")}).stages
    assert stages == {"estimation": "ran", "preparation": "blocked: Pandas missing"}
