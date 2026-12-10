"""What verify says it checked: fingerprints that cover a fit's uncertainty and sample (scheme 2), older lab books
still verified on what they recorded, a headline that says how far the checks went, the replay manifest, the input
each dataset was replayed from with the delivered source checked apart, a replay blocked by an unavailable source,
the input boundary and the strict status."""

import json
import os
import shutil
import time
import zipfile

import pytest
from pymetrix_labbook import Chain, register, verify
from pymetrix_labbook.cli import main
from pymetrix_labbook.recorder import COEFFICIENTS, SAMPLE, UNCERTAINTY, fingerprint, fingerprint_parts
from pymetrix_labbook.verify import BLOCKED, COMPLETE, NOT_RUN, OLDER, PREPARED

from pymetrix import Dataset
from pymetrix.commands import FitEquation, LoadData, Session, save_project

register()


@pytest.fixture
def author(tmp_path, monkeypatch):
    """A fresh profile for the author; ``reviewer()`` switches to another, as a reviewer on another machine has."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "author"))
    monkeypatch.chdir(tmp_path)
    return lambda: monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "reviewer"))


def _rebuilt(path, out, change):
    """A copy of the project with each step entry passed through ``change``, the chain rebuilt so it stays intact."""
    with zipfile.ZipFile(path) as z:
        lines = z.read("attachments/labbook/labbook.jsonl").decode().splitlines()
    chain = Chain()
    for line in lines:
        e = json.loads(line)
        if e["event"] == "step":
            change(e["data"])
        chain.append(e["event"], e["data"], e["during"], by=e.get("by"))
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w") as dst:
        for item in src.infolist():
            name = item.filename
            dst.writestr(item, chain.to_bytes() if name == "attachments/labbook/labbook.jsonl" else src.read(name))
    return out


def _macro_session():
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    return s


def test_the_same_coefficients_with_other_standard_errors_differ_on_the_uncertainty_check():
    s = _macro_session()
    s.run(FitEquation("c ~ y", name="classic"))
    s.run(FitEquation("c ~ y", name="hac", cov="hac", hac_lags=4))
    classic, hac = fingerprint_parts(s["classic"]), fingerprint_parts(s["hac"])
    assert classic[COEFFICIENTS] == hac[COEFFICIENTS]  # the same estimates
    assert classic[UNCERTAINTY] != hac[UNCERTAINTY]  # with other standard errors
    assert classic[SAMPLE] == hac[SAMPLE]
    assert fingerprint(s["classic"]) != fingerprint(s["hac"])  # so the result fingerprints differ (scheme 2)
    assert fingerprint(s["classic"], scheme=1) == fingerprint(s["hac"], scheme=1)  # as before: coefficients only
    s.run(FitEquation("c ~ y", name="short", start="2001Q1"))
    assert fingerprint_parts(s["short"])[SAMPLE] != classic[SAMPLE]  # another sample, another N


def test_a_replay_with_other_standard_errors_is_an_error_naming_the_check(author, tmp_path):
    s = _macro_session()
    s.run(FitEquation("c ~ y", name="fit", cov="hac", hac_lags=4))
    path = save_project(s, tmp_path / "study")
    classic = _macro_session()
    classic.run(FitEquation("c ~ y", name="fit"))
    other = fingerprint_parts(classic["fit"])[UNCERTAINTY]  # what a classical covariance would have recorded

    def swap(data):
        data["writes"]["fit"]["checks"][UNCERTAINTY] = other

    result = verify(_rebuilt(path, tmp_path / "swapped.pymx", swap))
    assert not result.ok
    assert any("fit differs on replay" in e and "(Covariance or standard errors)" in e for e in result.errors)
    (fit,) = [a for a in result.manifest if a.name == "fit"]
    assert fit.criteria == {COEFFICIENTS: "matched", UNCERTAINTY: "differs", SAMPLE: "matched"}


def test_a_lab_book_with_older_fingerprints_still_verifies_on_its_coefficients(author, tmp_path):
    s = _macro_session()
    s.run(FitEquation("c ~ y", name="fit"))
    path = save_project(s, tmp_path / "study")
    old = _rebuilt(path, tmp_path / "old.pymx", lambda data: data["writes"]["fit"].pop("checks"))
    result = verify(old)
    assert result.ok and result.headline == COMPLETE, str(result)
    (fit,) = [a for a in result.manifest if a.name == "fit"]
    assert fit.criteria == {COEFFICIENTS: "matched", UNCERTAINTY: OLDER, SAMPLE: OLDER}
    assert "Covariance or standard errors older fingerprint: coefficients only" in str(result)


def test_the_headline_says_how_far_the_checks_went_and_the_manifest_lists_each_object(author, tmp_path):
    s = Session()
    s.run(LoadData(str(_csv(tmp_path)), time="time", freq="Q"))
    s.run(FitEquation("c ~ y", name="kept"))
    s.run(FitEquation("c ~ y + i", name="tried"))
    s.undo()  # an alternative the lab book keeps, not in the project
    path = save_project(s, tmp_path / "study")
    quick = verify(path, replay=False)
    assert quick.ok and quick.headline == NOT_RUN and quick.replay == "not run"
    assert str(quick).splitlines()[1] == "Chain and save coverage verified · project replay not run"
    full = verify(path)
    assert full.headline == COMPLETE and full.replayed == 2 and "2 results replayed · 1 object(s) not checked" in str(full)
    by_name = {a.name: a for a in full.manifest}
    assert by_name["data"].criteria == {"Data values": "matched"}
    assert by_name["kept"].criteria == {COEFFICIENTS: "matched", UNCERTAINTY: "matched", SAMPLE: "matched"}
    assert "Actual sample matched (N 100)" in str(by_name["kept"])
    assert not by_name["tried"].compared and "undone at entry" in by_name["tried"].reason
    assert full.complete  # the undone alternative is listed, not counted against a complete replay


def _csv(folder, name="macro.csv"):
    path = folder / name
    Dataset.example("sample_macro").write(str(path))
    return path


def _change(path):
    text = path.read_text()
    path.write_text(text.replace("2000Q1,1", "2000Q1,2", 1))
    later = time.time() + 120  # a modification time pymetrix sees as later
    os.utime(path, (later, later))


def test_the_replay_input_and_the_delivered_source_are_reported_apart(author, tmp_path):
    csv = _csv(tmp_path)
    s = Session()
    s.run(LoadData("macro.csv", time="time", freq="Q"))
    s.run(FitEquation("c ~ y", name="fit"))
    raw = s["data"].meta.vintage["sha256"]  # the raw CSV's digest recorded at import (not the embedded Parquet's)
    path = save_project(s, tmp_path / "study")
    author_home = os.environ["PYMETRIX_HOME"]
    author()
    plain = verify(path)
    assert plain.ok and plain.sources == {"data": "not checked"}
    assert f"Replayed from embedded snapshot · delivered source not checked: data (macro.csv, raw SHA-256 at import {raw})" in plain.inputs
    approved = verify(path, trust=True)
    assert approved.sources == {"data": "matches"} and approved.replayed == 2
    assert f"Replayed from embedded snapshot · delivered source matches: data (macro.csv, SHA-256 {raw})" in approved.inputs
    _change(csv)  # another file delivered under the same name
    os.environ["PYMETRIX_HOME"] = author_home  # outside reads approved for this project: pymetrix checks the source
    changed = verify(path, trust=True)
    assert changed.ok and changed.replayed == 2  # the replay used the embedded snapshot, unchanged
    assert changed.sources == {"data": "differs"} and not changed.complete
    assert any("Using the saved copy: the source file has changed since import" in w for w in changed.warnings)
    assert any("delivered source differs: data" in line for line in changed.inputs)
    supplied = verify(path, sources=[tmp_path / "elsewhere" / "macro.csv"])
    assert supplied.sources == {"data": "unavailable"}
    assert any("delivered source unavailable" in line for line in supplied.inputs)
    shutil.copy(csv, tmp_path / "copy.csv")
    assert verify(path, sources={"data": tmp_path / "copy.csv"}).sources == {"data": "differs"}


def _reference_project(tmp_path):
    from pymetrix.io import write_parquet

    snapshot = tmp_path / "provider.parquet"
    write_parquet(Dataset.example("sample_macro"), str(snapshot))
    s = Session()
    s.run(LoadData(str(snapshot), embed=False))
    s.run(FitEquation("c ~ y", name="fit"))
    return snapshot, save_project(s, tmp_path / "reference")


def test_a_replay_blocked_by_an_unavailable_source_says_so_and_names_what_depends_on_it(author, tmp_path, capsys):
    snapshot, path = _reference_project(tmp_path)
    author()  # a reviewer: the project is not trusted, so the file it refers to is not read
    withheld = verify(path)
    assert withheld.ok and withheld.headline == BLOCKED and withheld.replay == "blocked"
    assert withheld.replayed == 0 and "0 results replayed" in str(withheld)
    assert withheld.blocked == ["fit"] and withheld.sources == {"data": "unavailable"}
    assert any("results that depend on it, not replayed: fit" in n for n in withheld.notes)
    assert not withheld.complete
    assert main(["verify", str(path)]) == 0
    assert main(["verify", "--strict", str(path)]) == 2
    assert "Strict: not complete: project replay blocked: not replayed fit" in capsys.readouterr().out

    restored = verify(path, trust=True)  # approved, with the exact file in place
    assert restored.ok and restored.headline == COMPLETE and restored.replayed == 2, str(restored)
    assert restored.sources == {"data": "matches"} and restored.complete

    moved = tmp_path / "moved.parquet"
    shutil.move(snapshot, moved)
    missing = verify(path, trust=True)
    assert missing.ok and missing.headline == BLOCKED and missing.replayed == 0 and missing.blocked == ["fit"]

    frame = Dataset.example("sample_macro")
    frame.frame.iloc[0, 0] += 1
    from pymetrix.io import write_parquet

    write_parquet(frame, str(snapshot))  # another file at the same path
    refused = verify(path, trust=True)
    assert not refused.ok and refused.replay == "refused" and refused.replayed == 0
    assert any("the replay was refused" in e and "has changed since the project was saved" in e for e in refused.errors)
    assert main(["verify", "--trust", str(path)]) == 1


def test_a_prepared_input_is_reported_as_the_boundary_of_what_was_verified(author, tmp_path):
    from pymetrix_labbook import note

    _csv(tmp_path, "prepared.csv")
    s = Session()
    note(s, "The design was prepared in Python outside this session; the record starts from the prepared CSV.")
    s.run(LoadData("prepared.csv", time="time", freq="Q"))
    s.run(FitEquation("c ~ y", name="fit"))
    raw = s["data"].meta.vintage["sha256"]
    result = verify(save_project(s, tmp_path / "study"))
    assert result.ok and result.headline == PREPARED and result.replayed == 2  # the estimation is still verified
    assert "prepared.csv" in result.boundary and raw in result.boundary
    plain = Session()
    plain.run(LoadData("prepared.csv", time="time", freq="Q"))
    assert verify(save_project(plain, tmp_path / "plain")).headline == COMPLETE  # no note of a preparation
