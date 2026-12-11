"""Comparing two deposits: the fits and citations in only one, the shared fits' samples and numbers, the publication
files' bytes, the environments as context and each workfile's replay, each apart, with a plain headline."""

import csv
import json
import shutil
import zipfile

import pytest
from pymetrix_labbook import compare_submissions, register
from pymetrix_labbook.audit import AuditTools, read_lab_book
from pymetrix_labbook.cli import main
from pymetrix_labbook.submission import INVENTORY, Inventory

from pymetrix import Dataset
from pymetrix.commands import FitEquation, Session, save_project

register()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def _deposit(folder, fits, stage="", figure=b"figure one"):
    """A deposit: a workfile with ``fits`` (name -> FitEquation keywords), a table of their y coefficients declared
    from its columns, and a figure file declared with the first fit's numbers."""
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    for name, options in fits.items():
        s.run(FitEquation(options.pop("formula", "c ~ y"), name=name, **options))
    folder.mkdir()
    save_project(s, folder / "study")
    seqs = {n: e["seq"] for e in read_lab_book(folder / "study.pymx").entries if e.get("event") == "step"
            for n in e["data"]["writes"]}
    with (folder / "table.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["model", "term", "coefficient", "se", "labbook_entry"])
        for name in fits:
            k = s[name].params.names.index("y")
            out.writerow([name, "y", repr(float(s[name].params.values[k])), repr(float(s[name].params.se[k])), seqs[name]])
    (folder / "figure.png").write_bytes(figure)
    inventory = Inventory.create(folder / "study.pymx", stage=stage)
    inventory.declare(folder / "table.csv", label="Table 1")
    first = next(iter(fits))
    inventory.declare(folder / "figure.png", label="Figure 1",
                      values=[{"result": first, "quantity": "coef", "term": "y",
                               "value": float(s[first].params.values[s[first].params.names.index("y")])}])
    inventory.save()
    return folder


def _listing(folder):
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_mtime_ns) for p in folder.rglob("*"))


def test_same_fits_and_numbers_with_a_figure_whose_bytes_differ(home, tmp_path):
    original = _deposit(tmp_path / "original", {"classic": {}, "hac": {"cov": "hac", "hac_lags": 4}}, "original")
    revised = tmp_path / "revised"
    shutil.copytree(original, revised)
    (revised / "figure.png").write_bytes(b"figure one, re-rendered")
    data = json.loads((revised / INVENTORY).read_text())
    data["stage"] = "revised"
    (revised / INVENTORY).write_text(json.dumps(data))
    before = _listing(original), _listing(revised)
    result = compare_submissions(original, revised)
    assert result.headline == "Same fits and numbers; Figure 1 bytes differ"
    assert not result.numerical_differences and not result.fits_only and not result.citations
    assert result.files["Table 1"] == "same bytes" and result.files["Figure 1"].startswith("bytes differ (SHA-256 ")
    assert result.a.replay == result.b.replay == "verified" and result.a.fits_from == "the replay"
    assert result.estimates == {"classic": "identical", "hac": "identical"}
    assert result.environment == ["same recorded environment"]
    text = str(result)
    assert text.startswith("Comparing original submission (") and "Workfile replay:" in text
    assert "Environment (context, never a failure):" in text and "Publication files:" in text
    assert (_listing(original), _listing(revised)) == before  # nothing written into either deposit
    record = compare_submissions(original, revised, replay=False)  # the lab books' records only
    assert record.headline == "Same fits and numbers; Figure 1 bytes differ"
    assert record.a.fits_from == "the lab book's record"


def test_a_revised_submission_that_adds_a_fit_and_changes_numbers(home, tmp_path, capsys):
    original = _deposit(tmp_path / "original", {"classic": {}, "hac": {"cov": "hac", "hac_lags": 4}}, "original")
    revised = _deposit(tmp_path / "revised", {"classic": {"start": "2000Q3"}, "hac": {"cov": "hac", "hac_lags": 8},
                                              "dynamic": {"formula": "c ~ y + y[-1]"}}, "revised")
    result = compare_submissions(original, revised)
    assert result.added == ["dynamic"] and result.fits_only == {"dynamic": "only in revised submission"}
    assert result.numerical_differences
    assert result.samples["classic"].startswith("2000Q1, 2000Q2 dropped")
    assert result.samples["hac"].startswith("same membership")
    assert any(c.startswith("se y ") for c in result.changed["hac"]) and not any(
        c.startswith("coef") for c in result.changed["hac"])  # the same coefficients, other standard errors
    assert result.headline.startswith("Revised submission adds 1 fit; sample changed in classic; 2 coefficients changed "
                                      "beyond tolerance; ")
    assert "Table 1 bytes differ" in result.headline and "citations differ in Table 1" in result.headline
    assert result.citations == ["Table 1: dynamic (y) cited only in revised submission"]
    assert result.files["Figure 1"] == "same bytes"
    # the command line: --strict exits 1 on numerical differences, 0 without them
    assert main(["compare-submissions", str(original), str(revised)]) == 0
    assert main(["compare-submissions", str(original), str(revised), "--strict"]) == 1
    out = capsys.readouterr().out
    assert "Strict: numerical differences beyond the tolerance" in out
    assert main(["compare-submissions", str(original), str(original / INVENTORY), "--strict", "--no-replay"]) == 0
    loose = compare_submissions(original, revised, tolerance=10.0, replay=False)
    assert not loose._coef and not loose._se and loose.numerical_differences  # the sample still differs


def test_a_deposit_archive_a_fingerprint_scheme_and_the_environment(home, tmp_path):
    original = _deposit(tmp_path / "original", {"classic": {}}, "original")
    archive = tmp_path / "revised.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for path in original.rglob("*"):
            data = path.read_bytes()
            if path.name == INVENTORY:
                inv = json.loads(data)
                inv["stage"] = "revised"
                data = json.dumps(inv).encode()
            z.writestr(f"deposit/{path.relative_to(original).as_posix()}", data)
    result = compare_submissions(original, archive)
    assert result.b.label == "revised submission" and result.b.path == str(archive)
    assert result.headline == "Same fits and numbers; same publication files"
    from pymetrix_labbook.compare import scheme_note

    fa = {"scheme": 1, "parts": {"Fit coefficients": "abc"}}
    fb = {"scheme": 2, "parts": {"Fit coefficients": "abc", "Actual sample": "def"}}
    assert scheme_note(fa, fb).startswith("fingerprint scheme 1 → 2 (scheme 1 recorded coefficients only): coefficient "
                                          "fingerprints same")
    from pymetrix_labbook.environment import environment_changes

    assert environment_changes({"packages": {"numpy": "2.5.5"}}, {"packages": {"numpy": "2.6.0"}}) == ["numpy 2.5.5 → 2.6.0"]


def test_a_folder_with_no_inventory_and_the_audit_tool(home, tmp_path):
    original = _deposit(tmp_path / "original", {"classic": {}}, "original")
    bare = tmp_path / "bare"
    bare.mkdir()
    shutil.copy(original / "study.pymx", bare / "study.pymx")
    result = compare_submissions(original, bare, replay=False)
    assert result.errors and "no submission inventory" in result.errors[0]
    assert result.files == {"Table 1": "only in original submission", "Figure 1": "only in original submission"}
    assert result.headline == "Same fits and numbers; Table 1 and Figure 1 not in bare"
    tools = AuditTools(original / "study.pymx")
    text = tools.compare_submission(str(bare))
    assert text.splitlines()[1] == result.headline and text.endswith("Numerical differences beyond the tolerance: none")
    with pytest.raises(ValueError, match="no such deposit"):
        compare_submissions(original, tmp_path / "nowhere")
