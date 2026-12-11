"""Verify submission: a deposit's inventory ties each table, figure and point index to the workfile (its SHA-256 and
Lab Book head) and the results behind it, with each file's checksum and its numbers; ``verify_submission`` reports
the workfile replay, the numbers and the publication files apart, and names the file that does not match."""

import csv
import json
import shutil

import pytest
from pymetrix_labbook import declare_output, export_submission, register, verify_submission
from pymetrix_labbook.audit import AuditTools
from pymetrix_labbook.cli import main
from pymetrix_labbook.submission import INVENTORY, Inventory

from pymetrix import Dataset
from pymetrix.commands import FitEquation, Session, save_project

register()

STALE = "Workfile verified. Figure 1 does not match the revised submission."


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)


def _render(folder, session, points, highlight, seqs):
    """An external renderer, as a paper's own script would be: a table (CSV), a figure (PNG) and its point index."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (folder / "results").mkdir(exist_ok=True)
    with (folder / "results" / "main-table.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["model", "term", "coefficient", "hac_se", "n", "labbook_entry"])
        for name in ("classic", "hac"):
            fit, seq = session[name], seqs[name]
            k = fit.params.names.index("y")
            out.writerow([name, "y", repr(float(fit.params.values[k])), repr(float(fit.params.se[k])),
                          fit.provenance.nobs, seq])
    with (folder / "results" / "curve-points.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["x", "model", "labbook_entry", "coefficient", "se"])
        out.writerows((i, *p) for i, p in enumerate(points))
    figure, axes = plt.subplots(figsize=(4, 3))
    axes.errorbar(range(len(points)), [p[2] for p in points], yerr=[1.96 * p[3] for p in points], fmt="o")
    axes.plot([i for i, p in enumerate(points) if p[0] == highlight], [p[2] for p in points if p[0] == highlight], "o", color="orange")
    figure.savefig(folder / "results" / "curve.png", dpi=60, metadata={"Software": None})
    plt.close(figure)


@pytest.fixture
def deposits(home, tmp_path):
    """A small project with fits (one undone, kept in the lab book), an inventory declared for its table, figure and
    point index, and a copy whose figure is an older render: (clean, stale)."""
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="classic"))
    s.run(FitEquation("c ~ y", name="hac", cov="hac", hac_lags=4))
    s.run(FitEquation("c ~ y + y[-1]", name="dynamic"))  # undone: its point comes from the lab book's record
    s.undo()
    clean = tmp_path / "deposit"
    clean.mkdir()
    save_project(s, clean / "study")
    from pymetrix_labbook.audit import read_lab_book

    steps = [e for e in read_lab_book(clean / "study.pymx").entries if e.get("event") == "step"]
    seqs = {name: e["seq"] for e in steps for name in e["data"]["writes"]}
    dynamic = steps[-1]["data"]["writes"]["dynamic"]["estimates"]["y"]

    def point(name):
        return (name, seqs[name], float(s[name].params.values[1]), float(s[name].params.se[1]))

    points = [point("classic"), point("hac"), ("dynamic", seqs["dynamic"], *dynamic)]
    _render(clean, s, points, "hac", seqs)
    inventory = Inventory.create(clean / "study.pymx", stage="revised")
    inventory.declare(clean / "results" / "main-table.csv", label="Table 1")
    inventory.declare(clean / "results" / "curve.png", label="Figure 1", points="results/curve-points.csv", term="y")
    inventory.save()
    stale = tmp_path / "deposit-stale"
    shutil.copytree(clean, stale)
    older = tmp_path / "older"
    older.mkdir()
    _render(older, s, [point("classic")], "classic", seqs)  # the figure as first submitted: one point
    shutil.copy(older / "results" / "curve.png", stale / "results" / "curve.png")
    return clean, stale, seqs


def _listing(folder):
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_mtime_ns) for p in folder.rglob("*"))


def test_the_inventory_ties_each_file_to_the_workfile_its_results_and_numbers(deposits):
    clean, _, seqs = deposits
    data = json.loads((clean / INVENTORY).read_text())
    assert data["format"] == "pymetrix-labbook submission" and data["stage"] == "revised"
    assert data["workfile"]["path"] == "study.pymx" and len(data["workfile"]["sha256"]) == 64
    assert len(data["workfile"]["labbook_head"]) == 64
    by_path = {o["path"]: o for o in data["outputs"]}
    assert list(by_path) == ["results/main-table.csv", "results/curve.png", "results/curve-points.csv"]
    table, figure, index = by_path.values()
    assert (table["kind"], table["label"]) == ("table", "Table 1") and table["results"] == ["classic", "hac"]
    assert table["entries"] == [seqs["classic"], seqs["hac"]] and len(table["values"]) == 6  # coefficient, se and N of each row
    assert {v["quantity"] for v in table["values"]} == {"coef", "se", "nobs"}
    assert table["values"][0]["at"] == {"file": "results/main-table.csv", "row": 0, "column": "coefficient"}
    assert figure["kind"] == "figure" and figure["points"] == "results/curve-points.csv" and len(figure["values"]) == 6
    assert figure["results"] == ["classic", "hac", "dynamic"] and figure["entries"] == sorted(seqs.values())
    assert (index["kind"], index["label"]) == ("points", "Figure 1 point index")
    assert all(len(o["sha256"]) == 64 and o["made_by"] == "external" for o in data["outputs"])
    # the archive scope: each item cites the workfile's digest and head, and each fit entry by its hash and term
    from pymetrix_labbook.audit import read_lab_book

    hashes = {e["seq"]: e["hash"] for e in read_lab_book(clean / "study.pymx").entries}
    assert all(o["workfile"] == {"sha256": data["workfile"]["sha256"], "labbook_head": data["workfile"]["labbook_head"]}
               for o in data["outputs"])
    assert figure["citations"] == [{"result": n, "entry": seqs[n], "entry_hash": hashes[seqs[n]], "terms": ["y"]}
                                   for n in ("classic", "hac", "dynamic")]
    assert all(v["entry_hash"] == hashes[v["entry"]] for o in data["outputs"] for v in o["values"])


def test_the_clean_deposit_passes_and_nothing_is_written_into_it(deposits, capsys):
    clean, _, _ = deposits
    before = _listing(clean)
    result = verify_submission(clean)
    assert result.ok and result.complete, result
    assert (result.replay, result.numbers, result.files) == ("verified", "match", "match")
    assert result.headline == "Workfile verified. All 3 publication files and their numbers match the revised submission."
    figure = next(o for o in result.outputs if o.label == "Figure 1")
    assert figure.replayed == 4 and figure.recorded == 2  # the undone fit's point, from the lab book's record
    assert main(["verify-submission", str(clean), "--strict"]) == 0
    assert "Numerical output: match" in capsys.readouterr().out
    assert _listing(clean) == before


def test_a_stale_figure_is_named_by_its_label_and_path(deposits, capsys):
    _, stale, _ = deposits
    result = verify_submission(stale / INVENTORY)
    assert result.headline == STALE
    assert (result.replay, result.numbers, result.files) == ("verified", "match", "differ")
    assert not result.ok and result.workfile.ok  # the workfile verifies; the deposit does not
    assert result.workfile.publication["results/curve.png"] == "differs"
    assert "publication file results/curve.png differs" in result.workfile.strict_problems
    text = str(result)
    assert "Figure 1 (results/curve.png, figure, made outside pymetrix) · file differs" in text
    assert main(["verify-submission", str(stale)]) == 1
    out = capsys.readouterr().out
    assert STALE in out and "results/curve.png" in out


def test_numbers_that_do_not_replay_missing_files_and_no_inventory(deposits, tmp_path):
    clean, _, seqs = deposits
    numbers = tmp_path / "numbers"
    shutil.copytree(clean, numbers)
    data = json.loads((numbers / INVENTORY).read_text())
    data["outputs"][0]["values"][0]["value"] *= 1.01  # the inventory records another coefficient
    (numbers / INVENTORY).write_text(json.dumps(data))
    result = verify_submission(numbers)
    assert result.headline == "Workfile verified. The numbers in Table 1 do not replay from the workfile."
    assert (result.numbers, result.files) == ("differ", "match")
    assert f"classic coef y (entry {seqs['classic']}): replays" in str(result)
    assert result.workfile.publication["results/main-table.csv"] == "numbers differ"

    edited = tmp_path / "edited"  # the table's own cell changed: its bytes and its numbers both differ
    shutil.copytree(clean, edited)
    table = (edited / "results" / "main-table.csv").read_text().splitlines()
    first = table[1].split(",")
    first[3] = "0.5"
    (edited / "results" / "main-table.csv").write_text("\n".join([table[0], ",".join(first), *table[2:]]) + "\n")
    result = verify_submission(edited)
    assert result.headline == "Workfile verified. Table 1 does not match the revised submission."
    assert "results/main-table.csv row 1 hac_se shows 0.5" in str(result)

    missing = tmp_path / "missing"
    shutil.copytree(clean, missing)
    (missing / "results" / "curve.png").unlink()
    result = verify_submission(missing)
    assert result.headline == "Workfile verified. Figure 1 is missing from the revised submission."
    assert result.files == "missing" and main(["verify-submission", str(missing)]) == 1

    bare = tmp_path / "bare"
    bare.mkdir()
    shutil.copy(clean / "study.pymx", bare / "study.pymx")
    result = verify_submission(bare)  # the deposit's one workfile is still checked
    assert result.headline == "Workfile verified. No submission inventory: the publication files are not checked."
    assert main(["verify-submission", str(bare)]) == 1
    assert (result.files, result.numbers) == ("no inventory", "not checked") and not result.ok


def test_a_citation_from_a_coauthor_fork_is_told_apart_by_its_hashes(deposits, tmp_path):
    clean, _, seqs = deposits
    fork = tmp_path / "fork"
    shutil.copytree(clean, fork)
    data = json.loads((fork / INVENTORY).read_text())
    table = data["outputs"][0]
    table["workfile"]["sha256"] = "a" * 64  # the item came from a coauthor's fork of the workfile
    table["values"][0]["entry_hash"] = "b" * 64  # its entry has the same number and name, not the same hash
    (fork / INVENTORY).write_text(json.dumps(data))
    result = verify_submission(fork)
    assert result.headline == "Workfile verified. Table 1 cites another workfile."
    assert result.workfile.publication["results/main-table.csv"] == "cites another workfile" and not result.ok
    text = str(result)
    assert f"classic coef y (entry {seqs['classic']}): cites entry hash bbbbbbbbbbbbbbbb" in text
    data["outputs"][0]["workfile"]["sha256"] = data["workfile"]["sha256"]  # the hash alone tells the fork apart
    (fork / INVENTORY).write_text(json.dumps(data))
    assert verify_submission(fork).headline == "Workfile verified. Table 1 cites another workfile."
    clean_text = str(verify_submission(clean))
    assert f"classic y · entry {seqs['classic']} · hash " in clean_text and "cites workfile " in clean_text


def test_a_workfile_that_is_not_the_one_inventoried(deposits, tmp_path):
    clean, _, _ = deposits
    other = tmp_path / "other"
    shutil.copytree(clean, other)
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="classic"))
    save_project(s, other / "study")
    result = verify_submission(other)
    assert result.replay == "not the inventoried workfile"
    assert result.headline.startswith("Workfile is not the one inventoried.")
    assert not result.ok and "the workfile is not the one inventoried" in result.strict_problems


def test_without_replay_the_numbers_are_compared_with_the_lab_book_and_strict_says_so(deposits, capsys):
    clean, _, _ = deposits
    result = verify_submission(clean, replay=False)
    assert result.ok and result.numbers == "match" and result.replay == "incomplete"
    assert result.headline == ("Workfile record verified, replay not run. All 3 publication files and their numbers "
                               "match the revised submission.")
    assert all(o.replayed == 0 for o in result.outputs)
    assert main(["verify-submission", "--no-replay", "--strict", str(clean)]) == 2
    assert "Strict: not complete: project replay not run" in capsys.readouterr().out


def test_an_inventory_never_reads_outside_the_deposit(deposits, tmp_path):
    clean, _, _ = deposits
    data = json.loads((clean / INVENTORY).read_text())
    data["outputs"].append({"path": "../secret.csv", "kind": "table", "label": "Table 9", "sha256": "0" * 64})
    (clean / INVENTORY).write_text(json.dumps(data))
    result = verify_submission(clean)
    assert "Table 9 names a file outside the deposit." in result.headline and not result.ok


def test_pymetrix_exports_are_inventoried_and_rerun_when_their_bytes_differ(home, tmp_path, capsys):
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="fit"))
    (tmp_path / "results").mkdir()  # the author's own export, before the deposit
    s.run_code("figure_of(fit).save('results/fit.png', dpi=50)")
    deposit = tmp_path / "deposit"
    deposit.mkdir()
    save_project(s, deposit / "study")
    inventory = export_submission(deposit / "study.pymx")
    (output,) = inventory.outputs
    assert (output["path"], output["kind"], output["label"], output["made_by"]) == ("results/fit.png", "figure", "Figure 1", "pymetrix export")
    assert output["results"] == ["fit"] and output["step"]["code"] == "figure_of(fit).save('results/fit.png', dpi=50)"
    assert {(v["quantity"], v.get("term")) for v in output["values"]} >= {("coef", "y"), ("se", "y"), ("nobs", None)}
    assert (deposit / "results" / "fit.png").is_file()
    assert verify_submission(deposit).headline == "Workfile verified. The publication file and its numbers match the submission."

    data = json.loads((deposit / INVENTORY).read_text())  # an inventory written where the bytes came out otherwise
    data["outputs"][0]["sha256"] = "f" * 64
    (deposit / INVENTORY).write_text(json.dumps(data))
    before = _listing(deposit)
    result = verify_submission(deposit)
    assert result.outputs[0].file == "matches rerun" and result.ok, result
    assert _listing(deposit) == before  # the rerun went to a scratch folder
    (deposit / "results" / "fit.png").write_bytes(b"not the figure")
    result = verify_submission(deposit)
    assert result.outputs[0].file == "differs" and result.outputs[0].rerun == "differs"
    assert "rerun differs too" in str(result) and result.headline == "Workfile verified. Figure 1 does not match the submission."
    with pytest.raises(FileExistsError):
        export_submission(deposit / "study.pymx")


def test_declaring_from_the_command_line_and_the_audit_tool(deposits, tmp_path, capsys):
    clean, stale, _ = deposits
    folder = tmp_path / "cli"
    shutil.copytree(clean, folder)
    (folder / INVENTORY).unlink()
    assert main(["submission", str(folder / "study.pymx"), "--stage", "revised", "--no-exports"]) == 0
    assert main(["declare", str(folder), str(folder / "results" / "main-table.csv"), "--label", "Table 1"]) == 0
    assert main(["declare", str(folder), "results/curve.png", "--points", "results/curve-points.csv", "--term", "y",
                 "--column", "coefficient=coef", "--column", "se=se"]) == 0
    out = capsys.readouterr().out
    assert "Declared Table 1: results/main-table.csv (table" in out and "Declared Figure 1: results/curve.png" in out
    assert main(["verify-submission", str(folder), "--strict"]) == 0
    assert main(["declare", str(folder), str(tmp_path / "older" / "results" / "curve.png")]) == 1  # outside the deposit
    assert "is not inside the deposit folder" in capsys.readouterr().err
    (folder / "results" / "other.csv").write_text("x,coefficient\n0,0.5\n")
    with pytest.raises(ValueError, match="no column naming the result"):
        declare_output(folder, "results/other.csv", "table")

    tools = AuditTools(stale / "study.pymx")
    report = tools.verify_submission()  # without the replay (as verify_report), by default
    assert "Workfile record verified, replay not run. Figure 1 does not match the revised submission." in report
    assert "results/curve.png" in report and STALE in tools.verify_submission(replay=True)
    assert "Strict: not complete" in tools.verify_submission(strict=True)


def _full_table(folder, fit, entry, p_value=None):
    """A table with every cell a paper's regression table may show for the y coefficient, and the fit's statistics."""
    row = fit.coefficients().set_index("term").loc["y"]
    stats = fit.stats
    (folder / "results").mkdir(exist_ok=True)
    with (folder / "results" / "full-table.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["model", "term", "coefficient", "se", "t_stat", "p_value", "ci_low", "ci_high", "n", "r2", "adj_r2",
                      "aic", "bic", "loglike", "durbin_watson", "labbook_entry"])
        out.writerow(["fit", "y", *(repr(float(row[c])) for c in ("estimate", "std_error", "statistic")),
                      repr(float(row["p_value"]) if p_value is None else p_value), repr(float(row["ci_low"])),
                      repr(float(row["ci_high"])), fit.provenance.nobs,
                      *(repr(float(stats[k])) for k in ("r2", "r2_adj", "aic", "bic", "loglike", "durbin_watson")), entry])


@pytest.fixture
def full_deposit(home, tmp_path):
    from pymetrix_labbook.audit import read_lab_book

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="fit", cov="hac", hac_lags=4))
    folder = tmp_path / "full"
    folder.mkdir()
    save_project(s, folder / "study")
    entry = next(e["seq"] for e in read_lab_book(folder / "study.pymx").entries if e.get("event") == "step")
    return s, folder, entry


def test_every_recorded_cell_is_checked_t_p_intervals_and_statistics(full_deposit):
    """Issue #88: verify_submission checked only coefficients, standard errors and N; a table's t statistics,
    p-values, confidence intervals and fit statistics (R², adjusted R², AIC, BIC, log-likelihood, Durbin-Watson) are
    now read from its columns and checked against the replay too."""
    s, folder, entry = full_deposit
    _full_table(folder, s["fit"], entry)
    inventory = Inventory.create(folder / "study.pymx")
    inventory.declare(folder / "results" / "full-table.csv", label="Table 1")
    inventory.save()
    values = Inventory.load(folder / INVENTORY).outputs[0]["values"]
    assert [v["quantity"] for v in values] == ["coef", "se", "t", "p", "ci_low", "ci_high", "nobs", "r2", "r2_adj", "aic",
                                               "bic", "loglike", "durbin_watson"]
    assert all(("term" in v) == (v["quantity"] in ("coef", "se", "t", "p", "ci_low", "ci_high")) for v in values)
    result = verify_submission(folder)
    (check,) = result.outputs
    assert result.ok and check.numbers == "match" and check.replayed == 13 and not check.unchecked, str(result)
    # without the replay: the lab book records the coefficient, its standard error and N, which give t; not the rest
    recorded = verify_submission(folder, replay=False)
    (check,) = recorded.outputs
    assert check.recorded == 4 and check.numbers == "incomplete"
    assert {u.split(":")[0] for u in check.unchecked} == {
        f"fit {q} (entry {entry})" for q in ("p y", "ci_low y", "ci_high y", "r2", "r2_adj", "aic", "bic", "loglike",
                                             "durbin_watson")}


def test_a_p_value_the_table_misstates_is_named(full_deposit):
    s, folder, entry = full_deposit
    _full_table(folder, s["fit"], entry, p_value=0.049)  # the table claims significance at 5%
    inventory = Inventory.create(folder / "study.pymx")
    inventory.declare(folder / "results" / "full-table.csv", label="Table 1")
    inventory.save()
    result = verify_submission(folder)
    (check,) = result.outputs
    assert not result.ok and check.numbers == "differ" and "The numbers in Table 1 do not replay" in result.headline
    assert len(check.differing) == 1 and check.differing[0].startswith(f"fit p y (entry {entry}): replays ")


def test_exports_inventory_every_quantity_the_result_has():
    from pymetrix_labbook.submission import QUANTITIES, _result_values

    from pymetrix import Equation

    fit = Equation("c ~ y").fit(Dataset.example("sample_macro"))
    values = _result_values(fit, "fit", 3)
    assert {v["quantity"] for v in values} == set(QUANTITIES) and all(v["entry"] == 3 for v in values)
    by = {(v["quantity"], v.get("term")): v["value"] for v in values}
    table = fit.coefficients().set_index("term")
    assert by[("t", "y")] == pytest.approx(float(table.loc["y", "statistic"]), rel=1e-12)
    assert by[("ci_high", "const")] == pytest.approx(float(table.loc["const", "ci_high"]), rel=1e-12)
    assert by[("r2", None)] == fit.stats["r2"] and by[("nobs", None)] == fit.provenance.nobs
