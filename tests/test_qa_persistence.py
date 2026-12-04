"""Saving fails safely (independent QA of 0.1.0a24, December 2026).

- A project resave whose embedded dataset failed to write had already replaced the .pymx: the project no longer
  opened. The archive is now written to a temporary file beside it, which replaces the project only when complete.
- A forecast round's update wrote its paths before its record: when the record failed, the round reopened with the
  new numbers under the old notes. Both files are now written in full before either replaces the round's, and the
  record names the paths file it goes with (a SHA-256), so a round left half-replaced is reported, not read.
- "Forecast March" and "Forecast_March" share a file: a save of one reported success without saving it, and with
  overwrite replaced the other. A name whose file holds another round is now refused, and loading checks the name.
"""

import json
import warnings
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from pymetrix import VAR, Dataset  # noqa: E402
from pymetrix.commands import Session, load_project, save_project  # noqa: E402
from pymetrix.errors import DataError, NotFoundError  # noqa: E402
from pymetrix.forecasting import ForecastRound, ForecastStore  # noqa: E402


class Refused(OSError):
    pass


def test_a_failed_project_resave_keeps_the_last_copy(tmp_path, monkeypatch):
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    path = save_project(s, tmp_path / "p.pymx")
    before = path.read_bytes()
    s.objects["more"] = Dataset.example("sample_macro").with_series(z="y*2")

    import pymetrix.io.parquet as parquet

    def fail(*args, **kwargs):
        raise Refused("the disk is full")

    monkeypatch.setattr(parquet, "write_parquet", fail)
    with pytest.raises(Refused):
        save_project(s, path)
    monkeypatch.undo()
    assert path.read_bytes() == before  # the previous copy, untouched
    assert "data" in load_project(path).objects
    assert [p.name for p in tmp_path.iterdir()] == ["p.pymx"]  # nothing left behind


@pytest.fixture(scope="module")
def rnd():
    data = Dataset.example("sample_macro").with_series(ly="100*log(y)", lc="100*log(c)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        var = VAR(["ly", "lc"], lags=2).fit(data, span=(None, "2022Q4"))
        return ForecastRound.from_forecast("r", var.forecast(data, ("2023Q1", "2024Q4")), data=data, notes="baseline")


@pytest.mark.parametrize("failing", ["record", "paths"])
def test_a_failed_round_update_keeps_the_round_as_it_was(rnd, tmp_path, monkeypatch, failing):
    store = ForecastStore(tmp_path)
    store.save(rnd)
    revised = replace(rnd, paths=rnd.paths + 1.0, notes="revised after the March data")
    if failing == "record":
        real = Path.write_text

        def fail(self, *args, **kwargs):
            if self.name.endswith(".json.tmp"):
                raise Refused("the disk is full")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail)
    else:
        def fail(*args, **kwargs):
            raise Refused("the disk is full")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    with pytest.raises(Refused):
        store.save(revised, overwrite=True)
    monkeypatch.undo()
    back = store.load("r")
    assert back.notes == "baseline"
    pd.testing.assert_frame_equal(back.paths, rnd.paths, check_freq=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.json", "r.parquet"]


def test_a_round_left_half_replaced_is_reported(rnd, tmp_path):
    store = ForecastStore(tmp_path)
    store.save(rnd)
    replace_paths = replace(rnd, name="other", paths=rnd.paths + 1.0)
    store.save(replace_paths)
    (tmp_path / "r.parquet").write_bytes((tmp_path / "other.parquet").read_bytes())  # paths without their record
    with pytest.raises(DataError, match="incomplete"):
        store.load("r")


def test_names_that_share_a_file_cannot_both_be_saved(rnd, tmp_path):
    store = ForecastStore(tmp_path)
    store.save(replace(rnd, name="Forecast March"))
    other = replace(rnd, name="Forecast_March", notes="another round")
    for overwrite in (False, True):
        with pytest.raises(FileExistsError, match="'Forecast March' .* same file name as 'Forecast_March'"):
            store.save(other, overwrite=overwrite)
    same_numbers = replace(rnd, name="Forecast_March")  # identical content: still not saved silently
    with pytest.raises(FileExistsError):
        store.save(same_numbers)
    assert store.names() == ["Forecast March"]
    assert store.load("Forecast March").notes == "baseline"
    with pytest.raises(NotFoundError, match="its file holds 'Forecast March'"):
        store.load("Forecast_March")


def test_a_round_saved_before_has_no_hash_and_loads(rnd, tmp_path):
    store = ForecastStore(tmp_path)
    store.save(rnd)
    record = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    del record["paths_sha256"]
    (tmp_path / "r.json").write_text(json.dumps(record), encoding="utf-8")
    assert store.load("r").notes == "baseline"
    store.save(store.load("r"))  # the same round again
