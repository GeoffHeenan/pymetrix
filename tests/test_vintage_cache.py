"""ALFRED's answers kept on disk (read_vintages' cache): reused, refreshed or turned off, never holding the key, and
said in the provenance of what is made from a cached copy; several series read in one call, with a pause between
requests. From the recorded response: never the network."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from pymetrix import connectors, vintages
from pymetrix.vintages import read_vintages, revision_analysis, vintage_cache_dir

FIXTURES = Path(__file__).parent / "fixtures" / "connectors"
KEY = "cachekey0123456789abcdef01234567"


@pytest.fixture()
def alfred(monkeypatch, tmp_path):
    """ALFRED answered from the recorded response (for any series, echoing the key once); the URLs asked for; pauses."""
    from pymetrix.ext import connectors as ext

    asked: list[str] = []
    body = json.loads((FIXTURES / "alfred_gdpc1.json").read_text(encoding="utf-8"))
    body["notes"] = f"requested with api_key={KEY}"  # a provider that echoes the key: never kept

    def fake(url: str) -> bytes:
        asked.append(url)
        assert "api.stlouisfed.org/fred/series/observations?series_id=" in url
        return json.dumps(body).encode()

    slept: list[float] = []
    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setattr(vintages.time, "sleep", slept.append)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", KEY)
    yield asked, slept
    connectors.set_api_key("fred", None)
    connectors.configure_cache(enabled=True)


def _files():
    folder = vintage_cache_dir()
    return sorted(folder.glob("*.json")) if folder.exists() else []


def test_a_cached_copy_is_used_and_said_to_be(alfred):
    asked, _ = alfred
    first = read_vintages("GDPC1")
    assert len(asked) == 1 and not first.cached and len(_files()) == 1
    assert vintage_cache_dir().parts[-3:] == ("home", "cache", "alfred")
    again = read_vintages("GDPC1")
    assert len(asked) == 1  # not asked again
    pd.testing.assert_frame_equal(again.values, first.values)
    assert again.retrieved == first.retrieved and f"fetched {first.retrieved}" in again.cached
    # the record of what is made from it: a cached copy, and when it was fetched
    prov = revision_analysis(again, releases=2).provenance
    assert f"fetched {first.retrieved}" in prov.spec["cached"]
    assert "cached" not in revision_analysis(first, releases=2).provenance.spec
    # never the key: not in the copy, its name or what it records of the request
    text = _files()[0].read_text(encoding="utf-8")
    assert KEY not in text and KEY not in _files()[0].name and "api_key" not in json.loads(text)["request"]
    assert KEY not in again.cached and KEY not in again.source


def test_refresh_and_turning_the_cache_off(alfred):
    asked, _ = alfred
    read_vintages("GDPC1")
    read_vintages("GDPC1", refresh=True)
    assert len(asked) == 2  # asked again, and the copy replaced
    for f in _files():
        f.unlink()
    table = read_vintages("GDPC1", cache=False)
    assert len(asked) == 3 and not _files() and not table.cached  # neither read nor written
    connectors.configure_cache(enabled=False)  # off for the session
    read_vintages("GDPC1")
    read_vintages("GDPC1")
    assert len(asked) == 5 and not _files()


def test_how_long_a_copy_is_used(alfred):
    asked, _ = alfred
    read_vintages("GDPC1")
    read_vintages("GDPC1", vintages=["2019-08-01", "2019-12-31"])  # vintages all past when fetched
    assert len(asked) == 2 and len(_files()) == 2

    def age(days):
        for f in _files():
            entry = json.loads(f.read_text(encoding="utf-8"))
            entry["fetched"] = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
            f.write_text(json.dumps(entry), encoding="utf-8")

    age(0.5)
    read_vintages("GDPC1")
    assert len(asked) == 2  # every vintage: kept for a day
    age(3)
    read_vintages("GDPC1", vintages=["2019-08-01", "2019-12-31"])
    assert len(asked) == 2  # past vintages do not change: kept for good
    read_vintages("GDPC1")
    assert len(asked) == 3  # a new vintage may have come out


def test_several_series_in_one_call(alfred):
    asked, slept = alfred
    tables = read_vintages(["GDPC1", "PAYEMS"], vintages=["2019-08-01", "2019-12-31"])
    assert list(tables) == ["gdpc1", "payems"] and all(t.values.shape[1] == 2 for t in tables.values())
    assert ["series_id=GDPC1" in asked[0], "series_id=PAYEMS" in asked[1]] == [True, True]
    assert slept == [vintages.PAUSE]  # a pause between the two requests
    again = read_vintages(["GDPC1", "PAYEMS"], vintages=["2019-08-01", "2019-12-31"])
    assert len(asked) == 2 and slept == [vintages.PAUSE] and all(t.cached for t in again.values())  # both cached: no pause
    with pytest.raises(ValueError, match="given twice"):
        read_vintages(["GDPC1", "gdpc1"])
