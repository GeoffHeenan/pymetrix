"""The GDP nowcast demo (pymetrix.demo("gdp_nowcast")): built offline from the bundled FRED and ALFRED snapshots, with
the numbers its windows show, the vintages checked against the snapshots, and its live version built from a stand-in
for FRED and ALFRED."""

import socket

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

IDS = ["payems", "indpro", "rsafs", "houst", "pcec96"]


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def built():
    """The demo, built once for the tests that only read it (it estimates, tracks and backtests: a few seconds)."""
    return demo("gdp_nowcast")


def _archive():
    from pymetrix.demos import _gdp_nowcast  # noqa: F401 - the module is pymetrix.demos
    from pymetrix.vintage_files import read_vintage_file

    import importlib

    return read_vintage_file(importlib.import_module("pymetrix.demos").us_vintages_file())


def test_the_snapshots_are_the_connectors_reads_and_the_vintages_hold_them():
    monthly, gdp = Dataset.example("us_activity"), Dataset.example("us_gdp")
    assert monthly.names == IDS and gdp.names == ["gdpc1"]
    assert monthly.frame.index.freqstr.startswith("M") and gdp.frame.index.freqstr.startswith("Q")
    assert str(monthly.frame.index[0]) == "1999-01" and str(gdp.frame.index[0]) == "1999Q1"
    assert str(gdp.frame["gdpc1"].last_valid_index()) == "2025Q2"  # the advance estimate, out that day
    for data in (monthly, gdp):
        assert data.meta.extra["vintage"] == "2025-07-30"
        assert "Public Domain" in data.meta.license or "public domain" in data.meta.license
        assert all(v.source_key == v.label for v in data.variables.values())  # each series' FRED ID
    archive = _archive()
    assert sorted(archive) == sorted([*IDS, "gdpc1"])
    for data in (monthly, gdp):  # the vintage file, as of the day, is the snapshot
        known = archive.as_of("2025-07-30", series=data.names).frame[data.names].reindex(data.frame.index)
        assert np.allclose(known.to_numpy(float), data.frame.to_numpy(float), equal_nan=True)
