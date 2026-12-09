"""Extension API 1.15: ``open_archive``, so a plugin opens a project as pymetrix does (pymetrix-labbook), and the
trading calendar (``pymetrix._calendar``'s trading-day functions), so pymetrix-finance need not keep its own copy."""

from __future__ import annotations

import zipfile

import pytest

from pymetrix.errors import SpecificationError


def test_the_version_and_open_archive():
    from pymetrix import _archive
    from pymetrix import extension as ext
    from pymetrix.plugins import API

    assert tuple(map(int, API.split("."))) >= (1, 15)
    assert ext.open_archive is _archive.open_archive and "open_archive" in ext.__all__


@pytest.mark.parametrize("name", ["../escape.txt", "data/../../escape.txt", "/etc/escape.txt", "C:/escape.txt",
                                  "attachments\\..\\..\\escape.txt"])
def test_a_path_outside_the_archive_is_refused(tmp_path, name):
    from pymetrix.commands import Session, load_project, save_project
    from pymetrix.data import Dataset
    from pymetrix.extension import open_archive

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    good = save_project(s, tmp_path / "good.pymx")
    bad = tmp_path / "bad.pymx"
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(bad, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr(name, b"no")
    with open_archive(good) as z:
        assert "manifest.json" in z.namelist()
    with pytest.raises(SpecificationError, match="outside the archive"):
        open_archive(bad)
    with pytest.raises(SpecificationError, match="outside the archive"):
        load_project(bad)
    for ok in ("a..b/c.txt", "data/..x", "notes/v1.0..2.txt"):  # dots in a name are not a way out
        from pymetrix._archive import _escapes

        assert not _escapes(ok)


# -- the trading calendar -------------------------------------------------------------------------------------------------

CALENDAR = {"trading_calendar": "trading_calendar", "on_trading_calendar": "on_trading_calendar",
            "next_trading_days": "next_trading_days", "holiday_dates": "holiday_dates", "weekdays_only": "weekdays_only"}


def test_the_calendar_names_are_the_cores():
    from pymetrix import _calendar
    from pymetrix import extension as ext

    for name, attr in CALENDAR.items():
        assert getattr(ext, name) is getattr(_calendar, attr), name
        assert name in ext.__all__


def test_the_calendar_works_as_a_plugin_uses_it():
    import pandas as pd
    from pandas.tseries.holiday import USFederalHolidayCalendar

    from pymetrix.extension import holiday_dates, next_trading_days, on_trading_calendar, trading_calendar, weekdays_only

    days = pd.period_range("2024-12-20", "2025-01-03", freq="D")
    days = days[days.day_of_week < 5]
    shut = [pd.Period(d, "D") for d in ("2024-12-25", "2025-01-01")]  # no data on the holidays
    x = pd.Series(range(len(days)), index=days, dtype=float).drop([*shut, pd.Period("2024-12-30", "D")])
    closed = holiday_dates(USFederalHolidayCalendar(), "2024-12-01", "2025-01-31")
    assert closed == ("2024-12-25", "2025-01-01", "2025-01-20")
    assert weekdays_only(x.index)
    grid = trading_calendar(x.index, closed)
    assert pd.Period("2024-12-25", "D") not in grid and pd.Period("2024-12-28", "D") not in grid
    on = on_trading_calendar(x, closed)
    assert pd.isna(on[pd.Period("2024-12-30", "D")]) and len(on) == len(grid)  # a missing trading day: a blank
    assert [str(p) for p in next_trading_days(x.index[-1], 3, x.index, ("2025-01-07",))] == ["2025-01-06", "2025-01-08", "2025-01-09"]


def test_pymetrix_finance_uses_the_export():
    """pymetrix-finance counts trading days with pymetrix's calendar, not a copy of its own (it kept one while its
    floor, pymetrix 0.1.0a25, had no public name for it)."""
    realized = pytest.importorskip("pymetrix_finance.realized")
    from pymetrix import extension as ext

    for name in ("holiday_dates", "trading_calendar", "on_trading_calendar", "next_trading_days"):
        assert getattr(realized, name) is getattr(ext, name), name
