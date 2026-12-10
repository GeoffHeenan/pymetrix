"""The workbook-to-forecast walkthrough's hand-offs (independent QA of 0.1.0a24, December 2026).

- Make round started on the original workbook and accepted its 100 historical quarters as a round: it now starts on
  the newest forecast, shows the periods the round will hold, and refuses data with nothing after the data's end.
- Fan chart opened on Backtest with OK enabled and no backtest chosen: it now starts on the forecast's own standard
  errors when it has them, and with Backtest chosen OK waits for one.
- A data check that found a missing quarter offered no next step: its Next menu now opens the source dataset and runs
  the checks again.
"""

import warnings

import pytest

pytest.importorskip("statsmodels")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from pymetrix import VAR, Dataset  # noqa: E402
from pymetrix.commands import CheckData, MakeRound, Session  # noqa: E402
from pymetrix.commands.forecasting import MakeFanChart  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def session():
    s = Session()
    data = Dataset.example("sample_macro").with_series(ly="100*log(y)", lc="100*log(c)")
    s.objects["data"] = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        var = VAR(["ly", "lc"], lags=2).fit(data, span=(None, "2022Q4"))
        s.objects["var"] = var
        s.objects["fc"] = var.forecast(data, ("2025Q1", "2026Q4"))
    return s


def _ok(dialog):
    return dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok)


def test_make_round_starts_on_the_forecast_and_shows_its_periods(app, session):
    from pymetrix.ui.qt import command_dialog

    dialog = command_dialog(MakeRound, session)
    assert dialog.editors["forecast"].get() == "fc"  # not the workbook
    preview = MakeRound("fc", "r").preview_rows(session)
    assert preview["ok"] and preview["summary"] == "The round will hold 8 periods, 2025Q1 to 2026Q4."
    assert ["Last observed data", "2024Q4"] in preview["rows"]  # the cutoff of the data given (two variables kept)
    # fc was placed in the session, so nothing records the data it used: the dialog leaves Data unset and says so
    assert dialog.editors["data"].get() == "" and "is not recorded" in dialog.field_notes["data"].text()


def test_make_round_refuses_history(session):
    history = MakeRound("data", "r", data="data")
    assert any("the data the forecast used" in p for p in history.validate(session))
    assert not history.preview_rows(session)["ok"]
    session.objects["workbook"] = session["data"]  # the same data under another name
    assert any("not a forecast" in p for p in MakeRound("workbook", "r", data="data").validate(session))
    assert MakeRound("fc", "r").validate(session) == []
    session.objects["copy"] = session["data"].select()  # another dataset: allowed, with a warning in the preview
    copy = MakeRound("copy", "r", data="data").preview_rows(session)
    assert copy["ok"] and "check it is a forecast" in copy["summary"]


def test_fan_chart_starts_on_the_forecasts_own_errors(app, session):
    from pymetrix.ui.qt import command_dialog

    dialog = command_dialog(MakeFanChart, session)
    assert dialog.editors["forecast"].get() == "fc"
    assert dialog.editors["uncertainty_from"].get() == "forecast"
    assert _ok(dialog).isEnabled()


def test_fan_chart_with_backtest_waits_for_one(app, session):
    from pymetrix.ui.qt import command_dialog

    dialog = command_dialog(MakeFanChart, session)
    dialog.editors["uncertainty_from"].set("backtest")  # the form refreshes as a field changes
    assert not _ok(dialog).isEnabled()  # no backtest chosen (there is none)


def test_next_menu_suggestions_but_not_on_a_reopened_step(app, session):
    from pymetrix.ui.next_steps import prefilled
    from pymetrix.ui.qt import command_dialog

    from_next = command_dialog(MakeFanChart, session, initial=prefilled(MakeFanChart, forecast="fc"))
    assert from_next.editors["uncertainty_from"].get() == "forecast"  # suggested
    saved = MakeFanChart("fc", uncertainty_from="backtest", backtest="bt")
    reopened = command_dialog(MakeFanChart, session, initial=saved)
    assert reopened.editors["uncertainty_from"].get() == "backtest"  # as it was recorded


def test_a_data_check_leads_back_to_its_source(session):
    from pymetrix.ui.next_steps import source_steps

    session.run(CheckData("data"))
    steps = source_steps(session, "checks")
    assert [label for label, _, _ in steps] == ["Open source dataset", "Run checks again"]
    assert steps[0][2] == "data" and steps[1][2] == CheckData("data")
    assert source_steps(session, "fc") == []
