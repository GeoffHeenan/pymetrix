"""Forecasts shown and reported with what they mean (QA review, December 2026).

Three cases found:

- A forecast round added to the report outline (Add result to report) gave its paths and graph only: an HTML export
  mentioned two adjustments but not the reason shown in the round's Judgement tab. A round now adds its judgement
  (and conditions) with them, and the outline names the sections.
- A VECM forecast showed lower and upper columns without their coverage or that they reflect the shocks only, and
  the Forecast command's help promised ``{var}_se`` columns it did not have. The coverage is recorded (also when
  left at its default), the standard errors are there, and the table and graph say "80% prediction intervals ·
  shock uncertainty only".
- A Bayesian VAR's conditional forecast with every variable pinned by exact conditions and ``draws=1`` gave the
  paths but NaN standard errors and warnings. Values fixed by exact conditions have no uncertainty; one draw
  cannot measure it elsewhere, so that is refused.
"""

import warnings
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest
from scipy import stats

pytest.importorskip("statsmodels")

from pymetrix import VAR, Bayes, Dataset, Minnesota, Report  # noqa: E402
from pymetrix.commands import AdjustRound, FitVAR, FitVECM, Forecast, MakeRound, Session  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.views import view  # noqa: E402

REASON = "port strike"


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], False

    def handle_starttag(self, tag, attrs):
        self.skip = self.skip or tag in ("style", "script")

    def handle_endtag(self, tag):
        if tag in ("style", "script"):
            self.skip = False

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _text(path):
    parser = _Text()
    parser.feed(path.read_text(encoding="utf-8"))
    return " ".join(" ".join(parser.parts).split())


@pytest.fixture(autouse=True)
def _config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


@pytest.fixture
def round_session():
    """The QA fixture: a VAR of output and investment growth, its forecast as a round, judgement with a reason."""
    session = Session()
    session.objects["data"] = Dataset.example("sample_macro").derive(dly="100*dlog(y)", dli="100*dlog(i)")
    session.run(FitVAR("dly, dli", lags="1"))
    session.run(Forecast("var", "2025Q1", "2026Q4"))
    session.run(MakeRound("forecast", "Baseline"))
    session.run(AdjustRound("forecast_round", "dly", "2025Q1=-0.3, 2025Q2=-0.1", REASON))
    return session


def test_round_added_to_outline_reports_its_judgement(round_session, tmp_path):
    from pymetrix.commands.report import ExportReport

    round_session.add_to_report("forecast_round")
    path = tmp_path / "outline.html"
    round_session.run(ExportReport.from_outline(round_session, path=str(path), title="Forecast handoff"))
    text = _text(path)
    assert REASON in text and "Judgement in Baseline" in text
    direct = _text(Report("Round").add(round_session["forecast_round"]).save(tmp_path / "direct.html"))
    assert REASON in direct


def test_round_defaults_are_named(round_session):
    from pymetrix.views import report_defaults

    rnd = round_session["forecast_round"]
    defaults = report_defaults(rnd)
    assert defaults[0] == "Paths" and "Judgement" in defaults and defaults[-1] == "Judgement"
    unadjusted = round_session["forecast_round"].__class__.from_forecast("Plain", round_session["forecast"])
    assert "Judgement" not in report_defaults(unadjusted)
    assert report_defaults(round_session["var"])[0] == "Summary"  # other results: the summary and graph, as before
    from pymetrix.ui.report_qt import _describe

    item = round_session.add_to_report("forecast_round")
    assert _describe(item, rnd) == "forecast_round (paths, graph and judgement)" or \
        _describe(item, rnd) == "forecast_round (paths and judgement)"  # no graph without matplotlib
    assert _describe(item) == "forecast_round (summary and graph)"


def _cointegrated():
    """The QA fixture: consumption and income cointegrated with slope 1.2."""
    rng = np.random.default_rng(12)
    shocks = rng.multivariate_normal([0, 0], [[.20, .04], [.04, .16]], size=512)
    alpha, beta = np.array([-.32, .08]), np.array([1., -1.2])
    gamma = np.array([[.15, -.03], [.08, .10]])
    levels, delta = np.zeros_like(shocks), np.zeros(2)
    for t in range(1, len(shocks)):
        delta = alpha * (beta @ levels[t - 1]) + gamma @ delta + shocks[t]
        levels[t] = levels[t - 1] + delta
    index = pd.period_range("1890Q1", periods=512, freq="Q", name="time")
    return pd.DataFrame(levels, index=index, columns=["consumption", "income"])


@pytest.fixture(scope="module")
def vecm_session():
    data = _cointegrated()
    session = Session()
    session.objects["data"] = Dataset.from_frame(data)
    cutoff = len(data) - 12
    session.run(FitVECM("consumption, income", end=str(data.index[cutoff - 1])))
    session.run(Forecast("vecm", str(data.index[cutoff]), str(data.index[-1]), coverage=0.8))
    return session


def test_vecm_forecast_has_standard_errors_and_coverage(vecm_session):
    out = vecm_session["forecast"]
    frame = out.frame
    z = stats.norm.ppf(0.9)
    for v in ("consumption", "income"):
        assert f"{v}_se" in frame.columns
        np.testing.assert_allclose(frame[f"{v}_se"], (frame[f"{v}_upper"] - frame[f"{v}_lower"]) / (2 * z), rtol=1e-10)
        np.testing.assert_allclose(frame[f"{v}_upper"], frame[v] + z * frame[f"{v}_se"], rtol=1e-10)
        assert (np.diff(frame[f"{v}_se"]) > 0).all()  # uncertainty grows with the horizon
    assert out.record["coverage"] == 0.8
    fit = vecm_session["vecm"]
    defaulted = fit.forecast(vecm_session["data"], (str(frame.index[0]), str(frame.index[-1])))
    assert defaulted.record["coverage"] == 0.95  # recorded when left at its default too


def test_vecm_forecast_says_what_its_intervals_are(vecm_session, tmp_path):
    out = vecm_session["forecast"]
    line = "80% prediction intervals · shock uncertainty only"
    assert view(out, "Data").title.startswith(line)
    text = _text(Report("VECM forecast").add(out).save(tmp_path / "vecm.html"))
    assert line in text
    from pymetrix.views import view_sections

    graph = dict(view_sections(out)).get("Graph")
    if graph is not None:
        assert graph.subtitle == line


def test_var_forecast_says_what_its_intervals_are():
    data = Dataset.example("sample_macro")
    out = VAR(["c", "y"], lags=1).fit(data).forecast(data, ("2025Q1", "2025Q4"), coverage=0.9)
    assert view(out, "Data").title.startswith("90% prediction intervals · shock uncertainty only")
    assert "prediction intervals" not in view(data, "Data").title  # data are not forecasts


@pytest.fixture(scope="module")
def bvar():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return VAR(["c", "y", "i"], lags=2).fit(Dataset.example("sample_macro"), method=Bayes(prior=Minnesota(), draws=50))


def test_one_draw_fully_pinned_has_zero_uncertainty(bvar):
    data = Dataset.example("sample_macro")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no degrees-of-freedom warnings
        out = bvar.conditional_forecast(data, ("2025Q1", "2025Q4"), {"c": 450.0, "y": 590.0, "i": 64.0}, draws=1).frame
    assert out[["c", "y", "i"]].to_numpy() == pytest.approx(np.tile([450.0, 590.0, 64.0], (4, 1)))
    se = out[["c_se", "y_se", "i_se"]].to_numpy()
    assert np.isfinite(se).all() and (se == 0).all()
    assert (out["y_lower"] == out["y"]).all() and (out["y_upper"] == out["y"]).all()


def test_one_draw_with_free_values_is_refused(bvar):
    data = Dataset.example("sample_macro")
    with pytest.raises(SpecificationError, match="at least 2"):
        bvar.conditional_forecast(data, ("2025Q1", "2025Q4"), {"y": {"2025Q1": 595.0}}, draws=1)
    with pytest.raises(SpecificationError, match="at least 2"):
        bvar.forecast(data, ("2025Q1", "2025Q4"), draws=1)
    many = bvar.conditional_forecast(data, ("2025Q1", "2025Q4"), {"y": {"2025Q1": 595.0}}, draws=20).frame
    assert many["y_se"].iloc[0] == 0 and (many["y_se"].iloc[1:] > 0).all() and (many["c_se"] > 0).all()


def test_round_window_offers_its_judgement(round_session):
    widgets = pytest.importorskip("PySide6.QtWidgets")
    widgets.QApplication.instance() or widgets.QApplication([])
    from pymetrix.ui.qt import object_view

    shown = object_view(round_session["forecast_round"], add_to_report=lambda tab: None)
    assert shown.add_result_to_report.text() == "Add forecast round with judgement"
    assert "judgement" in shown.add_result_to_report.toolTip()
