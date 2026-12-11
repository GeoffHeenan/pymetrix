"""Weak instruments and nonconvergence where a reader looks: an IV fit whose first stage says its instruments are
weak carries a result caution (summary, Problems, reports, the window), by the criterion that fits its covariance
and instruments; a forecast from a fit that did not converge says so above every view of its window; and a report
that takes only a chart or a secondary table of a result still says the result's cautions, once."""

import os

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pymetrix import IV, Dataset, Equation
from pymetrix.commands import ExportReport, FitEquation, Session
from pymetrix.estimation.fitted import MONTIEL_OLEA_PFLUEGER, STAIGER_STOCK, WEAK_INSTRUMENTS
from pymetrix.metadata import NOT_CONVERGED, is_result_caution, result_cautions
from pymetrix.report import Report

N = 200


def _iv_data(seed: int = 5) -> Dataset:
    """y = 1 + 2 x + u with x endogenous (v correlated with u); xw's instrument z is weak, xs's strong; x2w and x2s a
    second endogenous regressor, on z2."""
    rng = np.random.default_rng(seed)
    z, z2, z3 = rng.normal(size=(3, N))
    u = rng.normal(size=N)
    v, v2 = 0.8 * u + 0.6 * rng.normal(size=N), 0.5 * u + 0.8 * rng.normal(size=N)
    xw, xs = 0.05 * z + v, z + v
    x2s, x2w = z2 + 0.5 * z3 + v2, 0.03 * z2 + v2
    frame = pd.DataFrame({"yw": 1 + 2 * xw + u, "ys": 1 + 2 * xs + u, "xw": xw, "xs": xs, "z": z, "z2": z2, "z3": z3,
                          "x2s": x2s, "x2w": x2w, "y2s": 1 + xs + x2s + u, "y2w": 1 + xs + x2w + u},
                         index=pd.period_range("1960Q1", periods=N, freq="Q"))
    return Dataset.from_frame(frame)


def _weak(cautions):
    return [c for c in cautions if c.startswith(WEAK_INSTRUMENTS)]


# P2a: weak instruments


def test_a_weak_classic_iv_fit_is_cautioned_with_its_first_stage_f_and_the_robust_tests():
    data = _iv_data()
    weak = Equation("yw ~ xw").fit(data, method=IV(endog=["xw"], instruments=["z"]))
    f = data.frame
    first = sm.OLS(f["xw"], sm.add_constant(f[["z"]])).fit()
    assert weak.extra["first_stage_F"]["xw"] == pytest.approx(first.fvalue) and first.fvalue < STAIGER_STOCK
    (caution,) = _weak(result_cautions(weak))
    # one endogenous regressor: the Cragg-Donald F is the first-stage F, against Stock and Yogo's 10% maximal size
    assert f"Cragg-Donald Wald F is {first.fvalue:.2f}, below 16.38" in caution and "Stock-Yogo" in caution
    assert "homoskedastic" in caution
    assert "Anderson-Rubin" in caution and "anderson_rubin" in caution and "Weak-instrument tests" in caution
    assert is_result_caution(f"weak: {caution}")
    assert caution in weak.summary().notes and caution in str(weak)  # in the printed summary, first
    assert weak.summary().notes[0] == caution
    strong = Equation("ys ~ xs").fit(data, method=IV(endog=["xs"], instruments=["z"]))
    assert strong.extra["first_stage_F"]["xs"] > 100 and result_cautions(strong) == ()
    assert "Weak instruments" not in str(strong)


def test_a_robust_iv_fit_is_judged_by_the_effective_f_against_montiel_olea_pflueger():
    data = _iv_data()
    f = data.frame
    weak = Equation("yw ~ xw").fit(data, method=IV(endog=["xw"], instruments=["z"], cov="white"))
    # one instrument: the effective F is the robust (HC1) Wald statistic of the instrument in the first stage
    first = sm.OLS(f["xw"], sm.add_constant(f[["z"]])).fit(cov_type="HC1")
    assert weak.extra["effective_first_stage_F"]["xw"] == pytest.approx(first.tvalues["z"] ** 2, rel=1e-10)
    (caution,) = _weak(result_cautions(weak))
    assert "effective first-stage F (Montiel Olea-Pflueger)" in caution and f"{MONTIEL_OLEA_PFLUEGER:g}" in caution
    assert "heteroskedasticity-robust" in caution and "Anderson-Rubin" in caution
    assert any(n.startswith("Effective first-stage F (xw)") for n in weak.summary().notes)
    strong = Equation("ys ~ xs").fit(data, method=IV(endog=["xs"], instruments=["z"], cov="white"))
    assert strong.extra["effective_first_stage_F"]["xs"] > MONTIEL_OLEA_PFLUEGER and result_cautions(strong) == ()


def test_the_montiel_olea_pflueger_cut_off_is_their_published_critical_value():
    """23.1 is Montiel Olea and Pflueger's (2013) simplified, conservative critical value (K_eff = 1) for a 5% test that
    the worst-case bias exceeds tau = 10% of the benchmark: the 95% quantile of a noncentral chi-squared with one
    degree of freedom and noncentrality 1 / tau (23.1085; their table gives 23.109)."""
    from scipy.stats import ncx2

    assert MONTIEL_OLEA_PFLUEGER == pytest.approx(ncx2.ppf(0.95, 1, 1 / 0.10), abs=0.01)


def test_the_effective_f_with_several_instruments_under_a_robust_covariance():
    """pi' Z'Z pi / tr(V_pi Z'Z), V_pi the HC1 covariance of the first stage's coefficients on the (partialled)
    excluded instruments, as Montiel Olea and Pflueger define the effective F."""
    from pymetrix.estimation.methods import _effective_first_stage

    data = _iv_data()
    f = data.frame
    const = np.ones((N, 1))
    Z = f[["z", "z2"]].to_numpy()
    first = sm.OLS(f["xw"], sm.add_constant(f[["z", "z2"]])).fit(cov_type="HC1")
    pi, V = first.params[["z", "z2"]].to_numpy(), first.cov_params().loc[["z", "z2"], ["z", "z2"]].to_numpy()
    zc = Z - Z.mean(axis=0)
    zz = zc.T @ zc
    expected = float(pi @ zz @ pi / np.trace(V @ zz))
    found = _effective_first_stage("white", f["xw"].to_numpy(), const, Z, N - 3, {})
    assert found == pytest.approx(expected, rel=1e-8)


def test_the_effective_f_is_the_classic_f_under_a_classic_covariance():
    from pymetrix.estimation.methods import _effective_first_stage

    data = _iv_data()
    f = data.frame
    const = np.ones((N, 1))
    Z = f[["z", "z2"]].to_numpy()
    restricted = sm.OLS(f["xw"], const).fit()
    unrestricted = sm.OLS(f["xw"], sm.add_constant(f[["z", "z2"]])).fit()
    classic = ((restricted.ssr - unrestricted.ssr) / 2) / (unrestricted.ssr / unrestricted.df_resid)
    found = _effective_first_stage("classic", f["xw"].to_numpy(), const, Z, N - 3, {})
    assert found == pytest.approx(classic, rel=1e-10)


def test_a_clustered_or_hac_fit_with_strong_instruments_is_not_cautioned_and_a_weak_one_is():
    from pymetrix.estimation.covariance import Cluster

    data = _iv_data()
    frame = data.frame.assign(g=np.repeat(np.arange(20), N // 20))
    clustered = Dataset.from_frame(frame)
    for d, cov in ((data, "hac"), (clustered, Cluster("g"))):
        assert result_cautions(Equation("ys ~ xs").fit(d, method=IV(endog=["xs"], instruments=["z"], cov=cov))) == ()
        weak = Equation("yw ~ xw").fit(d, method=IV(endog=["xw"], instruments=["z"], cov=cov))
        (caution,) = _weak(result_cautions(weak))
        assert ("clustered" if isinstance(cov, Cluster) else "HAC") in caution


def test_several_endogenous_regressors_are_cautioned_by_the_cragg_donald_f():
    data = _iv_data()
    weak = Equation("y2w ~ xs + x2w").fit(data, method=IV(endog=["xs", "x2w"], instruments=["z", "z2", "z3"]))
    (caution,) = _weak(result_cautions(weak))
    # joint identification: the Cragg-Donald F (not each regressor's F) against Stock-Yogo for 2 regressors, 3 instruments
    assert f"Cragg-Donald Wald F is {weak.extra['cragg_donald_F']:.2f}, below 13.43" in caution
    assert weak.extra["cragg_donald_F"] <= min(weak.extra["first_stage_F"].values())
    strong = Equation("y2s ~ xs + x2s").fit(data, method=IV(endog=["xs", "x2s"], instruments=["z", "z2", "z3"]))
    assert min(strong.extra["first_stage_F"].values()) > STAIGER_STOCK and result_cautions(strong) == ()


def test_a_wrapped_robust_first_stage_f_is_an_f_not_the_wald_statistic():
    pytest.importorskip("linearmodels")
    import linearmodels.iv as lm_iv

    from pymetrix import LIML

    data = _iv_data()
    f = data.frame
    ours = Equation("yw ~ xw").fit(data, method=LIML(["xw"], ["z", "z2"], cov="white"))
    ref = lm_iv.IVLIML(f.yw, sm.add_constant(f[[]]), f[["xw"]], f[["z", "z2"]]).fit(cov_type="robust", debiased=True)
    wald = float(ref.first_stage.diagnostics["f.stat"]["xw"])
    assert ours.extra["first_stage_F"]["xw"] == pytest.approx(wald / 2)
    (caution,) = _weak(result_cautions(ours))
    assert "effective first-stage F (Montiel Olea-Pflueger)" in caution  # computed on the design, several instruments too
    one = Equation("yw ~ xw").fit(data, method=LIML(["xw"], ["z"], cov="white"))
    # one instrument: the effective F is the robust F
    assert one.extra["effective_first_stage_F"]["xw"] == pytest.approx(one.extra["first_stage_F"]["xw"], rel=1e-10)


def test_a_weak_iv_step_is_a_problem_and_its_report_says_so(tmp_path):
    session = Session()
    session.objects["data"] = _iv_data()
    session.run(FitEquation("yw ~ xw", method="IV", endog="xw", instruments="z", name="weak"))
    session.run(FitEquation("ys ~ xs", method="IV", endog="xs", instruments="z", name="strong"))
    weak = [c for c in session.history[-2].cautions if c.startswith("weak: Weak instruments")]
    assert weak and all(is_result_caution(c) for c in weak)
    assert not session.history[-1].cautions
    path = tmp_path / "weak.md"
    session.run(ExportReport("weak, strong", path=str(path)))
    text = path.read_text()
    assert "weak: Weak instruments" in text and "strong: Weak" not in text


@pytest.fixture
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_a_weak_iv_window_shows_the_caution_above_every_view(app):
    from pymetrix.ui.qt import object_view

    data = _iv_data()
    weak = object_view(Equation("yw ~ xw").fit(data, method=IV(endog=["xw"], instruments=["z"])), name="weak")
    assert weak.banner.isVisibleTo(weak) and "Weak instruments" in weak.banner.text()
    strong = object_view(Equation("ys ~ xs").fit(data, method=IV(endog=["xs"], instruments=["z"])), name="strong")
    assert not strong.banner.isVisibleTo(strong)
    weak.deleteLater()
    strong.deleteLater()


# P2b: nonconvergence in forecast windows and scoped reports


def _forecasts():
    from pymetrix.commands.arima import FitSARIMA
    from pymetrix.commands.builtin import Forecast

    rng = np.random.default_rng(3)
    e, y = rng.normal(size=120), np.zeros(120)
    for t in range(1, 120):
        y[t] = 0.6 * y[t - 1] + e[t]
    session = Session()
    session.objects["data"] = Dataset.from_frame(pd.DataFrame({"ar": y}, index=pd.period_range("1990Q1", periods=120, freq="Q")))
    with pytest.warns(Warning):
        session.run(FitSARIMA("ar", order="1,0,0", backend_options="fit.maxiter=1", name="stopped"))
    session.run(FitSARIMA("ar", order="1,0,0", name="control"))
    assert session["stopped"].provenance.converged is False and session["control"].provenance.converged is True
    for fit in ("stopped", "control"):
        session.run(Forecast(fit, "2020Q1", "2020Q4", dynamic=True, name=f"{fit}_forecast"))
    return session


def test_a_forecast_from_a_fit_that_did_not_converge_says_so_above_every_view(app):
    from pymetrix.ui.qt import object_view

    session = _forecasts()
    view = object_view(session["stopped_forecast"], name="stopped_forecast")
    assert {"Overview", "Graph", "Data"} <= set(view.titles())
    for title in ("Overview", "Graph", "Data"):
        assert view.select(title)
        assert view.banner.isVisibleTo(view) and "did not converge" in view.banner.text()
        assert "forecast was made from" in view.banner.text()
    # one line, cut to the width (all of it in the tooltip): a small window keeps its room for the view
    line = view.banner.fontMetrics().height()
    assert view.banner.minimumSizeHint().width() == 0 and view.banner.sizeHint().height() < 2 * line
    assert "did not converge" in view.banner.toolTip()
    control = object_view(session["control_forecast"], name="control_forecast")
    assert not control.banner.isVisibleTo(control) and not control.banner.text()
    view.deleteLater()
    control.deleteLater()


@pytest.mark.parametrize("suffix", [".md", ".xlsx"])
def test_a_chart_only_report_without_the_appendix_still_carries_the_caution(tmp_path, suffix):
    if suffix == ".xlsx":
        pytest.importorskip("openpyxl")
    session = _forecasts()
    rep = Report("Chart only", provenance=False).add(session["stopped_forecast"], sections=["Graph"])
    cautions = [b.value for b in rep.blocks if b.kind == "text" and b.value.startswith("Caution:")]
    assert len(cautions) == 1 and NOT_CONVERGED in cautions[0]
    rep.save(tmp_path / f"stopped{suffix}")
    clean = Report("Chart only", provenance=False).add(session["control_forecast"], sections=["Graph"])
    assert not [b for b in clean.blocks if b.kind == "text"]
    if suffix == ".md":
        assert (tmp_path / "stopped.md").read_text().count("did not converge") == 1


def test_a_secondary_table_alone_carries_the_caution_and_the_summary_does_not_repeat_it():
    session = _forecasts()
    stopped = session["stopped"]
    residuals = Report("Residuals", provenance=False).add(stopped, sections=["Residuals"])
    assert sum(NOT_CONVERGED in str(b.value) for b in residuals.blocks if b.kind == "text") == 1
    whole = Report("Whole", provenance=False).add(stopped)  # the summary says it in its notes: not again at the top
    assert not [b for b in whole.blocks if b.kind == "text"]


def test_the_session_report_says_a_carried_caution_once(tmp_path):
    session = _forecasts()
    rep = Report("Chart only", provenance=False).add(session["stopped_forecast"], sections=["Graph"])
    rep.caution(f"stopped_forecast: {NOT_CONVERGED}")  # as a session report's preamble (and its script) says it
    said = [b.value for b in rep.blocks if b.kind == "text"]
    assert said == [f"Caution: stopped_forecast: {NOT_CONVERGED}"]
    session.report_outline = [{"kind": "item", "source": "stopped_forecast", "tab": "Graph"},
                              {"kind": "item", "source": "control_forecast", "tab": "Graph"}]
    path = tmp_path / "session.md"
    session.run(ExportReport.from_outline(session, path=str(path), provenance=False))
    text = path.read_text()
    assert text.count("did not converge") == 1 and f"stopped_forecast: {NOT_CONVERGED}" in text
    code = session.history[-1].code  # the recorded script writes the same report: the caution once
    assert code.count("report.caution(") == 1
    replayed = tmp_path / "replayed.md"
    namespace = {"Report": Report, "stopped_forecast": session["stopped_forecast"], "control_forecast": session["control_forecast"]}
    exec(code.replace(repr(str(path)), repr(str(replayed))), namespace)  # noqa: S102 - the step's own recorded code
    assert replayed.read_text().count("did not converge") == 1
