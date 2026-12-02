"""General-to-specific selection, indicator saturation, intervention regressors and transfer functions.

Independent checks: each step's checks against the tests of pymetrix.stats run directly on the reduced equation fitted
again by Equation.fit, and the encompassing test against a restricted least-squares fit of the GUM (its Wald test of
R b = r); retention of relevant and irrelevant terms on simulated DGPs (potency and gauge); planted outliers and
breaks found by IIS and SIS at their dates, and IIS's gauge near the target size; the decaying pulse against a hand
recursion; a step with ARIMA errors against statsmodels' SARIMAX with that column (1e-8); a first-order transfer
function's omega and delta recovered from simulated data; effect paths against a hand computation."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import pymetrix as pm
from pymetrix import Equation, Transfer, TransferFunction, gets, intervention, isat
from pymetrix.estimation import OLS
from pymetrix.expr import ExpressionError, parse_expression
from pymetrix.gets import GetsWarning


def _sim(T=150, seed=0, k_irrel=4, outlier=None):
    rng = np.random.default_rng(seed)
    n = T + 50
    x, z, e = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    W = rng.standard_normal((n, k_irrel))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + 1.0 * x[t] + 0.8 * z[t - 1] + e[t]
    idx = pd.period_range("1970Q1", periods=T, freq="Q", name="time")
    frame = pd.DataFrame({"y": y[50:], "x": x[50:], "z": z[50:], **{f"w{i}": W[50:, i] for i in range(k_irrel)}}, index=idx)
    if outlier is not None:
        frame.iloc[outlier, 0] += 25.0
    return pm.Dataset.from_frame(frame)


GUM = "y ~ y[-1] + y[-2] + x + x[-1] + z + z[-1] + " + " + ".join(f"w{i} + w{i}[-1]" for i in range(4))
RELEVANT = {"y[-1]", "x", "z[-1]"}


# -- GETS ---------------------------------------------------------------------------------------------------------------

@pytest.mark.reference("gets", ref="simulation (known data-generating processes)",
                       what="potency and gauge", tol="Monte Carlo error")
def test_potency_and_gauge_on_simulated_dgps():
    kept_relevant, kept_irrelevant, irrelevant = 0, 0, 0
    for seed in range(6):
        sel = gets(GUM, _sim(seed=seed))
        final = set(sel.fit.params.names) - {"const"}
        kept_relevant += len(final & RELEVANT)
        others = set(sel.gum.params.names) - RELEVANT - {"const"}
        irrelevant += len(others)
        kept_irrelevant += len(final & others)
    assert kept_relevant / (6 * len(RELEVANT)) == 1.0  # potency: the relevant terms are strongly significant
    assert kept_irrelevant / irrelevant < 0.15  # gauge near t_pval = 0.05 (11 irrelevant terms each)


def test_the_search_is_deterministic_and_the_record_complete():
    data = _sim(seed=1)
    a, b = gets(GUM, data), gets(GUM, data)
    assert a.fit.equation.text == b.fit.equation.text
    assert a.steps.equals(b.steps) and a.terminal.equals(b.terminal)
    assert set(a.kept) | set(a.deleted) == set(a.gum.params.names)
    chosen = a.terminal[a.terminal["chosen"] == "yes"]
    assert len(chosen) == 1 and chosen["bic"].iloc[0] == pytest.approx(a.terminal["bic"].min())
    assert chosen["bic"].iloc[0] == pytest.approx(a.fit.stats["bic"], rel=1e-10)  # the final model refitted on the GUM's sample
    assert a.fit.stats["nobs"] == a.gum.stats["nobs"]
    text = str(a.summary())
    assert "kept: never deleted (keep)" in text and "Deleted:" in text
    for view in (a.paths(), a.terminals(), a.diagnostics()):
        assert view.rows


def test_each_step_s_checks_are_the_existing_tests_run_directly():
    data = _sim(seed=2)
    sel = gets(GUM, data)
    gum = sel.gum
    sample = (str(gum.resid.index[0]), str(gum.resid.index[-1]))
    texts = {t.label: str(t.expr) for t in gum.equation.terms}
    path = sel.steps[sel.steps["path"] == "1"]
    current = [n for n in gum.params.names if n != "const"]
    deleted: list[str] = []
    checked = 0
    for _, row in path.iterrows():
        if row["action"] != "deleted":
            continue
        current.remove(row["term"])
        deleted.append(row["term"])
        reduced = Equation("y ~ " + " + ".join(texts[c] for c in current)).fit(data, span=sample)
        bg = reduced.test("breusch_godfrey", lags=4).details["F p-value"]
        arch = reduced.test("arch", lags=4).p_value
        restricted = gum.equation.fit(data, span=sample, method=OLS(restrictions=[f"`{d}` = 0" for d in deleted]))
        encompassing = restricted.stats["restrictions_f_pvalue"]
        assert row["test p-value"] == pytest.approx(min(bg, arch, encompassing), rel=1e-8, abs=1e-12)
        checked += 1
    assert checked >= 3
    diag = sel.diagnostics().to_frame()
    assert diag.loc["Breusch-Godfrey (F form)", "final p-value"] == pytest.approx(sel.fit.test("breusch_godfrey", lags=4).details["F p-value"])
    assert diag.loc["ARCH LM", "GUM p-value"] == pytest.approx(gum.test("arch", lags=4).p_value)


def test_backtracking_when_a_deletion_fails_the_encompassing_test():
    rng = np.random.default_rng(4)
    T = 80
    a = rng.standard_normal(T)
    b = a + 0.05 * rng.standard_normal(T)  # nearly collinear: each insignificant alone, jointly needed
    y = 1.0 * a + 1.0 * b + rng.standard_normal(T)
    data = pm.Dataset.from_frame(pd.DataFrame({"y": y, "a": a, "b": b, "c": rng.standard_normal(T)},
                                              index=pd.period_range("2000Q1", periods=T, freq="Q", name="time")))
    sel = gets("y ~ a + b + c", data, diagnostics=None)
    assert {"a", "b"} & set(sel.kept)
    blocked = sel.steps[sel.steps["action"].str.startswith("kept")]
    empty = sel.steps[sel.steps["path"] == "0"]
    assert len(blocked) or "rejected" in empty["action"].iloc[0]


def test_a_diagnostic_the_gum_fails_is_dropped_with_a_warning():
    data = _sim(seed=3, outlier=40)
    with pytest.warns(GetsWarning, match="Jarque-Bera"):
        sel = gets(GUM, data, diagnostics=("autocorrelation", "normality"))
    assert sel.settings["diagnostics_used"] == ("autocorrelation",)
    assert "left out of the battery" in str(sel.summary())


def test_keep_and_a_gum_with_k_near_t_over_two():
    data = _sim(T=40, seed=5, k_irrel=7)
    gum = "y ~ y[-1] + y[-2] + x + x[-1] + z + z[-1] + " + " + ".join(f"w{i} + w{i}[-1]" for i in range(6))  # 19 terms, 38 obs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GetsWarning)
        sel = gets(gum, data, keep=["const", "w0"], max_paths=5)
    assert len(sel.gum.params) == 19 and sel.gum.stats["nobs"] == 38
    assert "w0" in sel.kept and "const" in sel.kept
    assert sel.stats["paths"] <= 5


def test_options_are_checked():
    data = _sim(seed=0)
    with pytest.raises(pm.SpecificationError, match="unknown diagnostic"):
        gets(GUM, data, diagnostics=["durbin"])
    with pytest.raises(pm.SpecificationError, match="keep"):
        gets(GUM, data, keep=["nope"])
    with pytest.raises(pm.SpecificationError, match="t_pval"):
        gets(GUM, data, t_pval=1.5)
    assert issubclass(GetsWarning, Warning) and issubclass(pm.SpecificationError, pm.PyMetrixError)


# -- indicator saturation -----------------------------------------------------------------------------------------------

def _planted():
    rng = np.random.default_rng(3)
    T = 100
    idx = pd.period_range("1990Q1", periods=T, freq="Q", name="time")
    x = rng.standard_normal(T)
    y = 1 + 0.5 * x + rng.standard_normal(T)
    y[30] += 6  # an outlier in 1997Q3
    y[60:] += 3  # a break in 2005Q1
    return pm.Dataset.from_frame(pd.DataFrame({"y": y, "x": x}, index=idx))


@pytest.mark.reference("isat", ref="simulation (a planted outlier and break)", what="dates found", tol="exact")
def test_iis_and_sis_find_a_planted_outlier_and_break():
    sat = isat("y ~ x", _planted(), iis=True, sis=True, t_pval=0.01)
    found = sat.retained
    assert list(zip(found["kind"], found["date"])) == [("impulse", "1997Q3"), ("step", "2005Q1")]
    assert found.loc['step("2005Q1")', "coefficient"] == pytest.approx(3.0, abs=0.5)
    assert sat.fit.equation.text == 'y ~ x + pulse("1997Q3") + step("2005Q1")'
    refit = Equation(sat.fit.equation.text).fit(_planted())
    assert np.allclose(refit.params.values, sat.fit.params.values)
    assert sat.candidates == 199 and sat.stats["indicators_retained"] == 2
    assert len(sat.blocks) == 4  # two blocks of each kind
    sat.plot()


def test_iis_gauge_is_near_the_target_size():
    rng = np.random.default_rng(10)
    idx = pd.period_range("1990Q1", periods=60, freq="Q", name="time")
    x = rng.standard_normal(60)
    shares = []
    for s in range(3):
        y = 1 + 0.5 * x + np.random.default_rng(100 + s).standard_normal(60)
        out = isat("y ~ x", pm.Dataset.from_frame(pd.DataFrame({"y": y, "x": x}, index=idx)), t_pval=0.05)
        shares.append(len(out.retained) / out.candidates)
    assert 0.0 < np.mean(shares) < 0.12  # Johansen and Nielsen: about t_pval of the indicators retained under the null


# -- intervention regressors --------------------------------------------------------------------------------------------

def test_intervention_regressors_in_formulas():
    data = pm.Dataset.example("sample_macro")
    p = data.eval('pulse("2001Q2")')
    assert p.sum() == 1 and p.loc["2001Q2"] == 1
    assert data.eval('step("2001Q2")').loc["2001Q1":"2001Q3"].tolist() == [0, 1, 1]
    assert data.eval('ramp("2001Q2", "2001Q4")').loc["2001Q2":"2002Q1"].tolist() == pytest.approx([1 / 3, 2 / 3, 1, 1])
    assert data.eval('seasonal_pulse("2001Q2")').loc["2001Q2":"2002Q2"].tolist() == [1, 0, 0, 0, 1]
    assert data.eval("step(y - 250)").isin([0.0, 1.0]).all()  # step of a number is still Heaviside's
    for text in ['pulse("2001Q2")', 'temporary("2001Q2", decay=0.5)', 'ramp("2001Q2", "2001Q4")']:
        assert str(parse_expression(text)) == text
    assert str(parse_expression("temporary('2001Q2', 0.5)")) == 'temporary("2001Q2", decay=0.5)'
    for bad in ["pulse(x)", 'pulse("2001Q2")[-1]', 'log("2001Q1")', '"2001Q1"', 'temporary("2001Q1", decay=2)']:
        with pytest.raises(ExpressionError):
            data.eval(bad)
    fit = Equation('c ~ y + c[-1] + pulse("2005Q1") + step("2010Q1")').fit(data)
    assert fit.params.names[-2:] == ('pulse("2005Q1")', 'step("2010Q1")')


@pytest.mark.reference("intervention", ref="hand recursion", what="the intervention series", tol="1e-15")
def test_the_decaying_pulse_is_the_hand_recursion():
    idx = pd.period_range("2000Q1", periods=20, freq="Q")
    delta = 0.7
    got = intervention("temporary", "2002Q1", idx, decay=delta).to_numpy()
    pulse = intervention("pulse", "2002Q1", idx).to_numpy()
    hand = np.zeros(20)
    for t in range(20):  # x_t = delta x_{t-1} + pulse_t
        hand[t] = (delta * hand[t - 1] if t else 0.0) + pulse[t]
    assert np.allclose(got, hand, atol=1e-15)


def _series(T=160, seed=5, sd=0.3):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1985Q1", periods=T, freq="Q", name="time")
    n = np.zeros(T)
    e = rng.standard_normal(T) * sd
    for t in range(1, T):
        n[t] = 0.5 * n[t - 1] + e[t]
    return idx, n


@pytest.mark.reference("TransferFunction", ref="statsmodels SARIMAX with the step as a regressor",
                       what="coefficients and log likelihood", tol="1e-8")
def test_a_step_with_arima_errors_is_sarimax_with_that_column():
    sm = pytest.importorskip("statsmodels.api")
    idx, n = _series()
    st = intervention("step", "2011Q1", idx).to_numpy()
    y = 2 + st + n
    data = pm.Dataset.from_frame(pd.DataFrame({"y": y}, index=idx))
    ours = pm.SARIMA("y", (1, 0, 0), interventions=['step("2011Q1")']).fit(data)
    direct = sm.tsa.SARIMAX(pd.Series(y, index=idx.to_timestamp()), exog=pd.DataFrame({"s": st}, index=idx.to_timestamp()),
                            order=(1, 0, 0), trend="c").fit(disp=False, method="bfgs")
    assert np.asarray(ours.result.params) == pytest.approx(np.asarray(direct.params), abs=1e-8)
    tf = TransferFunction("y", inputs=['step("2011Q1")'], order=(1, 0, 0)).fit(data)
    assert np.asarray(tf.result.params) == pytest.approx(np.asarray(direct.params), abs=1e-8)
    fc = ours.forecast(horizon=4).frame["forecast"].to_numpy()
    future = pd.DataFrame({"s": np.ones(4)})
    assert fc == pytest.approx(np.asarray(direct.get_forecast(4, exog=future).predicted_mean), abs=1e-8)


def test_a_first_order_transfer_function_recovers_omega_and_delta():
    pytest.importorskip("statsmodels")
    idx, n = _series(T=240, sd=0.1)
    tmp = intervention("temporary", "2011Q1", idx, decay=0.6).to_numpy()
    st = intervention("step", "1995Q1", idx).to_numpy()
    y = 2 + 1.5 * st + 3.0 * tmp + n
    data = pm.Dataset.from_frame(pd.DataFrame({"y": y}, index=idx))
    tf = TransferFunction("y", inputs=['step("1995Q1")', Transfer('pulse("2011Q1")', den=1)], order=(1, 0, 0)).fit(data)
    p = tf.params
    assert p['pulse("2011Q1"): delta1'] == pytest.approx(0.6, abs=3 * p.se[0])
    assert p['pulse("2011Q1"): omega0'] == pytest.approx(3.0, abs=3 * p.se[3])
    assert p['step("1995Q1"): omega0'] == pytest.approx(1.5, abs=3 * p.se[2])
    assert np.all(np.isfinite(p.se))


def test_effect_paths_match_a_hand_computation():
    pytest.importorskip("statsmodels")
    idx, n = _series()
    y = 2 + intervention("step", "2011Q1", idx).to_numpy() + 3 * intervention("temporary", "2011Q1", idx, decay=0.6).to_numpy() + n
    data = pm.Dataset.from_frame(pd.DataFrame({"y": y}, index=idx))
    tf = TransferFunction("y", inputs=['step("2011Q1")', Transfer('pulse("2011Q1")', den=1)], order=(1, 0, 0)).fit(data)
    ws, wp = tf.omegas()[0][0], tf.omegas()[1][0]
    d = tf.deltas()[1][0]
    eff = tf.effects(horizon=8)
    k = np.arange(len(eff))
    assert eff.index[0] == pd.Period("2011Q1", "Q")
    assert eff["effect"].to_numpy() == pytest.approx(ws + wp * d**k, rel=1e-10)
    assert eff["permanent"].to_numpy() == pytest.approx(np.full(len(k), ws), rel=1e-12)
    assert eff["temporary"].to_numpy() == pytest.approx(wp * d**k, rel=1e-10)
    assert eff["cumulative"].to_numpy() == pytest.approx(np.cumsum(ws + wp * d**k), rel=1e-10)
    fc = tf.forecast(horizon=4).frame
    h = np.arange(160, 164) - 104  # 2011Q1 is period 104; the forecasts are periods 160 to 163
    assert fc["effect"].to_numpy() == pytest.approx(ws + wp * d**h, rel=1e-10)
    assert fc["counterfactual"].to_numpy() == pytest.approx((fc["forecast"] - fc["effect"]).to_numpy())
    cf = tf.counterfactual()
    assert cf.loc["2011Q1"] == pytest.approx(y[104] - ws - wp)
    gains = tf.gains().to_frame()
    assert gains.loc['pulse("2011Q1")', "long-run gain"] == pytest.approx(wp / (1 - d))
    tf.plot()


# -- dialogs, scripts and projects --------------------------------------------------------------------------------------

def test_the_dialogs_record_the_calls_and_round_trip_through_projects(tmp_path):
    pytest.importorskip("statsmodels")
    from pymetrix.commands import COMMANDS, Session
    from pymetrix.testing import check_project

    s = Session()
    s.objects["data"] = _planted()
    s.run(COMMANDS["FitEquation"].cls("y ~ x", name="eq"))
    s.run(COMMANDS["GeneralToSpecific"].cls("eq", diagnostics="autocorrelation"))
    assert s.history[-1].code.startswith("selection = gets(eq, data")
    s.run(COMMANDS["SaturateIndicators"].cls("eq", sis=True, t_pval=0.01))
    assert s.objects["saturation"].fit.equation.text == 'y ~ x + pulse("1997Q3") + step("2005Q1")'
    assert COMMANDS["SaturateIndicators"].cls("eq", iis=False).validate(s)
    s.run(COMMANDS["FitTransferFunction"].cls("y", 'step("2005Q1"), pulse("1997Q3")', decay='pulse("1997Q3")', order="0, 0, 0"))
    assert "Transfer" in s.history[-1].code and "den=1" in s.history[-1].code
    assert COMMANDS["FitTransferFunction"].cls("y", 'step("2005Q1")', decay="x").validate(s)
    s.run(COMMANDS["FitSARIMA"].cls("y", interventions='step("2005Q1")', name="arima"))
    assert "interventions=" in s.history[-1].code
    namespace = {"data": s.objects["data"]}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces each result
    assert namespace["saturation"].fit.equation.text == s.objects["saturation"].fit.equation.text
    assert namespace["tf"].stats["loglike"] == pytest.approx(s.objects["tf"].stats["loglike"])
    check_project(s, COMMANDS["GeneralToSpecific"].cls("eq", name="sel2"), tmp_path)
    check_project(s, COMMANDS["FitTransferFunction"].cls("y", 'step("2005Q1")', order="1, 0, 0", name="tf2"), tmp_path)
