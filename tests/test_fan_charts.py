"""Fan charts and the two-piece normal, checked independently: the closed forms against numerical integration of the
density (it integrates to one; the distribution function, mean, variance and third moment; the probability below the
mode), the quantiles against the distribution function, the bands' probabilities, the Bank's parametrisation
against its definitions, the normal as the special case without skew, R's fanplot (recorded output), the CRPS against
its integral; then the fan chart built from a forecast, a round and a backtest, and its dialog."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from pymetrix import Dataset, Equation, ForecastRound, TwoPieceNormal, backtest, fan_chart
from pymetrix.fan_charts import two_piece_cdf, two_piece_crps, two_piece_log_score, two_piece_pdf, two_piece_quantile, two_piece_scales

PARAMS = [(1.0, 0.6, 1.4), (-2.0, 2.5, 0.7), (0.3, 1.0, 1.0), (2.0, 0.05, 3.0)]


def _quad(f, mode, s1, s2):
    """The integral of f over the line, split at the mode (where the density's curvature changes)."""
    opts = {"epsabs": 1e-14, "epsrel": 1e-13, "limit": 200}
    return integrate.quad(f, -np.inf, mode, **opts)[0] + integrate.quad(f, mode, np.inf, **opts)[0]


@pytest.mark.reference("TwoPieceNormal", ref="numerical integration (scipy quad)",
                       what="density integrates to 1; cdf, mean, variance, third moment, P(below mode)", tol="1e-10")
@pytest.mark.parametrize("mode, s1, s2", PARAMS)
def test_closed_forms_against_numerical_integration(mode, s1, s2):
    d = TwoPieceNormal(mode, s1, s2)
    pdf = lambda x: float(d.pdf(x))  # noqa: E731
    assert _quad(pdf, mode, s1, s2) == pytest.approx(1.0, abs=1e-10)
    mean = _quad(lambda x: x * pdf(x), mode, s1, s2)
    assert float(d.mean) == pytest.approx(mean, abs=1e-10)
    assert float(d.mean) - mode == pytest.approx(np.sqrt(2 / np.pi) * (s2 - s1), abs=1e-15)
    assert float(d.variance) == pytest.approx(_quad(lambda x: (x - mean) ** 2 * pdf(x), mode, s1, s2), abs=1e-10)
    assert float(d.variance) == pytest.approx((1 - 2 / np.pi) * (s2 - s1) ** 2 + s1 * s2, abs=1e-15)
    assert float(d.third_moment) == pytest.approx(_quad(lambda x: (x - mean) ** 3 * pdf(x), mode, s1, s2), abs=1e-10)
    assert float(d.cdf(mode)) == pytest.approx(s1 / (s1 + s2), abs=1e-15)
    for x in (mode - 2 * s1, mode - 0.3 * s1, mode + 0.4 * s2, mode + 2.5 * s2):
        below = integrate.quad(pdf, -np.inf, min(x, mode), epsabs=1e-14, epsrel=1e-13)[0]
        if x > mode:
            below += integrate.quad(pdf, mode, x, epsabs=1e-14, epsrel=1e-13)[0]
        assert float(d.cdf(x)) == pytest.approx(below, abs=1e-10)
    p = np.array([1e-6, 0.01, 0.05, 0.3, s1 / (s1 + s2), 0.5, 0.77, 0.95, 0.999])
    assert d.cdf(d.quantile(p)) == pytest.approx(p, abs=1e-12)
    assert float(d.median) == pytest.approx(float(d.quantile(0.5)))
    assert float(d.quantile(s1 / (s1 + s2))) == pytest.approx(mode, abs=1e-12)
    assert d.pdf(mode) == pytest.approx(np.sqrt(2 / np.pi) / (s1 + s2), abs=1e-15)  # continuous at the mode, the maximum


@pytest.mark.reference("TwoPieceNormal", ref="hand formula", what="bands: probability, equal densities (highest density), equal tails",
                       tol="1e-12")
def test_the_bands():
    d = TwoPieceNormal(2.0, 0.8, 1.6)
    for c in (0.1, 0.5, 0.9):
        lo, hi = d.band(c)  # the Bank's: narrowest, around the mode
        assert float(d.cdf(hi) - d.cdf(lo)) == pytest.approx(c, abs=1e-12)
        assert float(d.pdf(lo)) == pytest.approx(float(d.pdf(hi)), rel=1e-12)
        assert lo < 2.0 < hi
        # no shorter interval with the same probability: shift the lower end and find the upper one
        for shift in (-0.05, 0.05):
            lo2 = lo + shift
            hi2 = float(d.quantile(float(d.cdf(lo2)) + c))
            assert hi2 - lo2 > hi - lo
        lo, hi = d.band(c, "equal-tailed")
        assert float(d.cdf(lo)) == pytest.approx((1 - c) / 2, abs=1e-12)
        assert float(1 - d.cdf(hi)) == pytest.approx((1 - c) / 2, abs=1e-12)
    n = TwoPieceNormal(2.0, 1.1, 1.1)  # without skew the two kinds agree
    assert n.band(0.6) == pytest.approx(n.band(0.6, "equal-tailed"), abs=1e-12)


def test_without_skew_it_is_the_normal():
    x = np.linspace(-3, 5, 17)
    d = TwoPieceNormal.bank(1.0, 1.3, 0.0)
    assert d.sigma1 == pytest.approx(1.3) and d.sigma2 == pytest.approx(1.3)
    assert d.pdf(x) == pytest.approx(stats.norm.pdf(x, 1.0, 1.3), rel=1e-14)
    assert d.cdf(x) == pytest.approx(stats.norm.cdf(x, 1.0, 1.3), rel=1e-14, abs=1e-16)
    p = np.linspace(0.01, 0.99, 11)
    assert d.quantile(p) == pytest.approx(stats.norm.ppf(p, 1.0, 1.3), rel=1e-14)
    from pymetrix.stats.density import crps_normal, log_score_normal

    assert d.crps(x) == pytest.approx(crps_normal(x, 1.0, 1.3), rel=1e-12)
    assert d.log_score(x) == pytest.approx(log_score_normal(x, 1.0, 1.3), rel=1e-12)


@pytest.mark.reference("TwoPieceNormal", ref="Wallis (2004), the Bank's parametrisation", what="uncertainty, gamma, skew as mean less mode",
                       tol="1e-12")
def test_the_banks_parametrisation():
    sigma, gamma = np.array([0.5, 1.2, 1.2, 2.0]), np.array([0.3, -0.6, 0.0, 0.95])
    s1, s2 = two_piece_scales(sigma, gamma, "gamma")
    assert s1 == pytest.approx(sigma / np.sqrt(1 + gamma), rel=1e-15) and s2 == pytest.approx(sigma / np.sqrt(1 - gamma), rel=1e-15)
    d = TwoPieceNormal(0.0, s1, s2)
    assert d.uncertainty == pytest.approx(sigma, rel=1e-14) and d.gamma == pytest.approx(gamma, abs=1e-14)
    assert list(d.skew > 0) == list(gamma > 0)  # gamma > 0: upside risks, the mean above the mode
    # the skew as the mean less the mode: solved for gamma, then the mean less the mode is the skew asked for
    skew = np.array([0.1, -0.4, 0.0, 1.5])
    e = TwoPieceNormal.bank(2.0, sigma, skew)
    assert e.skew == pytest.approx(skew, abs=1e-12)
    assert e.uncertainty == pytest.approx(sigma, rel=1e-12)
    assert TwoPieceNormal.bank(2.0, 1.0, float(d.skew[0] / 0.5), "mean-mode").gamma == pytest.approx(gamma[0], abs=1e-12)  # sigma scales the skew
    with pytest.raises(Exception, match="between -1 and 1"):
        two_piece_scales(1.0, 1.0, "gamma")


# R 4.3.3, fanplot 4.0.1 (CRAN; GPL-3), options(digits=17):
#   x <- c(-1.5, 0.3, 1, 2.2, 4)
#   dsplitnorm(x, mode=1, sd1=0.6, sd2=1.4); psplitnorm(x, mode=1, sd1=0.6, sd2=1.4)
#   qsplitnorm(c(0.05, 0.25, 0.3, 0.5, 0.9), mode=1, sd1=0.6, sd2=1.4)
#   dsplitnorm(x, mode=2, sd=1.2, skew=0.4); qsplitnorm(c(0.05, 0.5, 0.95), mode=2, sd=1.2, skew=0.4)
FANPLOT = {
    "pdf": [0.00006776300988881776, 0.20199868555405892101, 0.39894228040143270286, 0.27629518553450072016, 0.04016108044090310747],
    "cdf": [9.2725781293775977e-06, 7.3003502744628732e-02, 2.9999999999999999e-01, 7.2604384318471371e-01, 9.7751280015464037e-01],
    "quantile": [0.17020352373961722, 0.87374296345124525, 1.00000000000000000, 1.51254889952079741, 3.05132730975972999],
    "pdf_skew": [0.0008071681420377734, 0.0763842651961171987, 0.1914308644007645110, 0.3086798018951754097, 0.1352742906576142046],
    "quantile_skew": [0.44976826542247594, 2.33792750778271863, 4.68792148022929211],
}


@pytest.mark.reference("TwoPieceNormal", ref="R fanplot 4.0.1 (dsplitnorm, psplitnorm, qsplitnorm)", what="density, cdf, quantiles; gamma",
                       tol="1e-12")
def test_against_fanplot():
    x = [-1.5, 0.3, 1, 2.2, 4]
    assert two_piece_pdf(x, 1, 0.6, 1.4) == pytest.approx(FANPLOT["pdf"], rel=1e-12)
    assert two_piece_cdf(x, 1, 0.6, 1.4) == pytest.approx(FANPLOT["cdf"], rel=1e-12)
    assert two_piece_quantile([0.05, 0.25, 0.3, 0.5, 0.9], 1, 0.6, 1.4) == pytest.approx(FANPLOT["quantile"], rel=1e-12)
    d = TwoPieceNormal.bank(2, 1.2, 0.4, "gamma")  # fanplot's skew= is the Bank's gamma
    assert d.pdf(x) == pytest.approx(FANPLOT["pdf_skew"], rel=1e-12)
    assert d.quantile([0.05, 0.5, 0.95]) == pytest.approx(FANPLOT["quantile_skew"], rel=1e-12)


@pytest.mark.reference("TwoPieceNormal", ref="numerical integration (scipy quad)", what="CRPS, the integral of (F(x) - 1{x >= y})^2",
                       tol="1e-10")
@pytest.mark.parametrize("mode, s1, s2", PARAMS[:3])
def test_the_crps_against_its_integral(mode, s1, s2):
    for y in (mode - 3 * s1, mode - 0.2, mode, mode + 0.7 * s2, mode + 4 * s2):
        def sq(x):
            return (float(two_piece_cdf(x, mode, s1, s2)) - (x >= y)) ** 2

        opts = {"epsabs": 1e-13, "epsrel": 1e-12, "limit": 400}
        cuts = sorted({mode, y})
        total = integrate.quad(sq, -np.inf, cuts[0], **opts)[0] + integrate.quad(sq, cuts[-1], np.inf, **opts)[0]
        if len(cuts) == 2:
            total += integrate.quad(sq, cuts[0], cuts[1], **opts)[0]
        assert float(two_piece_crps(y, mode, s1, s2)) == pytest.approx(total, abs=1e-10)
        assert float(two_piece_log_score(y, mode, s1, s2)) == pytest.approx(np.log(two_piece_pdf(y, mode, s1, s2)), abs=1e-13)


def test_vectorised():
    modes = np.array([[0.0], [1.0]])
    q = two_piece_quantile(np.array([0.1, 0.5, 0.9]), modes, 1.0, 2.0)
    assert q.shape == (2, 3) and q[1] == pytest.approx(q[0] + 1)
    with pytest.raises(Exception, match="positive"):
        two_piece_pdf(0.0, 0.0, -1.0, 1.0)


# ---------------------------------------------------------------------------------------------
# fan charts


def _data():
    rng = np.random.default_rng(3)
    T = 120
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = 0.5 + 0.7 * x[t - 1] + rng.normal(0, 0.4)
    return Dataset.from_frame(pd.DataFrame({"pi": x}, index=pd.period_range("1995Q1", periods=T, freq="Q", name="time")))


@pytest.fixture(scope="module")
def setup():
    data = _data()
    fit = Equation("pi ~ pi[-1]").fit(data)
    fc = fit.forecast(data, ("2025Q1", "2026Q4"), dynamic=True)
    bt = backtest(fit, data, ("2012Q1", "2022Q4"), horizon=8, label="ar1")
    rnd = ForecastRound.from_forecast("2024Q4", fc, as_name="pi", data=data)
    return data, fit, fc, bt, rnd


@pytest.mark.reference("fan_chart", ref="hand computation", what="uncertainty as the backtest's RMSE by horizon, mode as the path, "
                       "skew as mean less mode, probabilities and highest-density bands from the closed forms", tol="1e-12")
def test_a_fan_from_a_round_and_a_backtest(setup):
    data, _, _, bt, rnd = setup
    fan = fan_chart(rnd, backtest=bt, skew=[0, 0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3], thresholds=[1.0, 3.0])
    p = fan.parameters
    assert list(p["horizon"]) == list(range(1, 9))  # counted from the round's last period of data, 2024Q4
    rmse = bt.scores(["pi"]).xs("pi", level=0)["RMSE"]
    assert p["uncertainty"].to_numpy() == pytest.approx(rmse.loc[1:8].to_numpy(), rel=1e-15)  # the RMSE by horizon
    assert p["mode"].to_numpy() == pytest.approx(rnd.paths["pi"].to_numpy(), rel=1e-15)  # the path is the mode
    assert p["skew"].to_numpy() == pytest.approx([0, 0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3], abs=1e-12)
    assert (p["mean"] - p["mode"]).to_numpy() == pytest.approx(p["skew"].to_numpy(), abs=1e-12)
    probs = fan.probabilities()
    d = fan.distribution
    assert probs["P(above 3)"].to_numpy() == pytest.approx(1 - d.cdf(3.0), abs=1e-15)
    assert (probs["P(below 1)"] + probs["P(above 1)"]).to_numpy() == pytest.approx(1.0)
    q = fan.quantiles()
    assert list(q.columns) == [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    edges = fan.band_edges()
    k = stats.norm.ppf(0.95)
    assert edges["lo90"].to_numpy() == pytest.approx((p["mode"] - k * p["sigma1"]).to_numpy())
    assert edges["hi90"].to_numpy() == pytest.approx((p["mode"] + k * p["sigma2"]).to_numpy())
    # provenance: where the uncertainty came from, and the values used
    assert "backtest ar1" in fan.provenance.method["uncertainty"]
    assert fan.provenance.resolved["uncertainty"]["2025Q1"] == pytest.approx(float(rmse.loc[1]))
    assert fan.provenance.resolved["errors by horizon"][1] == int(bt.scores(["pi"]).xs("pi", level=0).loc[1, "n"])
    # the round's own verb gives the same fan
    same = rnd.fan(backtest=bt, skew=[0, 0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3], thresholds=[1.0, 3.0])
    pd.testing.assert_frame_equal(same.parameters, p)
    # figure and views
    fig = fan.plot()
    assert fig.panels[0].layers[0].coverages == (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
    assert "P(above 3)" in fan.to_frame().columns and "q95" in fan.to_frame().columns
    from pymetrix.views import sections

    assert [name for name, _ in sections(fan)][:5] == ["Summary", "Graph", "Quantiles", "Probabilities", "Parameters"]


def test_the_uncertainty_sources(setup):
    data, _, fc, bt, _ = setup
    own = fan_chart(fc, "pi", data=data)  # no uncertainty, no backtest: the forecast's own standard errors
    assert own.parameters["uncertainty"].to_numpy() == pytest.approx(fc.frame["se"].to_numpy())
    assert own.provenance.method["uncertainty"] == "the forecast's standard errors"
    given = fan_chart(fc, "pi", uncertainty={1: 0.5, 2: 0.6, 3: 0.7, 4: 0.8, 5: 0.9, 6: 1.0, 7: 1.1, 8: 1.2}, skew={"2026Q4": 0.4}, data=data)
    assert given.parameters["uncertainty"].to_numpy() == pytest.approx(np.arange(5, 13) / 10)
    assert given.parameters["skew"].to_numpy() == pytest.approx([0] * 7 + [0.4], abs=1e-12)
    assert given.provenance.method["uncertainty"] == "given"
    gamma = fan_chart(fc, "pi", uncertainty=1.0, skew=0.5, skew_measure="gamma", bands="equal-tailed")
    assert gamma.parameters["gamma"].to_numpy() == pytest.approx(0.5)
    lo, hi = gamma.band_edges()["lo90"], gamma.band_edges()["hi90"]
    assert lo.to_numpy() == pytest.approx(gamma.quantiles([0.05])[0.05].to_numpy())
    assert hi.to_numpy() == pytest.approx(gamma.quantiles([0.95])[0.95].to_numpy())
    with pytest.raises(Exception, match="longer horizon"):
        fan_chart(fc.frame["forecast"].rename("pi").iloc[:8].set_axis(pd.period_range("2025Q1", periods=8, freq="Q")),
                  backtest=backtest(setup[1], data, ("2018Q1", "2020Q4"), horizon=2), data=data)
    with pytest.raises(Exception, match="give the uncertainty"):
        fan_chart(pd.Series([1.0, 2.0], index=pd.period_range("2025Q1", periods=2, freq="Q"), name="pi"))


def test_scores(setup):
    data, _, fc, _, _ = setup
    fan = fan_chart(fc, "pi", uncertainty=0.5, skew=0.1, data=data)
    actual = pd.Series([2.0, np.nan, 1.5], index=pd.period_range("2025Q1", periods=3, freq="Q"))
    s = fan.scores(actual)
    assert list(s.index.astype(str)) == ["2025Q1", "2025Q3"]
    d = TwoPieceNormal(fan.parameters["mode"].iloc[0], fan.parameters["sigma1"].iloc[0], fan.parameters["sigma2"].iloc[0])
    assert s["crps"].iloc[0] == pytest.approx(float(d.crps(2.0))) and s["pit"].iloc[0] == pytest.approx(float(d.cdf(2.0)))


def test_the_dialog(setup):
    from pymetrix.commands import Session
    from pymetrix.commands.registry import COMMANDS

    data, _, _, bt, rnd = setup
    s = Session()
    s.objects.update({"data": data, "bt": bt, "forecast_round": rnd})
    cls = COMMANDS["MakeFanChart"].cls
    cmd = cls("forecast_round", backtest="bt", skew="0, 0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3", thresholds="3")
    assert cmd.validate(s) == []
    s.run(cmd)
    assert s.history[-1].code == ("fan = fan_chart(forecast_round, skew=[0.0, 0.0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3], "
                                  "backtest=bt, thresholds=[3.0], data=data)")
    direct = fan_chart(rnd, backtest=bt, skew=[0, 0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3], thresholds=[3.0], data=data)
    pd.testing.assert_frame_equal(s.objects["fan"].parameters, direct.parameters)
    given = cls("forecast_round", uncertainty_from="given", uncertainty="0.4", skew="2025Q2=0.2", skew_measure="gamma", name="f2")
    s.run(given)
    assert s.objects["f2"].parameters["gamma"].to_numpy() == pytest.approx([0, 0.2, 0, 0, 0, 0, 0, 0], abs=1e-12)
    assert cls("forecast_round", backtest="").validate(s) == ["choose the backtest whose errors set the uncertainty"]
    assert cls("forecast_round", uncertainty_from="given", uncertainty="x").validate(s)


def test_the_chart_says_what_it_leaves_out():
    """Issue #88: the footnote says how much probability lies outside the widest band, and what a narrower span of
    dates or range of values cuts off the fan; nothing more when nothing is cut."""
    from pymetrix.figures import Fan, Figure, Panel

    path = pd.Series([2.0, 2.2, 2.4, 2.5], index=pd.period_range("2026Q1", periods=4, freq="Q"))
    fan = fan_chart(path, uncertainty=[0.5, 0.8, 1.0, 1.2], skew=0.3, coverages=(0.3, 0.6, 0.9))
    fig = fan.plot()
    assert fig._footnote() == "Bands of 30% to 90%: the outer 10% of the probability is not drawn."
    clipped = fig.with_options(ylim=(0, 4), span=(None, "2026Q3"))._footnote()
    assert clipped.endswith("Clipped: the fan's period 2026Q4 is outside the dates shown; the value axis cuts off the fan's bands above 4.")
    low = fig.set(0, ylim=(1, 20))
    assert low._footnote().endswith("Clipped: the value axis cuts off the fan's bands below 1.")
    assert "cuts off the fan's bands below 1" in low.describe(technical=False) and "below 1" in low.matplotlib_code()
    roomy = fig.with_options(ylim=(-10, 10), span=("2025Q1", "2027Q4"))
    assert "Clipped" not in roomy._footnote() and "Clipped" not in roomy.describe(technical=False)
    low.draw()
    plain = Figure((Panel((Fan.normal(path, pd.Series(1.0, index=path.index)),)),), span=("2026Q2", None))
    assert plain._footnote() == "Clipped: the fan's period 2026Q1 is outside the dates shown."
