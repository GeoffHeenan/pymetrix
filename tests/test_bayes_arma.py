"""Bayesian regressions with ARMA errors and ARMA models, by MCMC (pymetrix.estimation.bayes_arma)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import ARMA, GARCH, Bayes, Dataset, Equation
from pymetrix.errors import PyMetrixError, SpecificationError
from pymetrix.estimation.bayes_arma import FittedBayesARMA, ar_to_pacf, innovations, pacf_to_ar, parse_errors
from pymetrix.estimation.priors import Beta, Gamma, InvGamma, Normal, Uniform
from pymetrix.estimation.timeseries import arma_filter


def _arma_data(n: int = 400, phi: float = 0.6, theta: float = 0.3, beta: tuple[float, float] = (1.0, 0.5), seed: int = 1) -> Dataset:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 100)
    u = np.zeros(n + 100)
    for t in range(1, n + 100):
        u[t] = phi * u[t - 1] + e[t] + theta * e[t - 1]
    x = rng.standard_normal(n)
    y = beta[0] + beta[1] * x + u[100:]
    return Dataset.from_frame(pd.DataFrame({"y": y, "x": x}, index=pd.period_range("1900Q1", periods=n, freq="Q", name="time")))


@pytest.fixture(scope="module")
def data() -> Dataset:
    return _arma_data()


@pytest.fixture(scope="module")
def fit(data) -> FittedBayesARMA:
    return Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=Bayes(draws=600, burn=400, chains=2, seed=1))


@pytest.mark.parametrize("phi, theta", [([0.6, 0.2], [0.4]), ([0.9], []), ([], [0.5, -0.3]), ([0.3, -0.2, 0.1], [0.7, 0.2])])
def test_innovations_are_the_exact_kalman_filter(phi, theta):
    u = np.random.default_rng(0).standard_normal(300)
    v1, F1 = arma_filter(u, np.array(phi), np.array(theta))
    v2, F2 = innovations(u, np.array(phi), np.array(theta))
    np.testing.assert_allclose(v2, v1, atol=1e-10)
    np.testing.assert_allclose(F2, F1, atol=1e-10)


def test_partial_autocorrelations_give_stationary_polynomials_and_back():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = rng.uniform(-0.99, 0.99, 4)
        phi = pacf_to_ar(r)
        assert np.all(np.abs(np.roots(np.r_[1.0, -phi])) < 1)
        np.testing.assert_allclose(ar_to_pacf(phi), r, atol=1e-10)


def test_posterior_means_are_near_sarimax_maximum_likelihood(fit, data):
    sm = pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    frame = data.frame
    exog = np.column_stack([np.ones(len(frame)), frame["x"]])
    ml = sm.SARIMAX(frame["y"].to_numpy(), exog=exog, order=(1, 0, 1)).fit(disp=False)
    mle = dict(zip(["const", "x", "ar[1]", "ma[1]", "sigma2"], ml.params))
    post = fit.posterior()
    for name, value in mle.items():
        assert abs(post.loc[name, "mean"] - value) < 3 * post.loc[name, "s.d."], name
    assert (post["R-hat"] < 1.1).all() and (post["ESS"] > 50).all()
    assert {"MCSE", "ESS", "R-hat"} <= set(post.columns)
    assert fit.stats["mcse_ar[1]"] > 0 and 0.1 < fit.stats["acceptance"] < 0.6


def test_errors_may_be_written_as_text():
    assert parse_errors("arma(2, 1)") == ARMA(2, 1)
    assert parse_errors("AR(3)") == ARMA(ar=3) and parse_errors("ma(1)") == ARMA(ma=1)
    assert Equation("y ~ x", errors="arma(1,1)").errors == ARMA(1, 1)
    with pytest.raises(PyMetrixError, match="arma"):
        Equation("y ~ x", errors="garch(1,1)")


def test_conditional_ar_matches_the_normal_inverse_gamma_posterior():
    """An AR(2) without a mean, flat priors and 1/sigma^2, conditional on the first two observations: the AR
    coefficients' posterior is Student t around least squares (nu = n - 2p degrees of freedom)."""
    rng = np.random.default_rng(2)
    n = 300
    u = np.zeros(n)
    for t in range(2, n):
        u[t] = 0.5 * u[t - 1] + 0.2 * u[t - 2] + rng.standard_normal()
    d = Dataset.from_frame(pd.DataFrame({"y": u}, index=pd.period_range("1900Q1", periods=n, freq="Q", name="time")))
    fit = Equation("y ~ 0", errors=ARMA(2)).fit(d, method=Bayes(draws=4000, burn=300, chains=2, likelihood="conditional"))
    U, z = np.column_stack([u[1:-1], u[:-2]]), u[2:]
    ols = np.linalg.lstsq(U, z, rcond=None)[0]
    nu = len(z) - 2
    ssr = float(np.sum((z - U @ ols) ** 2))
    sd = np.sqrt(nu / (nu - 2) * ssr / nu * np.diag(np.linalg.inv(U.T @ U)))
    post = fit.posterior()
    for j in range(2):
        name = f"ar[{j + 1}]"
        assert abs(post.loc[name, "mean"] - ols[j]) < 4 * post.loc[name, "MCSE"] + 1e-3
        assert post.loc[name, "s.d."] == pytest.approx(sd[j], rel=0.05)
    # sigma^2's marginal is inverse gamma(nu / 2, ssr / 2) with nu = n - p - p... its mean ssr / (nu - 2)
    assert post.loc["sigma2", "mean"] == pytest.approx(ssr / (len(z) - 2 - 2), rel=0.03)


def test_priors_on_partial_autocorrelations_and_coefficients(data):
    prior = {"x": Normal(0.2, 0.001), "ar[1]": Uniform(0.7, 0.8), "ma[1]": Beta(0.6, 0.1), "sigma2": InvGamma(1.0, 0.5)}
    fit = Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=Bayes(prior=prior, draws=200, burn=200, chains=1, seed=2))
    d = fit.draws
    assert d["ar[1]"].between(0.7, 0.8).all()
    assert abs(fit.params.as_dict()["x"] - 0.2) < 0.01
    assert "partial autocorrelations" in fit.extra["notes"][2]
    typed = Bayes(prior="x=Normal(0.2, 0.001); ar[1]=Uniform(0.7, 0.8)", draws=100, burn=50, chains=1)
    again = Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=typed)
    assert again.draws["ar[1]"].between(0.7, 0.8).all()


def test_the_same_seed_gives_the_same_draws(data):
    m = Bayes(draws=100, burn=100, chains=2, seed=5)
    a = Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=m)
    b = Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=m)
    pd.testing.assert_frame_equal(a.draws, b.draws)


def test_refusals(data):
    with pytest.raises(SpecificationError, match="GARCH"):
        Equation("y ~ x", errors=ARMA(1), variance=GARCH(1, 1)).fit(data, method=Bayes(draws=50, burn=0))
    with pytest.raises(SpecificationError, match="consecutive"):
        Equation("y ~ x", errors=ARMA(ar=[1, 4])).fit(data, method=Bayes(draws=50, burn=0))
    with pytest.raises(SpecificationError, match="conditional likelihood is for AR"):
        Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=Bayes(draws=50, burn=0, likelihood="conditional"))
    with pytest.raises(SpecificationError, match="Metropolis within Gibbs"):
        Equation("y ~ x", errors=ARMA(1)).fit(data, method=Bayes(draws=50, burn=0, sampler="nuts"))
    with pytest.raises(SpecificationError, match="partial autocorrelation"):
        Equation("y ~ x", errors=ARMA(1)).fit(data, method=Bayes(prior={"ar[1]": Gamma(1, 1)}, draws=50, burn=0))
    with pytest.raises(SpecificationError, match="Normal"):
        Equation("y ~ x", errors=ARMA(1)).fit(data, method=Bayes(prior={"x": Uniform(0, 1)}, draws=50, burn=0))
    with pytest.raises(SpecificationError, match="not parameters"):
        Equation("y ~ x", errors=ARMA(1)).fit(data, method=Bayes(prior={"ma[1]": Uniform(0, 1)}, draws=50, burn=0))


def test_posterior_predictive_forecasts_fan_chart_and_checks(fit, data):
    extended = Dataset.from_frame(data.frame.reindex(pd.period_range("1900Q1", periods=408, freq="Q", name="time")).assign(x=0.0))
    periods, paths = fit.posterior_predictive(extended, ("2000Q1", "2001Q4"), draws=300)
    assert paths.shape == (300, 8) and str(periods[0]) == "2000Q1"
    fc = fit.forecast(extended, ("2000Q1", "2001Q4"), dynamic=True, draws=300)
    frame = fc.frame
    assert list(frame.columns) == ["forecast", "se", "median", "lower", "upper", "actual"]
    assert frame["se"].iloc[-1] > frame["se"].iloc[0]  # the uncertainty grows with the horizon
    # the mean reverts towards the regression's mean, const + x * 0
    assert abs(frame["forecast"].iloc[-1] - fit.params.as_dict()["const"]) < abs(frame["forecast"].iloc[0] - fit.params.as_dict()["const"]) + 0.05
    static = fit.forecast(data, ("1990Q1", "1990Q4"))
    assert "forecast" in static.frame.columns
    from pymetrix.errors import SpecificationError

    for options in ({"draws": 300}, {"uncertainty": "simulation"}, {"seed": 4}):  # static: not simulated, so refused
        with pytest.raises(SpecificationError, match="posterior mean"):
            fit.forecast(data, ("1990Q1", "1990Q4"), **options)
    for options in ({"errors": "bootstrap"}, {"unseen": "raise"}):  # options the posterior predictive cannot apply
        with pytest.raises(SpecificationError, match="leave"):
            fit.forecast(extended, ("2000Q1", "2001Q4"), dynamic=True, draws=50, **options)
    assert len(fit.fan_chart(extended, ("2000Q1", "2001Q4"), draws=200).panels) == 1
    checks = fit.predictive_checks(draws=60)
    p = checks.to_frame()["p-value"]
    assert p.between(0.0, 1.0).all() and p.loc["autocorrelation 1"] > 0.01


def test_simulation_based_calibration_short():
    """Talts et al. (2018), short: the true AR coefficient's rank among its posterior draws, over replications with the
    truth drawn from the prior, is roughly uniform."""
    rng = np.random.default_rng(10)
    ranks = []
    for rep in range(10):
        phi, mu = rng.uniform(-0.8, 0.8), rng.normal(0, 1)
        e = rng.standard_normal(160)
        u = np.zeros(160)
        u[0] = e[0] / np.sqrt(1 - phi**2)
        for t in range(1, 160):
            u[t] = phi * u[t - 1] + e[t]
        d = Dataset.from_frame(pd.DataFrame({"y": mu + u[60:]}, index=pd.period_range("1900Q1", periods=100, freq="Q", name="time")))
        prior = {"const": Normal(0, 1), "ar[1]": Uniform(-0.8, 0.8), "sigma": __import__("pymetrix.estimation.priors", fromlist=["x"]).InvGamma1(1, 2)}
        fit = Equation("y ~ 1", errors=ARMA(1)).fit(d, method=Bayes(prior=prior, draws=200, burn=200, chains=1, seed=rep))
        ranks.append(float((fit.draws["ar[1]"] < phi).mean()))
    ranks = np.array(ranks)
    assert 0.2 < ranks.mean() < 0.8
    assert ((ranks < 0.02) | (ranks > 0.98)).sum() <= 2


def test_the_equation_dialog_takes_arma_orders_with_bayes(data):
    from pymetrix.commands import Session
    from pymetrix.commands.builtin import FitEquation

    session = Session()
    session.objects["data"] = data
    cmd = FitEquation("y ~ x", method="Bayes", ar="1", ma="1", method_settings="draws=100, burn=50, chains=2, seed=4")
    assert not cmd.validate(session)
    fit = session.run(cmd)
    assert isinstance(fit, FittedBayesARMA)
    direct = Equation("y ~ x", errors=ARMA(1, 1)).fit(data, method=Bayes(draws=100, burn=50, chains=2, seed=4))
    pd.testing.assert_frame_equal(fit.draws, direct.draws)
    namespace: dict = {"data": data}
    exec(session.script(), namespace)
    pd.testing.assert_frame_equal(namespace["fit"].draws, fit.draws)
    conditional = FitEquation("y ~ x", method="Bayes", ar="2", method_settings="draws=100, burn=50, likelihood='conditional'")
    assert not conditional.validate(session)
