"""Monte Carlo standard errors of posterior means (s.d. / sqrt(ESS)) in a Bayes fit's posterior table, summary and stats,
beside the ESS: checked against the AR(1) closed form for the variance of a chain's mean, batch means computed by hand,
independent draws (ESS = N), and ArviZ's mcse when it is installed."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation
from pymetrix.estimation import Bayes
from pymetrix.estimation.priors import Normal
from pymetrix.models.bayes import ess, hpd, mcse, rhat


def _ar1(phi, chains=4, n=20_000, seed=0):
    """Chains of a stationary AR(1) with unit innovations: x_t = phi x_{t-1} + e_t."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(chains, n))
    x = np.empty((chains, n))
    x[:, 0] = e[:, 0] / np.sqrt(1 - phi**2)  # started in the stationary distribution
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9])
def test_against_the_ar1_closed_form(phi):
    x = _ar1(phi)
    N = x.size
    var_x = 1 / (1 - phi**2)
    exact = np.sqrt(var_x * (1 + phi) / (1 - phi) / N)  # the long-run variance of an AR(1) mean, over N
    assert mcse(x) == pytest.approx(exact, rel=0.1)  # the estimate of a long-run variance is itself noisy
    assert mcse(x) == pytest.approx(x.std(ddof=1) / np.sqrt(ess(x)), rel=1e-12)  # the definition


def test_against_batch_means_by_hand():
    x = _ar1(0.7, seed=3)
    size = 400  # batches much longer than the chain's memory (1 / (1 - 0.7) draws)
    means = x.reshape(x.shape[0], -1, size).mean(axis=2).ravel()
    batch = np.sqrt(means.var(ddof=1) * size / x.size)  # the batch-means estimate of the mean's Monte Carlo error
    assert mcse(x) == pytest.approx(batch, rel=0.1)


def test_independent_draws_have_the_textbook_error():
    rng = np.random.default_rng(5)
    x = rng.normal(2.0, 3.0, size=(2, 50_000))
    assert mcse(x) == pytest.approx(3.0 / np.sqrt(x.size), rel=0.03)
    assert np.isnan(mcse(np.array([[1.0, 2.0, 3.0]])))  # too short for an ESS


@pytest.fixture(scope="module")
def fit():
    rng = np.random.default_rng(0)
    x = rng.normal(size=60)
    y = 1.0 + 0.6 * x + rng.normal(scale=0.8, size=60)
    data = Dataset.from_frame(pd.DataFrame({"y": y, "x": x}, index=pd.period_range("1960Q1", periods=60, freq="Q")))
    return Equation("y ~ x").fit(data, method=Bayes(prior={"x": Normal(0.5, 0.2)}, draws=2000, chains=2, burn=200, sampler="rwmh"))


def test_in_the_fits_posterior_summary_and_stats_beside_the_ess(fit):
    post = fit.posterior()
    columns = list(post.columns)
    assert columns[columns.index("ESS") + 1] == "MCSE"
    d = fit.draws
    for name in ("const", "x", "sigma"):
        per = np.stack([d.loc[d["chain"] == c, name].to_numpy() for c in (1, 2)])
        by_hand = d[name].std(ddof=1) / np.sqrt(ess(per))
        assert post.loc[name, "MCSE"] == pytest.approx(by_hand, rel=1e-12)
        assert fit.stats[f"mcse_{name}"] == pytest.approx(by_hand, rel=1e-12)
        assert fit.stats[f"ess_{name}"] == pytest.approx(ess(per), rel=1e-12)
        assert round(fit.stats[f"ess_{name}"]) == post.loc[name, "ESS"]
        assert fit.stats[f"mcse_{name}"] < post.loc[name, "s.d."]
    table = fit.summary()
    assert table.columns[table.columns.index("ESS") + 1] == "MCSE"
    statistics = fit.statistics()
    assert {"mcse_x", "ess_x"} <= set(statistics["statistic"])


def test_the_columns_there_before_are_unchanged(fit):
    """The posterior table as before the MCSE column (computed here as it was), to the last digit."""
    d, post = fit.draws, fit.posterior()
    for name in ("const", "x", "sigma"):
        x = d[name].to_numpy()
        per = np.stack([x[d["chain"].to_numpy() == c] for c in (1, 2)])
        low, high = hpd(x, 0.9)
        before = {"mean": x.mean(), "s.d.": x.std(ddof=1), "median": float(np.median(x)), "90% HPD low": low,
                  "90% HPD high": high, "R-hat": rhat(per), "ESS": int(round(ess(per)))}
        assert {k: post.loc[name, k] for k in before} == before
    assert list(post.columns[:-1]) == ["mean", "s.d.", "median", "90% HPD low", "90% HPD high", "R-hat", "ESS"]


@pytest.mark.parametrize("phi, seed", [(0.0, 1), (0.6, 11), (0.9, 2)])
def test_against_arviz(phi, seed):
    """ArviZ 0.22 agreed within 0.3% on these chains (it splits each chain in two for its ESS; pymetrix does not)."""
    az = pytest.importorskip("arviz")
    x = _ar1(phi, chains=4, n=5000, seed=seed)
    theirs = float(az.mcse(az.from_dict(posterior={"theta": x}), method="mean")["theta"])
    assert mcse(x) == pytest.approx(theirs, rel=0.01)


# --- batch means, quantiles, and the VAR, BVAR and DSGE posteriors ------------------------------------------------------

@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9])
def test_batch_means_against_the_ar1_closed_form(phi):
    from pymetrix.models.bayes import mcse_batch

    x = _ar1(phi, seed=7)
    exact = np.sqrt(1 / (1 - phi**2) * (1 + phi) / (1 - phi) / x.size)
    assert mcse_batch(x) == pytest.approx(exact, rel=0.15)
    assert mcse_batch(x) == pytest.approx(mcse(x), rel=0.15)  # two estimates of the same long-run variance


@pytest.mark.parametrize("q", [0.05, 0.5, 0.9])
def test_quantile_errors_of_independent_draws_have_the_textbook_value(q):
    """Independent normal draws: the q quantile's standard error is sqrt(q (1 - q) / N) / phi(z_q)."""
    from scipy import stats

    from pymetrix.models.bayes import ess_quantile, mcse_quantile

    x = np.random.default_rng(3).normal(size=(2, 40_000))
    exact = np.sqrt(q * (1 - q) / x.size) / stats.norm.pdf(stats.norm.ppf(q))
    assert mcse_quantile(x, q) == pytest.approx(exact, rel=0.1)
    assert mcse_quantile(x, q, method="batch") == pytest.approx(exact, rel=0.15)
    assert ess_quantile(x, q) == pytest.approx(x.size, rel=0.1)


@pytest.mark.parametrize("method", ["ess", "batch"])
def test_quantile_errors_of_correlated_chains_against_replications(method):
    """AR(1) chains (phi 0.8): the reported error of the 10% and 50% quantiles against the spread of each over 300
    independent replications."""
    from pymetrix.models.bayes import mcse_quantile

    reps = np.stack([_ar1(0.8, chains=1, n=4000, seed=100 + r)[0] for r in range(300)])
    for q in (0.1, 0.5):
        spread = np.quantile(reps, q, axis=1).std(ddof=1)
        reported = np.mean([mcse_quantile(r[None], q, method) for r in reps[:60]])
        assert reported == pytest.approx(spread, rel=0.2)


def test_the_table_of_errors():
    from pymetrix.models.bayes import monte_carlo_errors

    x = np.stack([_ar1(0.5, chains=2, n=3000, seed=s) for s in (1, 2)], axis=2)  # [chain, draw, parameter]
    frame = monte_carlo_errors(x, ["a", "b"], quantiles=(0.05, 0.95))
    assert list(frame.columns) == ["mean", "s.d.", "ESS", "MCSE mean", "5%", "MCSE 5%", "95%", "MCSE 95%"]
    assert frame.loc["a", "MCSE mean"] == pytest.approx(mcse(x[:, :, 0]), rel=1e-12)
    assert frame.loc["b", "ESS"] == pytest.approx(ess(x[:, :, 1]), rel=1e-12)
    assert (frame["MCSE 5%"] > frame["MCSE mean"]).all()  # tails are harder to pin down than the centre
    smc = monte_carlo_errors(x, ["a", "b"], quantiles=(0.5,), effective=[100.0, 100.0])
    assert smc.loc["a", "MCSE mean"] == pytest.approx(x[:, :, 0].std(ddof=1) / 10)


def test_the_single_equations_quantiles(fit):
    table = fit.mcse()
    frame = pd.DataFrame(table.rows, index=table.index, columns=table.columns)
    post = fit.posterior()
    assert np.allclose(frame["MCSE mean"].astype(float), post["MCSE"].astype(float), rtol=1e-12)
    assert {"MCSE 5%", "MCSE 50%", "MCSE 95%"} <= set(frame.columns)


def test_the_dsge_posterior():
    from pymetrix import Model
    from pymetrix.metadata import Role

    rng = np.random.default_rng(1)
    x = np.zeros(100)
    for t in range(1, 100):
        x[t] = 0.7 * x[t - 1] + 0.5 * rng.normal()
    data = Dataset.from_frame(pd.DataFrame({"x": x}, index=pd.period_range("1950Q1", periods=100, freq="Q", name="time")))
    model = Model([Equation("x ~ rho*x[-1] + e", params=["rho"])], params={"rho": 0.3}, roles={"e": Role.SHOCK})
    fit = model.estimate(data, ["x"], estimate=["rho"], shock_sd={"e": 0.5}, priors={"rho": Normal(0.5, 0.2)})
    post = fit.mcmc(draws=1500, chains=2, seed=5)
    summary = post.summary()
    assert summary.columns[-2:] == ["eff. draws", "MCSE"]
    row = summary.rows[0]
    assert row[-1] == pytest.approx(row[4] / np.sqrt(ess(post.draws[:, :, 0])), rel=1e-6)
    table = post.mcse(quantiles=(0.05, 0.95))
    frame = pd.DataFrame(table.rows, index=table.index, columns=table.columns)
    assert frame.loc["rho", "MCSE mean"] == pytest.approx(row[-1], rel=1e-6)
    assert 0 < frame.loc["rho", "MCSE 5%"] < frame.loc["rho", "s.d."] / 5
    from pymetrix.ui.render import view_sections

    assert "Monte Carlo errors" in [t for t, _ in view_sections(post)]


def test_the_bayesian_vars():
    from pymetrix import GLP, VAR, Minnesota

    rng = np.random.default_rng(0)
    y = np.zeros((120, 2))
    for t in range(1, 120):
        y[t] = 0.3 + np.array([[0.7, 0.1], [0.0, 0.5]]) @ y[t - 1] + rng.normal(size=2)
    data = Dataset.from_frame(pd.DataFrame(y, columns=["a", "b"], index=pd.period_range("1970Q1", periods=120, freq="Q")))
    exact = VAR(["a", "b"], lags=1).fit(data, method=Bayes(prior=Minnesota(own_mean=0.5), draws=4000, seed=1))
    table = exact.mcse()
    frame = pd.DataFrame(table.rows, index=table.index, columns=table.columns)
    assert list(frame.index) == list(exact.params.names)
    assert (frame["ESS"].astype(float) > 3000).all()  # exact conjugate draws are independent
    assert np.allclose(frame["MCSE mean"].astype(float), frame["s.d."].astype(float) / np.sqrt(frame["ESS"].astype(float)))
    assert "Monte Carlo standard errors of the posterior means" in " ".join(exact.summary().notes)
    sampled = VAR(["a", "b"], lags=1).fit(data, method=Bayes(prior=GLP(mcmc=True, burn=200), draws=600, seed=1))
    frame = pd.DataFrame(sampled.mcse(method="batch").rows, index=sampled.mcse().index, columns=sampled.mcse().columns)
    assert "tightness" in frame.index and np.isfinite(frame["MCSE 50%"].astype(float)).all()
    from pymetrix.ui.render import view_sections

    assert "Monte Carlo errors" in [t for t, _ in view_sections(exact)]
