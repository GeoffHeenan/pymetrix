"""Numerical contracts from an independent microeconometrics and panel QA of 0.1.0a25, each against a reference
built outside pymetrix:

1. a row whose cluster label is missing is dropped like a row with a missing variable (one- and two-way, OLS and
   ML), counted in the provenance, and refused with ``missing="raise"`` (linearmodels ``PooledOLS`` clustered on
   the complete rows; statsmodels ``cov_cluster_2groups``);
2. the clustered covariance refuses a missing label rather than indexing with pandas' -1 code;
3. ordered logit and probit predict on new data with the default formula (implicit constant) as with ``- 1``
   (statsmodels ``OrderedModel``, every category's probability);
4. two-step Arellano-Bond Hansen J is the minimised two-step criterion with the second step's weight matrix
   (Roodman 2009, xtabond2), from hand-built collapsed difference-GMM moments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose

from pymetrix import ML, OLS, Cluster, Dataset, Equation, Logit, ols
from pymetrix.errors import SpecificationError
from pymetrix.estimation import ArellanoBond
from pymetrix.estimation.covariance import covariance

linearmodels_panel = pytest.importorskip("linearmodels.panel")


def _panel(frame: pd.DataFrame) -> Dataset:
    return Dataset.from_frame(frame, entity="id", time="year", freq="Y")


@pytest.fixture(scope="module")
def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(140)
    g, t = np.indices((28, 10))
    x = rng.normal(size=g.shape)
    rng.uniform(0.5, 2, size=g.shape)  # (the QA fixture's weights: kept so the draws match it)
    y = 0.8 + 1.3 * x + rng.normal(size=28)[g] + 0.1 * t + rng.normal(size=g.shape) * (1 + x**2 / 4)
    f = pd.DataFrame({"id": g.ravel(), "year": t.ravel() + 2000, "x": x.ravel(), "y": y.ravel()})
    f["group"] = (f.id % 7).astype(float)
    f.loc[f.index[[0, 3, 5]], "group"] = np.nan
    return f


# 1. missing cluster labels -------------------------------------------------------------------------------------------

def test_missing_cluster_label_is_dropped_like_a_missing_variable(panel_frame):
    clean = panel_frame.dropna(subset=["group"]).set_index(["id", "year"]).assign(const=1.0)
    ref = linearmodels_panel.PooledOLS(clean.y, clean[["const", "x"]]).fit(
        cov_type="clustered", clusters=clean[["group"]], group_debias=True)
    fit = Equation("y ~ x").fit(_panel(panel_frame), method=OLS(cov=Cluster("group")))
    assert fit.provenance.nobs == ref.nobs == 277
    assert fit.provenance.dropped == 3
    assert fit.provenance.dropped_rows["by_reason"] == {"missing": 3}
    assert_allclose([fit.params["x"], fit.params.se[-1]], [ref.params["x"], ref.std_errors["x"]], atol=1e-9, rtol=1e-8)


def test_missing_cluster_label_two_way_matches_complete_rows(panel_frame):
    from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

    clean = panel_frame.dropna(subset=["group"])
    res = sm.OLS(clean.y.to_numpy(), sm.add_constant(clean[["x"]].to_numpy())).fit()
    expected, _, _ = cov_cluster_2groups(res, pd.factorize(clean.group)[0], pd.factorize(clean.year)[0])
    fit = Equation("y ~ x").fit(_panel(panel_frame), method=OLS(cov=Cluster("group", "year")))
    assert fit.provenance.nobs == 277
    assert_allclose(fit.params.values, res.params, atol=1e-10)
    assert_allclose(fit.params.cov, expected, atol=1e-12, rtol=1e-9)


def test_missing_cluster_label_in_ml_drops_the_row(panel_frame):
    frame = panel_frame.assign(d=(panel_frame.y > panel_frame.y.median()).astype(int))
    clean = frame.dropna(subset=["group"])
    ref = sm.Logit(clean.d.to_numpy(), sm.add_constant(clean[["x"]].to_numpy())).fit(disp=False)
    fit = Equation("d ~ x", family=Logit()).fit(_panel(frame), method=ML(cov=Cluster("group")))
    assert fit.provenance.nobs == 277
    assert_allclose(fit.params.values, ref.params, atol=1e-7)


def test_missing_cluster_label_refused_under_missing_raise(panel_frame):
    with pytest.raises(SpecificationError, match="missing"):
        Equation("y ~ x").fit(_panel(panel_frame), method=OLS(cov=Cluster("group")), missing="raise")
    # without clustering the label is not a variable of the fit, and nothing is missing
    assert Equation("y ~ x").fit(_panel(panel_frame), missing="raise").provenance.nobs == 280


def test_direct_ols_drops_a_row_with_no_cluster_label(panel_frame):
    clean = panel_frame.dropna(subset=["group"])
    expected = Equation("y ~ x").fit(_panel(clean), method=OLS(cov=Cluster("group")))
    fit = ols(panel_frame.y, panel_frame[["x"]], cov="cluster", clusters=panel_frame.group)
    assert fit.provenance.nobs == 277 and fit.provenance.dropped == 3
    assert_allclose(fit.params.cov, expected.params.cov, atol=1e-12)


# 2. the covariance itself ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("two_way", [False, True])
def test_cluster_covariance_refuses_a_missing_label(two_way):
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(12), rng.normal(size=12)])
    u = rng.normal(size=12)
    labels = np.array([1, 1, 2, 2, 3, 3, np.nan, 4, 4, 5, 5, 6], dtype=object)
    groups = [labels, np.arange(12) % 3] if two_way else [labels]
    with pytest.raises(ValueError, match="missing"):
        covariance(Cluster(*("g", "h")[: len(groups)]), X, u, 10, groups=groups)


# 3. ordered models predict with the default formula -------------------------------------------------------------------

@pytest.fixture(scope="module")
def ordered_frame() -> pd.DataFrame:
    x = np.random.default_rng(487).normal(size=400)
    rng = np.random.default_rng(99)
    r = np.digitize(x + rng.logistic(size=len(x)), [-0.5, 0.7])
    return pd.DataFrame({"x": x, "r": r})


@pytest.mark.parametrize("formula", ["r ~ x", "r ~ x - 1"])
@pytest.mark.parametrize("latent", ["logit", "probit"])
def test_ordered_prediction_matches_statsmodels(ordered_frame, formula, latent):
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    from pymetrix.estimation.families import OrderedLogit, OrderedProbit

    data = Dataset.from_frame(ordered_frame.assign(row=np.arange(len(ordered_frame))), entity="row")
    family = OrderedLogit() if latent == "logit" else OrderedProbit()
    fit = Equation(formula, family=family).fit(data, method=ML())
    ref = OrderedModel(ordered_frame.r, ordered_frame[["x"]], distr=latent).fit(method="bfgs", disp=False, gtol=1e-9)
    assert list(fit.design.columns) == ["x"]  # the cut points take the constant's place
    assert_allclose(fit.params["x"], ref.params["x"], atol=5e-5)
    predicted = fit.predict(data)
    assert list(predicted.columns) == ["P(0)", "P(1)", "P(2)"]
    assert_allclose(predicted.to_numpy(), ref.predict(), atol=5e-5)
    # on new data: rows the fit did not see
    new = pd.DataFrame({"x": [-1.5, 0.0, 2.0], "r": [0, 1, 2]})
    fresh = fit.predict(Dataset.from_frame(new.assign(row=np.arange(3)), entity="row"))
    assert_allclose(fresh.to_numpy(), ref.model.predict(ref.params, exog=new[["x"]]), atol=5e-5)
    assert_allclose(fresh.sum(axis=1), 1.0, atol=1e-12)


def test_ordered_default_and_no_constant_formulas_agree(ordered_frame):
    from pymetrix.estimation.families import OrderedLogit

    data = Dataset.from_frame(ordered_frame.assign(row=np.arange(len(ordered_frame))), entity="row")
    default = Equation("r ~ x", family=OrderedLogit()).fit(data, method=ML())
    explicit = Equation("r ~ x - 1", family=OrderedLogit()).fit(data, method=ML())
    assert_allclose(default.params.values, explicit.params.values, atol=1e-10)
    assert_allclose(default.predict(data).to_numpy(), explicit.predict(data).to_numpy(), atol=1e-10)
    me = default.marginal_effects()
    assert len(me.rows) > 0


# 4. two-step Arellano-Bond Hansen J ----------------------------------------------------------------------------------

def _collapsed_difference_gmm(y: np.ndarray) -> tuple[float, float]:
    """Two-step collapsed difference GMM with lags 2-3: the coefficient and the minimised two-step criterion."""
    t = y.shape[1]
    d = np.diff(np.eye(t), axis=0)[1:]
    H = d @ d.T
    z = np.stack((y[:, :-2], np.pad(y[:, :-3], ((0, 0), (1, 0)))), axis=2)
    lhs, x = np.diff(y, axis=1)[:, 1:], np.diff(y, axis=1)[:, :-1]
    zx = np.einsum("niq,ni->q", z, x)
    zy = np.einsum("niq,ni->q", z, lhs)

    def coefficient(weight):
        return (zx @ weight @ zy) / (zx @ weight @ zx)

    def s(b):
        scores = np.einsum("niq,ni->nq", z, lhs - b * x)
        return scores.T @ scores

    b1 = coefficient(np.linalg.inv(np.einsum("niq,ij,njr->qr", z, H, z)))
    a2 = np.linalg.inv(s(b1))
    b2 = coefficient(a2)
    g = np.einsum("niq,ni->q", z, lhs - b2 * x)
    return b2, float(g @ a2 @ g)


def test_two_step_hansen_j_is_the_minimised_criterion():
    rng = np.random.default_rng(120)
    n, t = 95, 8
    alpha = rng.normal(size=n)
    y = np.empty((n, t))
    y[:, 0] = 2 * alpha + rng.normal(size=n)
    for i in range(1, t):
        y[:, i] = 0.55 * y[:, i - 1] + alpha + rng.normal(size=n)
    grid = pd.DataFrame({"id": np.repeat(np.arange(n), t), "year": np.tile(np.arange(2000, 2000 + t), n), "y": y.ravel()})
    fit = Equation("y ~ y[-1]").fit(_panel(grid), method=ArellanoBond(lags="2:3", collapse=True, time_effects=False,
                                                                     two_step=True))
    b, j = _collapsed_difference_gmm(y)
    assert_allclose(fit.params["y[-1]"], b, atol=1e-9, rtol=1e-8)
    assert_allclose(fit.stats["hansen_j"], j, atol=1e-8, rtol=1e-8)
    assert_allclose(fit.stats["hansen_j"], 0.621526, atol=5e-7)  # was 0.615227 (moment covariance at final residuals)
