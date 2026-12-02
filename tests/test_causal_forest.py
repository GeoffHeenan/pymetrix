"""Causal forests (Wager and Athey 2018; Athey, Tibshirani and Wager 2019): recovery of a step in the effect, the
coverage of the pointwise intervals, the doubly robust average effects against scores coded by hand, the best linear
projection and the calibration test, variable importance, clusters, and the dialog's call and replay."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from pymetrix import Dataset, SpecificationError, causal_forest  # noqa: E402

MODIFIERS = ["x0", "x1", "x2", "x3"]


def _data(n=1200, seed=0, binary=True, clusters=None):
    """The effect is 1 + 1{x0 > 0}; x1 confounds (outcome and treatment), w only the outcome and the treatment."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    w = rng.normal(size=n)
    if binary:
        d = (rng.random(n) < 1 / (1 + np.exp(-(0.5 * X[:, 1] + 0.3 * w)))).astype(float)
    else:
        d = 0.5 * X[:, 1] + 0.3 * w + rng.normal(size=n)
    tau = 1.0 + (X[:, 0] > 0)
    y = tau * d + X[:, 1] + 0.5 * X[:, 2] + 0.5 * w + rng.normal(size=n)
    frame = pd.DataFrame(X, columns=MODIFIERS).assign(w=w, d=d, y=y, tau=tau, id=range(n))
    if clusters:
        frame["g"] = np.arange(n) % clusters
    return Dataset.from_frame(frame, entity="id"), tau


@pytest.fixture(scope="module")
def binary_fit():
    data, tau = _data()
    return causal_forest(data, "y", "d", MODIFIERS, confounders=["w"], trees=600, learner="ols", seed=1), tau


@pytest.mark.reference("causal_forest", ref="recovery from simulation",
                       what="conditional effects and interval coverage", tol="RMSE 0.35")
def test_the_forest_finds_the_step_in_the_effect_and_its_intervals_cover(binary_fit):
    fit, tau = binary_fit
    c = fit.cate
    assert list(c.columns) == ["estimate", "std err", "lower", "upper"] and len(c) == fit.nobs == 1200
    assert np.isfinite(c.to_numpy()).all()
    assert np.sqrt(np.mean((c["estimate"] - tau) ** 2)) < 0.35
    assert c["estimate"][tau == 2].mean() - c["estimate"][tau == 1].mean() > 0.6
    assert 0.85 < np.mean((c["lower"] <= tau) & (tau <= c["upper"])) <= 1.0
    assert fit.importance.idxmax() == "x0" and fit.importance.sum() == pytest.approx(1.0)


@pytest.mark.reference("causal_forest", ref="closed form (the doubly robust scores averaged by hand)",
                       what="average effect and its standard error", tol="1e-12")
def test_the_average_effects_are_the_doubly_robust_scores(binary_fit):
    fit, tau = binary_fit
    s = fit.scores
    theta = fit.cate["estimate"].to_numpy()
    yt, dt, m = s["outcome residual"].to_numpy(), s["treatment residual"].to_numpy(), s["propensity"].to_numpy()
    gamma = theta + dt * (yt - theta * dt) / (m * (1 - m))
    assert fit.ate == pytest.approx(gamma.mean(), rel=1e-12)
    assert fit.ate_se == pytest.approx(gamma.std() / np.sqrt(len(gamma)), rel=1e-12)
    # the same score is AIPW with mu_d = l + (d - m) theta
    d = dt + m
    y_minus_l = yt
    mu1, mu0 = (1 - m) * theta, -m * theta
    aipw = mu1 - mu0 + d * (y_minus_l - mu1) / m - (1 - d) * (y_minus_l - mu0) / (1 - m)
    assert np.allclose(aipw, gamma)
    p = d.mean()
    r0 = y_minus_l - mu0
    att = np.mean(d * r0 / p - m * (1 - d) * r0 / (p * (1 - m))) / np.mean(d / p)
    assert fit.att == pytest.approx(att, rel=1e-10)
    assert abs(fit.ate - tau.mean()) < 3 * fit.ate_se + 0.05
    assert fit.params.names == ("ATE", "ATT")


def test_the_projection_and_the_calibration_test(binary_fit):
    fit, _ = binary_fit
    blp = fit.blp(["x0", "x1"]).to_frame()
    assert list(blp.index) == ["constant", "x0", "x1"]
    assert blp.loc["x0", "estimate"] > 0.2 and blp.loc["x0", "p-value"] < 0.01 and blp.loc["x1", "p-value"] > 0.001
    Z = np.column_stack([np.ones(fit.nobs), fit.scores["x0"], fit.scores["x1"]])
    b = np.linalg.lstsq(Z, fit.scores["score"], rcond=None)[0]
    assert np.allclose(blp["estimate"], b)
    cal = fit.calibration().to_frame()
    assert abs(cal.loc["mean forest prediction", "estimate"] - 1) < 0.2
    assert cal.loc["differential forest prediction", "estimate"] > 0.4 and cal.loc["differential forest prediction", "p-value"] < 0.01
    with pytest.raises(SpecificationError):
        fit.blp(["nope"])


def test_no_heterogeneity_is_not_found():
    rng = np.random.default_rng(3)
    n = 800
    X = rng.normal(size=(n, 3))
    d = (rng.random(n) < 0.5).astype(float)
    y = 1.0 * d + X[:, 0] + rng.normal(size=n)
    data = Dataset.from_frame(pd.DataFrame(X, columns=["a", "b", "c"]).assign(d=d, y=y, id=range(n)), entity="id")
    fit = causal_forest(data, "y", "d", ["a", "b", "c"], trees=400, learner="ols", seed=2)
    assert abs(fit.ate - 1) < 3 * fit.ate_se
    assert fit.calibration().to_frame().loc["differential forest prediction", "p-value"] > 0.01
    assert fit.blp().to_frame()["p-value"].iloc[1:].min() > 0.001


def test_a_continuous_treatment_and_prediction_at_new_values():
    data, tau = _data(n=1000, binary=False, seed=4)
    fit = causal_forest(data, "y", "d", MODIFIERS, confounders=["w"], trees=400, learner="ols", seed=3)
    assert not fit.binary and fit.att is None and "treatment mean" in fit.scores
    assert np.sqrt(np.mean((fit.cate["estimate"] - tau) ** 2)) < 0.3
    assert abs(fit.ate - tau.mean()) < 4 * fit.ate_se + 0.05
    new = pd.DataFrame({"x0": [-1.0, 1.0], "x1": 0.0, "x2": 0.0, "x3": 0.0})
    pred = fit.predict(new)
    assert pred["estimate"].iloc[0] < 1.4 and pred["estimate"].iloc[1] > 1.6
    assert (pred["lower"] < pred["estimate"]).all() and (pred["estimate"] < pred["upper"]).all()


def test_clusters_and_the_seed():
    data, _ = _data(n=600, clusters=60, seed=5)
    a = causal_forest(data, "y", "d", MODIFIERS, trees=100, learner="ols", cluster="g", seed=7)
    b = causal_forest(data, "y", "d", MODIFIERS, trees=100, learner="ols", cluster="g", seed=7)
    assert a.clusters == 60 and a.ate == b.ate and np.array_equal(a.cate.to_numpy(), b.cate.to_numpy(), equal_nan=True)
    sums = pd.Series(a.scores["score"] - a.ate).groupby(a.groups).sum()
    assert a.ate_se == pytest.approx(np.sqrt(60 / 59 * np.sum(sums**2)) / a.nobs, rel=1e-10)
    # out of bag: no tree whose half-sample held the observation's cluster
    forest = a.forest
    gid = np.unique(a.groups, return_inverse=True)[1]
    for b_ in range(5):
        held = np.unique(gid[forest.in_half[b_]])
        assert np.isin(gid, held).sum() == forest.in_half[b_].sum()


def test_a_forest_learner_and_the_summary():
    data, _ = _data(n=500, seed=6)
    fit = causal_forest(data, "y", "d", MODIFIERS, trees=50, learner="forest", folds=3, seed=1)
    assert "random forest" in next(iter(fit.learners.values()))
    text = str(fit.summary())
    assert "ATE" in text and "ATT" in text and "Honest forest: 50 trees" in text


def test_errors():
    data, _ = _data(n=300)
    with pytest.raises(SpecificationError, match="needs controls"):
        causal_forest(data, "y", "d", [])
    with pytest.raises(SpecificationError, match="both"):
        causal_forest(data, "y", "d", MODIFIERS, confounders=["x0"])
    with pytest.raises(SpecificationError, match="sample_fraction"):
        causal_forest(data, "y", "d", MODIFIERS, sample_fraction=0.8)
    with pytest.raises(SpecificationError, match="bags"):
        causal_forest(data, "y", "d", MODIFIERS, group_size=1)
    with pytest.raises(SpecificationError, match="max_features"):
        causal_forest(data, "y", "d", MODIFIERS, max_features=9, learner="ols")
    frame = data.frame.reset_index().assign(d=1.0)
    with pytest.raises(SpecificationError, match="does not vary"):
        causal_forest(Dataset.from_frame(frame, entity="id"), "y", "d", MODIFIERS)
    with pytest.raises(SpecificationError):
        causal_forest(data, "y", "nope", MODIFIERS)


def test_the_dialog_records_the_call_and_the_script_replays():
    from pymetrix.commands import COMMANDS, Session
    from pymetrix.views import sections

    s = Session()
    s.objects["data"] = _data(n=400, clusters=40, seed=8)[0]
    s.run(COMMANDS["FitCausalForest"].cls("y", "d", "x0, x1", confounders="w", trees=60, learner="ols", cluster="g", seed=5))
    code = s.history[-1].code
    assert code == "cf = causal_forest(data, 'y', 'd', ['x0', 'x1'], confounders=['w'], trees=60, learner='ols', cluster='g', seed=5)"
    direct = causal_forest(s.objects["data"], "y", "d", ["x0", "x1"], confounders=["w"], trees=60, learner="ols", cluster="g", seed=5)
    assert s.objects["cf"].ate == direct.ate and s.objects["cf"].ate_se == direct.ate_se
    assert [t for t, _ in sections(s.objects["cf"])][:7] == ["Summary", "Graph", "Effects", "Importance", "Best linear projection",
                                                            "Calibration", "Nuisance fit"]
    namespace = {"data": s.objects["data"]}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces the estimate
    assert namespace["cf"].ate == direct.ate
