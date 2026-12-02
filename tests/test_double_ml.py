"""Double/debiased machine learning (Chernozhukov et al. 2018): partially linear regression and IV, and the interactive
model's doubly robust ATE and ATT, cross-fitted, against Frisch-Waugh-Lovell, 2SLS, scores coded by hand and a small
Monte Carlo; against the DoubleML package where it is installed."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import IV, Dataset, Equation, SpecificationError, double_ml

CONTROLS = ["x1", "x2", "x3"]


def _plr(n=400, theta=1.5, seed=0, clusters=None):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    d = X @ [0.5, -0.3, 0.2] + rng.normal(size=n)
    y = theta * d + X @ [1.0, 1.0, -1.0] + rng.normal(size=n)
    z = rng.normal(size=n)
    frame = pd.DataFrame(X, columns=CONTROLS).assign(d=d, y=y, id=range(n), z=z)
    if clusters:
        frame["g"] = np.arange(n) % clusters
    return Dataset.from_frame(frame, entity="id")


def _irm(n=500, seed=0, effect=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-(X @ [0.8, -0.5, 0.3])))
    d = (rng.random(n) < p).astype(float)
    y = effect * d + X @ [1.0, 0.5, -0.5] + rng.normal(size=n)
    return Dataset.from_frame(pd.DataFrame(X, columns=CONTROLS).assign(d=d, y=y, id=range(n)), entity="id"), X, d, y


def _ols_resid(Xtr, ytr, Xte, yte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    b = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return yte - np.column_stack([np.ones(len(Xte)), Xte]) @ b


def test_without_cross_fitting_plr_is_ols_frisch_waugh_lovell():
    data = _plr()
    fit = double_ml(data, "y", "d", CONTROLS, folds=1)
    ols = Equation("y ~ d + x1 + x2 + x3").fit(data)
    assert fit.theta == pytest.approx(ols.params["d"], abs=1e-10)


def test_without_cross_fitting_pliv_is_2sls():
    rng = np.random.default_rng(3)
    n = 500
    X, z, u = rng.normal(size=(n, 3)), rng.normal(size=n), rng.normal(size=n)
    d = 0.8 * z + X @ [0.3, 0.2, 0.0] + 0.6 * u + rng.normal(size=n)
    y = 2.0 * d + X @ [1.0, -1.0, 0.5] + u
    data = Dataset.from_frame(pd.DataFrame(X, columns=CONTROLS).assign(d=d, y=y, z=z, id=range(n)), entity="id")
    fit = double_ml(data, "y", "d", CONTROLS, model="pliv", instrument="z", folds=1)
    tsls = Equation("y ~ d + x1 + x2 + x3").fit(data, method=IV(endog=["d"], instruments=["z"]))
    assert fit.theta == pytest.approx(tsls.params["d"], abs=1e-10)


@pytest.mark.reference("double_ml", ref="hand loop over the folds", what="estimate and standard error", tol="1e-12")
def test_cross_fitted_plr_by_hand():
    """The cross-fitted partialling-out estimate and its score variance, coded from the folds the result used."""
    data = _plr(seed=1)
    fit = double_ml(data, "y", "d", CONTROLS, folds=4, seed=7)
    f = data.frame
    X, y, d = f[CONTROLS].to_numpy(), f["y"].to_numpy(), f["d"].to_numpy()
    folds = fit.splits[:, 0]
    assert sorted(np.bincount(folds)) == [100, 100, 100, 100]
    u, v = np.empty(len(y)), np.empty(len(y))
    for k in range(4):
        te = folds == k
        u[te] = _ols_resid(X[~te], y[~te], X[te], y[te])
        v[te] = _ols_resid(X[~te], d[~te], X[te], d[te])
    theta = (u @ v) / (v @ v)
    psi = (u - theta * v) * v
    se = np.sqrt(np.mean(psi**2) / (len(y) * np.mean(v * v) ** 2))
    assert fit.theta == pytest.approx(theta, abs=1e-12) and fit.se == pytest.approx(se, rel=1e-10)


def test_repeated_splits_aggregate_by_the_median():
    fit = double_ml(_plr(seed=2), "y", "d", CONTROLS, folds=3, repeats=5, seed=1)
    assert fit.thetas.shape == (5,) and fit.splits.shape == (400, 5)
    assert fit.theta == pytest.approx(np.median(fit.thetas))
    assert fit.se == pytest.approx(np.sqrt(np.median(fit.ses**2 + (fit.thetas - fit.theta) ** 2)))
    again = double_ml(_plr(seed=2), "y", "d", CONTROLS, folds=3, repeats=5, seed=1)
    assert np.array_equal(again.thetas, fit.thetas) and fit.provenance.seed == 1  # seeded


def test_clusters_stay_whole_and_the_variance_sums_within_them():
    data = _plr(seed=4, clusters=40)
    fit = double_ml(data, "y", "d", CONTROLS, folds=5, cluster="g", seed=3)
    g = data.frame["g"].to_numpy()
    folds = fit.splits[:, 0]
    assert all(len(np.unique(folds[g == c])) == 1 for c in range(40)) and fit.clusters == 40
    X, y, d = data.frame[CONTROLS].to_numpy(), data.frame["y"].to_numpy(), data.frame["d"].to_numpy()
    u, v = np.empty(len(y)), np.empty(len(y))
    for k in range(5):
        te = folds == k
        u[te], v[te] = _ols_resid(X[~te], y[~te], X[te], y[te]), _ols_resid(X[~te], d[~te], X[te], d[te])
    psi = (u - fit.theta * v) * v
    sums = pd.Series(psi).groupby(g).sum().to_numpy()
    n = len(y)
    assert fit.se == pytest.approx(np.sqrt(40 / 39 * np.sum(sums**2) / (n**2 * np.mean(v * v) ** 2)), rel=1e-10)


def test_irm_ate_and_att_scores_by_hand():
    data, X, d, y = _irm(seed=5)
    fit = double_ml(data, "y", "d", CONTROLS, model="irm", folds=2, seed=2)
    folds = fit.splits[:, 0]
    g0, g1, m = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
    from pymetrix.dml import _logit_fit, _ols_fit

    for k in range(2):
        te, tr = folds == k, folds != k
        g0[te] = _ols_fit(X[tr & (d == 0)], y[tr & (d == 0)])(X[te])
        g1[te] = _ols_fit(X[tr & (d == 1)], y[tr & (d == 1)])(X[te])
        m[te] = _logit_fit(X[tr], d[tr])(X[te])
    m = np.clip(m, 0.01, 0.99)
    psi_b = g1 - g0 + d * (y - g1) / m - (1 - d) * (y - g0) / (1 - m)
    assert fit.theta == pytest.approx(psi_b.mean(), abs=1e-10)
    assert fit.se == pytest.approx(np.std(psi_b) / np.sqrt(len(y)), rel=1e-8)
    att = double_ml(data, "y", "d", CONTROLS, model="irm", score="ATTE", folds=2, seed=2)
    p = d.mean()
    num = d * (y - g0) / p - m * (1 - d) * (y - g0) / (p * (1 - m))
    assert att.theta == pytest.approx(num.sum() / (d / p).sum(), abs=1e-10)


def test_monte_carlo_unbiased_with_nominal_coverage():
    """Linear DGP, OLS learners, 5-fold cross-fitting: the PLR estimate centres on the truth and its 95% interval
    covers it about 95% of the time (150 replications; the band allows for simulation noise)."""
    est, cover = [], []
    for r in range(150):
        fit = double_ml(_plr(n=300, seed=100 + r), "y", "d", CONTROLS, folds=5, seed=r)
        est.append(fit.theta)
        lo, hi = fit.interval()
        cover.append(lo <= 1.5 <= hi)
    est = np.array(est)
    assert abs(est.mean() - 1.5) < 3 * est.std() / np.sqrt(len(est))
    assert 0.89 <= np.mean(cover) <= 0.99


def test_monte_carlo_irm_coverage():
    cover, est = [], []
    for r in range(100):
        data, *_ = _irm(n=400, seed=300 + r)
        fit = double_ml(data, "y", "d", CONTROLS, model="irm", folds=3, seed=r)
        lo, hi = fit.interval()
        cover.append(lo <= 1.0 <= hi)
        est.append(fit.theta)
    assert abs(np.mean(est) - 1.0) < 3 * np.std(est) / 10 and 0.87 <= np.mean(cover) <= 1.0


def test_scikit_learn_learners():
    pytest.importorskip("sklearn")
    from pymetrix import GradientBoosting, RandomForest

    data = _plr(n=400, seed=8)
    forest = double_ml(data, "y", "d", CONTROLS, learner="forest", folds=3, seed=1)
    lasso = double_ml(data, "y", "d", CONTROLS, learner="lasso", folds=3)
    boost = double_ml(data, "y", "d", CONTROLS, learner=GradientBoosting(trees=100), folds=3)
    assert abs(lasso.theta - 1.5) < 4 * lasso.se and abs(forest.theta - 1.5) < 0.3 and abs(boost.theta - 1.5) < 0.3
    assert "random forest" in forest.learners["l(X) = E[Y|X]"] and "lasso" in lasso.summary().notes[2]
    irm, *_ = _irm(n=400, seed=9)
    fit = double_ml(irm, "y", "d", CONTROLS, model="irm", learner=RandomForest(trees=100), learner_treatment="lasso", folds=3)
    assert "l1-penalised logit" in fit.learners["m(X) = P(D=1|X)"] and abs(fit.theta - 1.0) < 0.5


@pytest.mark.reference("double_ml", ref="DoubleML DoubleMLPLR", what="estimate and standard error", tol="1e-8")
def test_against_the_doubleml_package():
    """With the same folds and least-squares learners, DoubleML's PLR (partialling out) and IRM (ATE) agree."""
    dml = pytest.importorskip("doubleml")
    from sklearn.linear_model import LinearRegression

    data = _plr(seed=11)
    fit = double_ml(data, "y", "d", CONTROLS, folds=5, seed=4)
    frame = data.frame.reset_index()
    obj = dml.DoubleMLData(frame, "y", "d", CONTROLS)
    model = dml.DoubleMLPLR(obj, LinearRegression(), LinearRegression(), n_folds=5, score="partialling out")
    folds = fit.splits[:, 0]
    model.set_sample_splitting([[(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(5)]])
    model.fit()
    assert fit.theta == pytest.approx(float(model.coef[0]), abs=1e-8) and fit.se == pytest.approx(float(model.se[0]), rel=1e-6)
    from sklearn.linear_model import LogisticRegression

    data, *_ = _irm(seed=12)
    ate = double_ml(data, "y", "d", CONTROLS, model="irm", folds=4, seed=6)
    obj = dml.DoubleMLData(data.frame.reset_index(), "y", "d", CONTROLS)
    model = dml.DoubleMLIRM(obj, LinearRegression(), LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000), n_folds=4, score="ATE",
                            trimming_threshold=0.01)
    folds = ate.splits[:, 0]
    model.set_sample_splitting([[(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(4)]])
    model.fit()
    assert ate.theta == pytest.approx(float(model.coef[0]), abs=1e-5) and ate.se == pytest.approx(float(model.se[0]), rel=1e-4)  # our logit's tiny ridge


def test_errors():
    data = _plr()
    with pytest.raises(SpecificationError, match="needs controls"):
        double_ml(data, "y", "d", [])
    with pytest.raises(SpecificationError, match="needs an instrument"):
        double_ml(data, "y", "d", CONTROLS, model="pliv")
    with pytest.raises(SpecificationError, match="0/1 treatment"):
        double_ml(data, "y", "d", CONTROLS, model="irm")
    with pytest.raises(SpecificationError, match="learner"):
        double_ml(data, "y", "d", CONTROLS, learner="svm")
    with pytest.raises(SpecificationError, match="no series"):
        double_ml(data, "y", "nope", CONTROLS)


def test_the_dialog_records_the_call_and_the_script_replays():
    from pymetrix.commands import COMMANDS, Session
    from pymetrix.views import sections

    s = Session()
    s.objects["data"] = _plr(seed=12, clusters=20)
    s.run(COMMANDS["DoubleMachineLearning"].cls("y", "d", "x1, x2, x3", folds=3, repeats=2, cluster="g", seed=5))
    code = s.history[-1].code
    assert code == "dml = double_ml(data, 'y', 'd', ['x1', 'x2', 'x3'], folds=3, repeats=2, cluster='g', seed=5)"
    direct = double_ml(s.objects["data"], "y", "d", ["x1", "x2", "x3"], folds=3, repeats=2, seed=5, cluster="g")
    assert s.objects["dml"].theta == direct.theta and s.objects["dml"].se == direct.se
    assert [t for t, _ in sections(s.objects["dml"])][:3] == ["Summary", "Graph", "Splits"]
    namespace = {"data": s.objects["data"]}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces the estimate
    assert namespace["dml"].theta == direct.theta
    assert COMMANDS["DoubleMachineLearning"].cls("y", "d", "x1", model="pliv").validate(s) == ["the partially linear IV model needs an instrument"]


# -- the IV-type score, two-way clusters and sensitivity analysis --------------------------------------------------

def _two_way(n=600, seed=2, firms=25, years=12):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    firm, year = rng.integers(0, firms, n), rng.integers(0, years, n)
    a, b, c, e = rng.normal(size=firms), rng.normal(size=years), rng.normal(size=firms), rng.normal(size=years)
    z = rng.normal(size=n) + 0.3 * X[:, 0]
    d = X @ [0.5, -0.3, 0.2] + 0.7 * z + a[firm] + b[year] + rng.normal(size=n)  # errors correlated within firms and years,
    y = 1.5 * d + X @ [1.0, 1.0, -1.0] + c[firm] + e[year] + rng.normal(size=n)  # independent of the treatment's
    frame = pd.DataFrame(X, columns=CONTROLS).assign(d=d, y=y, z=z, id=range(n), firm=firm, year=year)
    return Dataset.from_frame(frame, entity="id")


def test_iv_type_score_by_hand():
    """IV-type: g(X) learned on Y - theta0 D (theta0 the partialling-out estimate on the same folds), then
    psi = (Y - g(X) - theta D)(D - m(X)); with least squares it gives the partialling-out estimate."""
    data = _plr(seed=13)
    fit = double_ml(data, "y", "d", CONTROLS, score="IV-type", folds=4, seed=2)
    po = double_ml(data, "y", "d", CONTROLS, folds=4, seed=2)
    assert fit.score == "IV-type" and "g(X) = E[Y - theta D|X]" in fit.learners and "IV-type" in fit.summary().notes[0]
    f = data.frame
    X, y, d = f[CONTROLS].to_numpy(), f["y"].to_numpy(), f["d"].to_numpy()
    folds = fit.splits[:, 0]
    u, v = np.empty(len(y)), np.empty(len(y))
    for k in range(4):
        te = folds == k
        u[te], v[te] = _ols_resid(X[~te], y[~te], X[te], y[te]), _ols_resid(X[~te], d[~te], X[te], d[te])
    theta0 = (u @ v) / (v @ v)
    r = np.empty(len(y))
    for k in range(4):
        te = folds == k
        r[te] = _ols_resid(X[~te], (y - theta0 * d)[~te], X[te], (y - theta0 * d)[te])
    g_resid = r + theta0 * d  # Y - g(X)
    theta = (g_resid @ v) / (d @ v)
    psi = (g_resid - theta * d) * v
    assert fit.theta == pytest.approx(theta, abs=1e-12)
    assert fit.se == pytest.approx(np.sqrt(np.mean(psi**2) / (len(y) * np.mean(d * v) ** 2)), rel=1e-10)
    assert fit.theta == pytest.approx(po.theta, abs=1e-10)  # linear learners: the two scores agree
    with pytest.raises(SpecificationError, match="interactive model's score"):
        double_ml(data, "y", "d", CONTROLS, model="irm", score="IV-type")


def test_two_way_folds_and_training_sets():
    data = _two_way()
    fit = double_ml(data, "y", "d", CONTROLS, folds=3, cluster=["firm", "year"], seed=1)
    from pymetrix.dml import _digits

    f = data.frame
    digits = _digits(fit.splits[:, 0], 3, 2)
    for j, c in enumerate(["firm", "year"]):  # each dimension's clusters stay in one of its folds
        assert all(len(np.unique(digits[f[c].to_numpy() == g, j])) == 1 for g in np.unique(f[c]))
    assert set(np.unique(fit.splits[:, 0])) == set(range(9)) and fit.cluster_counts == (25, 12) and fit.clusters == 12
    assert "two ways" in fit.summary().notes[3] and "3 x 3" in fit.summary().notes[1]
    with pytest.raises(SpecificationError, match="one or two"):
        double_ml(data, "y", "d", CONTROLS, cluster=["firm", "year", "id"])


def _doubleml_two_way_splits(frame, folds, k):
    from pymetrix.dml import _digits

    digits = _digits(folds, k, 2)
    g = frame[["firm", "year"]].to_numpy()
    fold_of = [{c: digits[g[:, j] == c][0, j] for c in np.unique(g[:, j])} for j in range(2)]
    smpls, cl = [], []
    for k1 in range(k):
        for k2 in range(k):
            test_c = [np.array([c for c in fold_of[j] if fold_of[j][c] == kk]) for j, kk in enumerate((k1, k2))]
            train_c = [np.array([c for c in fold_of[j] if fold_of[j][c] != kk]) for j, kk in enumerate((k1, k2))]
            test = np.where(np.isin(g[:, 0], test_c[0]) & np.isin(g[:, 1], test_c[1]))[0]
            train = np.where(np.isin(g[:, 0], train_c[0]) & np.isin(g[:, 1], train_c[1]))[0]
            smpls.append((train, test))
            cl.append((train_c, test_c))
    return [smpls], [cl]


@pytest.mark.reference("double_ml", ref="DoubleML (IV type, two-way clusters)",
                       what="estimate and standard error", tol="1e-10")
def test_iv_type_and_two_way_against_the_doubleml_package():
    """With the same folds and least-squares learners: DoubleML's IV-type PLR and PLIV, and its two-way clustered
    (DoubleMLData with two cluster_cols) PLR, PLIV and IRM, estimates and standard errors."""
    dml = pytest.importorskip("doubleml")
    from sklearn.linear_model import LinearRegression as LR
    from sklearn.linear_model import LogisticRegression

    data = _two_way(n=400, seed=7)
    frame = data.frame.reset_index()
    for model, kw, cls in (("plr", {}, dml.DoubleMLPLR), ("pliv", {"instrument": "z"}, dml.DoubleMLPLIV)):
        fit = double_ml(data, "y", "d", CONTROLS, model=model, score="IV-type", folds=5, seed=3, **kw)
        obj = dml.DoubleMLData(frame, "y", "d", CONTROLS, z_cols="z" if model == "pliv" else None)
        m = cls(obj, *[LR() for _ in range(3 if model == "plr" else 4)], n_folds=5, score="IV-type")
        folds = fit.splits[:, 0]
        m.set_sample_splitting([[(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(5)]])
        m.fit()
        assert fit.theta == pytest.approx(float(m.coef[0]), abs=1e-10) and fit.se == pytest.approx(float(m.se[0]), rel=1e-9)
    data = _two_way(seed=8)
    frame = data.frame.reset_index()
    for model, score in (("plr", "partialling out"), ("plr", "IV-type"), ("pliv", "partialling out"), ("irm", "ATE")):
        fr = frame.assign(d=(frame["d"] > 0).astype(float)) if model == "irm" else frame
        kw = {"instrument": "z"} if model == "pliv" else {}
        fit = double_ml(Dataset.from_frame(fr, entity="id"), "y", "d", CONTROLS, model=model, score="ATE" if model == "irm" else score, folds=3,
                        cluster=["firm", "year"], seed=5, **kw)
        obj = dml.DoubleMLData(fr, "y", "d", CONTROLS, z_cols="z" if model == "pliv" else None, cluster_cols=["firm", "year"])
        if model == "plr":
            m = dml.DoubleMLPLR(obj, LR(), LR(), *([LR()] if score == "IV-type" else []), n_folds=3, score=score)
        elif model == "pliv":
            m = dml.DoubleMLPLIV(obj, LR(), LR(), LR(), n_folds=3)
        else:
            m = dml.DoubleMLIRM(obj, LR(), LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000), n_folds=3, trimming_threshold=0.01)
        m.set_sample_splitting(*_doubleml_two_way_splits(fr, fit.splits[:, 0], 3))
        m.fit()
        tol = (1e-5, 1e-4) if model == "irm" else (1e-10, 1e-9)  # our logit's tiny ridge
        assert fit.theta == pytest.approx(float(m.coef[0]), abs=tol[0]) and fit.se == pytest.approx(float(m.se[0]), rel=tol[1]), (model, score)


def test_two_way_monte_carlo_coverage():
    """Firm and year shocks in both the treatment and the outcome's error: two-way intervals cover about 95%."""
    cover = []
    for r in range(60):
        fit = double_ml(_two_way(n=500, seed=500 + r, firms=30, years=30), "y", "d", CONTROLS, folds=2, cluster=["firm", "year"], seed=r)
        lo, hi = fit.interval()
        cover.append(lo <= 1.5 <= hi)
    assert 0.85 <= np.mean(cover) <= 1.0


@pytest.mark.reference("dml_sensitivity", ref="DoubleML sensitivity_analysis",
                       what="bounds and robustness values", tol="1e-8")
def test_sensitivity_against_the_doubleml_package():
    """Bounds, robustness values and the benchmark equal DoubleML's sensitivity_analysis and sensitivity_benchmark
    (PLR, both scores; IRM, ATE and ATT). The confidence bounds use the bound's own influence function, IF -+ c psi_S:
    DoubleML scales the score by +1/J rather than -1/J, so its lower and upper standard errors are each other's."""
    dml = pytest.importorskip("doubleml")
    from scipy.stats import norm
    from sklearn.linear_model import LinearRegression as LR
    from sklearn.linear_model import LogisticRegression

    data = _plr(seed=14)
    frame = data.frame.reset_index()
    cases = [("plr", "partialling out", data, frame), ("plr", "IV-type", data, frame)]
    irm, *_ = _irm(seed=15)
    cases += [("irm", "ATE", irm, irm.frame.reset_index()), ("irm", "ATTE", irm, irm.frame.reset_index())]
    for model, score, dset, fr in cases:
        fit = double_ml(dset, "y", "d", CONTROLS, model=model, score=score, folds=4, seed=3)
        obj = dml.DoubleMLData(fr, "y", "d", CONTROLS)
        if model == "plr":
            m = dml.DoubleMLPLR(obj, LR(), LR(), *([LR()] if score == "IV-type" else []), n_folds=4, score=score)
        else:
            m = dml.DoubleMLIRM(obj, LR(), LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000), n_folds=4, score=score,
                                trimming_threshold=0.01)
        folds = fit.splits[:, 0]
        m.set_sample_splitting([[(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(4)]])
        m.fit()
        m.sensitivity_analysis(cf_y=0.04, cf_d=0.03, rho=0.8, null_hypothesis=0.5)
        theirs = m.sensitivity_params
        s = fit.sensitivity(cf_y=0.04, cf_d=0.03, rho=0.8, null=0.5, benchmark=["x1"], data=dset)
        tol = 1e-8 if model == "plr" else 2e-4  # our logit's tiny ridge
        b = s.bounds
        assert b["theta lower"] == pytest.approx(theirs["theta"]["lower"][0], abs=tol)
        assert b["theta upper"] == pytest.approx(theirs["theta"]["upper"][0], abs=tol)
        assert b["se lower"] == pytest.approx(theirs["se"]["upper"][0], rel=tol) and b["se upper"] == pytest.approx(theirs["se"]["lower"][0], rel=tol)
        q = norm.ppf(0.95)
        assert b["ci lower"] == pytest.approx(theirs["theta"]["lower"][0] - q * theirs["se"]["upper"][0], abs=10 * tol)
        assert s.rv == pytest.approx(theirs["rv"][0], abs=1e-4)  # DoubleML minimises numerically (to about 1e-5)
        bench = m.sensitivity_benchmark(["x1"])
        for key, theirs_key in (("cf_y", "cf_y"), ("cf_d", "cf_d"), ("rho", "rho"), ("delta theta", "delta_theta")):
            assert s.benchmark.loc["x1", key] == pytest.approx(float(bench[theirs_key].iloc[0]), abs=10 * tol), (model, score, key)


def test_sensitivity_bounds_and_robustness_values_by_hand():
    data = _plr(seed=16)
    fit = double_ml(data, "y", "d", CONTROLS, folds=5, seed=4)
    s = fit.sensitivity(cf_y=0.1, cf_d=0.05, rho=0.5)
    el = fit.sensitivity_elements
    c = 0.5 * np.sqrt(0.1 * 0.05 / 0.95)
    assert s.bounds["theta lower"] == pytest.approx(fit.theta - c * el["S"][0]) and s.bounds["theta upper"] == pytest.approx(fit.theta + c * el["S"][0])
    a = fit.theta / (0.5 * el["S"][0])  # RV: v / sqrt(1 - v) = a, closed form
    assert s.rv == pytest.approx((-a**2 + np.sqrt(a**4 + 4 * a**2)) / 2, abs=1e-9)
    assert 0 < s.rva < s.rv
    assert fit.sensitivity(cf_y=0.0, cf_d=0.0).bounds["theta lower"] == pytest.approx(fit.theta)  # no confounding: no bias
    assert fit.sensitivity(rho=0.0).rv == 1.0  # uncorrelated confounding cannot move the estimate
    above = fit.sensitivity(null=fit.theta + 1)  # a null above the estimate: the upper bound moves towards it
    a = 1 / el["S"][0]
    assert above.rv == pytest.approx((-a**2 + np.sqrt(a**4 + 4 * a**2)) / 2, abs=1e-9)
    grid = s.grid()
    assert grid.shape == (31, 31) and grid.iloc[0, 0] == pytest.approx(fit.theta) and grid.iloc[-1, -1] < grid.iloc[0, 0]
    with pytest.raises(SpecificationError, match="not the IV model"):
        double_ml(data, "y", "d", CONTROLS, model="pliv", instrument="z").sensitivity()
    with pytest.raises(SpecificationError, match="give the data"):
        fit.sensitivity(benchmark=["x1"])
    with pytest.raises(SpecificationError, match="among the controls"):
        fit.sensitivity(benchmark=["z"], data=data)


def test_defaults_do_not_move():
    """The new options leave the default fit as it was: the partialling-out score, one-way clusters."""
    data = _plr(seed=4, clusters=40)
    fit = double_ml(data, "y", "d", CONTROLS, folds=5, cluster="g", seed=3)
    assert fit.score == "partialling out" and fit.cluster == "g" and fit.cluster_counts == (40,)
    same = double_ml(data, "y", "d", CONTROLS, folds=5, cluster="g", seed=3, score="partialling out")
    assert same.theta == fit.theta and same.se == fit.se


def test_the_dialogs_record_the_new_options():
    from pymetrix.commands import COMMANDS, Session
    from pymetrix.views import sections

    s = Session()
    s.objects["data"] = _two_way(n=300, seed=9)
    cls = COMMANDS["DoubleMachineLearning"].cls
    s.run(cls("y", "d", "x1, x2, x3", score="IV-type", folds=2, cluster="firm", cluster_second="year"))
    assert s.history[-1].code == "dml = double_ml(data, 'y', 'd', ['x1', 'x2', 'x3'], score='IV-type', folds=2, cluster=['firm', 'year'])"
    assert cls("y", "d", "x1", model="irm", score="IV-type").validate(s) == ["the interactive model's score is ATE or ATTE"]
    assert cls("y", "d", "x1", cluster_second="year").validate(s) == ["a second cluster dimension needs the first"]
    s.run(COMMANDS["DoubleMLSensitivityAnalysis"].cls("dml", cf_y=0.05, benchmark="x1"))
    assert s.history[-1].code == "sensitivity = dml_sensitivity(dml, cf_y=0.05, benchmark=['x1'], data=data)"
    titles = [t for t, _ in sections(s.objects["sensitivity"])]
    assert titles[:4] == ["Summary", "Graph", "Bounds", "Benchmarks"]
    namespace = {"data": s.objects["data"]}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces both
    assert namespace["sensitivity"].bounds == s.objects["sensitivity"].bounds
