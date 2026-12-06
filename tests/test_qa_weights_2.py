"""Findings from the weights QA sweep (independent QA, December 2026), each against an independent reference.

W1  an infinite weight was dropped silently as if missing; it is now refused, naming the weight and the date.
W2  the linearmodels estimators returned weights=None, so backtests refitted them unweighted.
W3  the summary and reports did not say a fit was weighted, by what, or what the weights are.
W4  likelihood models had one meaning for weights; ML(weight_kind=...) now says sampling (the default, as before
    for the fit and robust covariance; AIC, BIC and the LR test NaN) or frequency (BIC with n = sum of w).
W5  under frequency weights the white covariance sums w s s', the replicated data's HC0.
W6  margins of a weighted likelihood fit average with the weights (and linear margins use the untransformed design).
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")  # reference library for these tests
from scipy.special import expit  # noqa: E402

from pymetrix import IV, ML, OLS, Dataset, Equation, Logit, Poisson, Probit  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402


def close(actual, expected, atol=1e-9, rtol=1e-8):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


@pytest.fixture
def frame():
    rng = np.random.default_rng(126)
    n = 160
    z, q, u, e, x = rng.normal(size=(5, n))
    end = 0.7 * z - 0.3 * q + u
    y = 2 + 0.8 * x + 1.6 * end + 0.4 * u + e
    prob = expit(-0.5 + 0.7 * x)
    w = np.where(x > 0, 5, 1)
    rng = np.random.default_rng(127)
    return pd.DataFrame(dict(y=y, x=x, z=z, q=q, end=end, w=w.astype(float), g=np.arange(n) // 8,
                             bin=rng.binomial(1, prob), count=rng.poisson(np.exp(0.1 + 0.45 * x))),
                        index=pd.period_range("1994Q1", periods=n, freq="Q", name="time"))


def data(frame):
    return Dataset.from_frame(frame)


# W1: an infinite weight is refused before the missing-value rule

def _methods():
    out = {"ols": (Equation("y ~ x + end"), OLS()),
           "nls": (Equation("y ~ a + b*x", params=["a", "b"]), OLS()),
           "2sls": (Equation("y ~ x + end"), IV(["end"], ["z", "q"])),
           "logit": (Equation("bin ~ x", family=Logit()), ML()),
           "poisson": (Equation("count ~ x", family=Poisson()), ML())}
    import importlib.util

    if importlib.util.find_spec("linearmodels") is not None:  # optional (pymetrix[panel]); the adapters import it on use
        from pymetrix.ext.linearmodels import IVGMM, LIML

        out["liml"] = (Equation("y ~ x + end"), LIML(["end"], ["z", "q"]))
        out["gmm"] = (Equation("y ~ x + end"), IVGMM(["end"], ["z", "q"]))
    return out


@pytest.mark.parametrize("method", ["ols", "nls", "2sls", "liml", "gmm", "logit", "poisson"])
@pytest.mark.parametrize("invalid", [np.inf, -np.inf])
def test_an_infinite_weight_is_refused_naming_the_weight_and_date(frame, method, invalid):
    methods = _methods()
    if method not in methods:
        pytest.skip("linearmodels is not installed")
    eq, fit_method = methods[method]
    f = frame.copy()
    f.loc[f.index[6], "w"] = invalid  # 1995Q3
    with pytest.raises(SpecificationError, match=r"weight 'w' must be finite.*1995Q3"):
        eq.fit(data(f), method=fit_method, weights="w")


def test_an_infinite_weight_outside_the_sample_is_not_looked_at(frame):
    f = frame.copy()
    f.loc[f.index[6], "w"] = np.inf
    fit = Equation("y ~ x + end").fit(data(f), weights="w", span=("1996Q1", None))
    assert fit.provenance.nobs == len(f.loc["1996Q1":])


def test_zero_and_missing_weights_keep_their_handling(frame):
    import statsmodels.api as sm

    f = frame.copy()
    f.loc[f.index[6], "w"] = 0.0
    f.loc[f.index[9], "w"] = np.nan
    fit = Equation("y ~ x + end").fit(data(f), weights="w")
    v = f.dropna().loc[lambda k: k.w > 0]
    ref = sm.WLS(v.y, sm.add_constant(v[["x", "end"]]), weights=v.w).fit()
    close(fit.params.values, ref.params)
    assert fit.provenance.nobs == len(f) - 2
    assert fit.provenance.dropped_rows["by_reason"]["zero weight"] == 1


# W2: the linearmodels adapters record their weights, and a backtest refits with them

def _weighted_frame(frame):
    f = frame.copy()
    f.loc[f.index[6], "w"] = 0
    f.loc[f.index[20], "w"] = np.nan
    f.loc[f.index[31], "z"] = np.nan
    return f, f.dropna().loc[lambda q: q.w > 0]


@pytest.mark.parametrize("kind", ["liml", "gmm"])
def test_linearmodels_iv_adapters_record_their_weights(frame, kind):
    import statsmodels.api as sm

    iv = pytest.importorskip("linearmodels.iv")
    from pymetrix.ext.linearmodels import IVGMM, LIML

    f, v = _weighted_frame(frame)
    args = (v.y, sm.add_constant(v[["x"]]), v[["end"]], v[["z", "q"]])
    if kind == "liml":
        method, ref = LIML(["end"], ["z", "q"]), iv.IVLIML(*args, weights=v.w).fit(cov_type="unadjusted", debiased=True)
    else:
        method, ref = IVGMM(["end"], ["z", "q"]), iv.IVGMM(*args, weights=v.w).fit(cov_type="robust", debiased=True)
    fit = Equation("y ~ x + end").fit(data(f), method=method, weights="w")
    names = list(fit.params.names)
    close(fit.params.values, ref.params[names])
    close(fit.params.cov, ref.cov.loc[names, names])
    assert fit.provenance.nobs == len(v) == 157
    assert fit.weights == "w"


@pytest.mark.parametrize("kind", ["re", "between", "first-difference"])
def test_linearmodels_panel_adapters_record_their_weights(frame, kind):
    panel = pytest.importorskip("linearmodels.panel")
    from pymetrix.ext.linearmodels import Between, FirstDifference, RandomEffects

    f = frame.reset_index(drop=True).assign(id=np.arange(len(frame)) // 8, year=2000 + np.arange(len(frame)) % 8, const=1.0)
    f.loc[13, "w"] = 0.0
    f.loc[22, "w"] = np.nan
    v = f.dropna().loc[lambda q: q.w > 0].set_index(["id", "year"])
    cls, method = {"re": (panel.RandomEffects, RandomEffects()), "between": (panel.BetweenOLS, Between()),
                   "first-difference": (panel.FirstDifferenceOLS, FirstDifference())}[kind]
    names = ["x", "end"] if kind == "first-difference" else ["const", "x", "end"]
    ref = cls(v.y, v[names], weights=v.w).fit()
    got = Equation("y ~ x + end").fit(Dataset.from_frame(f, entity="id", time="year", freq="Y"), method=method, weights="w")
    close(got.params.values, ref.params[names])
    close(got.params.cov, ref.cov.loc[names, names])
    assert got.stats["nobs"] == ref.nobs
    assert got.weights == "w"


@pytest.mark.parametrize("kind", ["liml", "gmm"])
def test_a_weighted_adapter_backtest_refits_with_the_weights(frame, kind):
    """Before: the refit at each origin was unweighted (LIML 1.816330, GMM 1.816246 at the first origin)."""
    import statsmodels.api as sm

    iv = pytest.importorskip("linearmodels.iv")
    from pymetrix import backtest
    from pymetrix.ext.linearmodels import IVGMM, LIML

    cls, method = (iv.IVLIML, LIML(["end"], ["z", "q"])) if kind == "liml" else (iv.IVGMM, IVGMM(["end"], ["z", "q"]))
    d = data(frame)
    fit = Equation("y ~ x + end").fit(d, method=method, weights="w")
    origins = frame.index[[100, 101, 102]]
    result = backtest(fit, d, (str(origins[0]), str(origins[-1])), horizon=1)
    for i, origin in enumerate(origins):
        f = frame.loc[:origin]
        ref = cls(f.y, sm.add_constant(f[["x"]]), f[["end"]], f[["z", "q"]], weights=f.w).fit()
        future = frame.loc[origin + 1]
        target = ref.params[["const", "x", "end"]].to_numpy() @ [1.0, future.x, future.end]
        close(result.errors.iloc[i].forecast, target)
    assert result.errors.iloc[0].forecast == pytest.approx({"liml": 1.783685, "gmm": 1.789172}[kind], abs=1e-6)


# W4-W6: likelihood models take sampling (default) or frequency weights. Frequency weights are checked against
# statsmodels on the rows physically replicated w times; sampling weights against a hand calculation.

def _replicated(frame):
    return frame.iloc[np.repeat(np.arange(len(frame)), frame.w.to_numpy(int))]


FAMILIES = {"logit": (Logit, "bin"), "probit": (Probit, "bin"), "poisson": (Poisson, "count")}


@pytest.mark.parametrize("family", ["logit", "probit", "poisson"])
def test_frequency_weights_give_the_replicated_fit_and_bic(frame, family):
    """Before (one meaning for every weight): BIC 686.299140 / 686.312018 / 1672.426084, penalised with n = 160 rows;
    the replicated data's are 688.686985 / 688.699863 / 1674.813929 (n = 528)."""
    import statsmodels.api as sm

    cls, y = FAMILIES[family]
    v = _replicated(frame)
    routine = {"logit": sm.Logit, "probit": sm.Probit, "poisson": sm.Poisson}[family]
    ref = routine(v[y], sm.add_constant(v[["x"]])).fit(disp=False)
    fit = Equation(f"{y} ~ x", family=cls()).fit(data(frame), method=ML(weight_kind="frequency"), weights="w")
    close(fit.params.values, ref.params, atol=1e-7)
    close(fit.params.cov, ref.cov_params(), atol=1e-7)
    close([fit.stats["loglike"], fit.stats["aic"], fit.stats["bic"], fit.stats["lr"]],
          [ref.llf, ref.aic, ref.bic, ref.llr], atol=1e-7)
    close(fit.stats["lr_pvalue"], ref.llr_pvalue, atol=1e-9)
    assert fit.stats["bic"] == pytest.approx({"logit": 688.686985, "probit": 688.699863, "poisson": 1674.813929}[family], abs=1e-6)
    assert fit.stats["nobs"] == 160 and fit.stats["nobs_effective"] == 528 == ref.nobs


@pytest.mark.parametrize("family", ["logit", "probit", "poisson"])
def test_sampling_weights_keep_the_fit_and_report_no_criteria(frame, family):
    """The default: estimates and covariance as before (those of the replicated rows' likelihood), log likelihood
    kept as a pseudo-likelihood, AIC, BIC, Hannan-Quinn and the LR test NaN rather than a misleading number."""
    cls, y = FAMILIES[family]
    eq = Equation(f"{y} ~ x", family=cls())
    sampling = eq.fit(data(frame), method=ML(), weights="w")
    frequency = eq.fit(data(frame), method=ML(weight_kind="frequency"), weights="w")
    close(sampling.params.values, frequency.params.values, atol=0, rtol=0)
    close(sampling.params.cov, frequency.params.cov, atol=0, rtol=0)
    assert sampling.stats["loglike"] == frequency.stats["loglike"]
    assert all(np.isnan(sampling.stats[k]) for k in ("aic", "bic", "hq", "lr", "lr_pvalue"))
    assert "nobs_effective" not in sampling.stats
    unweighted = eq.fit(data(frame), method=ML())
    assert all(np.isfinite(unweighted.stats[k]) for k in ("aic", "bic", "hq", "lr", "lr_pvalue"))


def test_sampling_weight_robust_covariance_is_unchanged(frame):
    """Sampling weights' white covariance is the sandwich of the weighted scores (w s)(w s)', by hand: SEs
    0.223366388 / 0.223348931 as before this change."""
    fit = Equation("bin ~ x", family=Logit()).fit(data(frame), method=ML(cov="white"), weights="w")
    X = np.column_stack([np.ones(len(frame)), frame.x])
    w, y = frame.w.to_numpy(), frame.bin.to_numpy()
    mu = expit(X @ fit.params.values)
    bread = np.linalg.inv((X * (w * mu * (1 - mu))[:, None]).T @ X)
    S = X * (w * (y - mu))[:, None]
    close(fit.params.cov, bread @ S.T @ S @ bread)
    close(fit.params.se, [0.223366388, 0.223348931], atol=1e-9)


def test_frequency_weight_robust_covariance_equals_replication(frame):
    """Before (sampling only): SEs 0.223366388 / 0.223348931; the replicated rows' HC0 are 0.128265553 / 0.129596570."""
    import statsmodels.api as sm

    v = _replicated(frame)
    ref = sm.GLM(v.bin, sm.add_constant(v[["x"]]), family=sm.families.Binomial()).fit(cov_type="HC0")
    fit = Equation("bin ~ x", family=Logit()).fit(data(frame), method=ML(cov="white", weight_kind="frequency"), weights="w")
    close(fit.params.values, ref.params, atol=1e-7)
    close(fit.params.se, ref.bse, atol=1e-7)
    close(fit.params.se, [0.128265553, 0.129596570], atol=1e-8)


def test_frequency_weight_robust_covariance_of_a_limited_model_equals_replication(frame):
    import statsmodels.api as sm
    from pymetrix.estimation.families import NegativeBinomial

    rng = np.random.default_rng(127)
    f = frame.assign(nb=rng.negative_binomial(1.7, 1.7 / (1.7 + np.exp(0.2 + 0.6 * frame.x.to_numpy()))))
    v = _replicated(f)
    ref = sm.NegativeBinomial(v.nb, sm.add_constant(v[["x"]])).fit(disp=False, cov_type="HC0")
    eq = Equation("nb ~ x", family=NegativeBinomial())
    fit = eq.fit(data(f), method=ML(cov="white", weight_kind="frequency"), weights="w")
    close(fit.params.values, ref.params, atol=5e-6)
    close(fit.params.se, ref.bse, atol=5e-6)
    close(fit.stats["bic"], ref.bic, atol=1e-6)
    sampling = eq.fit(data(f), method=ML(cov="white"), weights="w")
    assert np.all(sampling.params.se > fit.params.se) and np.isnan(sampling.stats["bic"])


def test_clustered_covariance_is_the_same_under_both_kinds_and_equals_replication(frame):
    """Copies of a row share its cluster, so the clustered meat sums each row's w s by group under either kind."""
    import statsmodels.api as sm
    from pymetrix import Cluster

    eq = Equation("bin ~ x", family=Logit())
    fits = [eq.fit(data(frame), method=ML(cov=Cluster("g"), weight_kind=kind), weights="w") for kind in ("sampling", "frequency")]
    close(fits[0].params.cov, fits[1].params.cov, atol=0, rtol=0)
    v = _replicated(frame)
    ref = sm.GLM(v.bin, sm.add_constant(v[["x"]]), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": v.g.to_numpy(), "use_correction": False})
    G = frame.g.nunique()
    close(fits[1].params.cov, ref.cov_params() * G / (G - 1), atol=1e-8)


@pytest.mark.parametrize("kind", ["sampling", "frequency"])
@pytest.mark.parametrize("at", ["average", "mean"])
def test_margins_of_a_weighted_fit_average_with_the_weights(frame, kind, at):
    """Before (unweighted averages): average effect 0.179400555 (SE 0.018794659), at the means 0.208855358
    (0.029132320); the replicated rows' are 0.192980174 (0.023992931) and 0.213716644 (0.031970713). Both kinds
    average with the weights; the classic covariance, and so the delta-method SE, is the same under both."""
    import statsmodels.api as sm

    v = _replicated(frame)
    ref = sm.Logit(v.bin, sm.add_constant(v[["x"]])).fit(disp=False).get_margeff(at="overall" if at == "average" else "mean")
    fit = Equation("bin ~ x", family=Logit()).fit(data(frame), method=ML(weight_kind=kind), weights="w")
    table = fit.marginal_effects(at=at)
    close(table.rows[0][:2], [ref.margeff[0], ref.margeff_se[0]], atol=2e-6)
    expected = {"average": [0.192980174, 0.023992931], "mean": [0.213716644, 0.031970713]}[at]
    close(table.rows[0][:2], expected, atol=2e-6)
    assert any("Weighted by w" in note for note in table.notes)


def test_margins_of_a_weighted_limited_model_average_with_the_weights(frame):
    """An ordered logit's average predicted probabilities, by hand from the fit's own predictions."""
    from pymetrix.estimation import predictive_margins
    from pymetrix.estimation.families import OrderedLogit

    rng = np.random.default_rng(127)
    f = frame.assign(grp=np.digitize(frame.x + rng.logistic(size=len(frame)), [-0.6, 0.7]))
    fit = Equation("grp ~ x", family=OrderedLogit()).fit(data(f), method=ML(weight_kind="frequency"), weights="w")
    probabilities = fit.predict(data(f))
    margins = predictive_margins(fit)
    close([row[0] for row in margins.rows], np.average(probabilities.to_numpy(), axis=0, weights=f.w), atol=1e-9)


def test_linear_margins_stay_unweighted(frame):
    """Least-squares weights are relative inverse variances: they say how precise a row is, not how many it stands
    for, so a weighted linear equation's average effect of x through x and x^2 is the plain sample average."""
    f = frame.assign(w=np.exp(frame.x))
    fit = Equation("y ~ x + x^2").fit(data(f), weights="w")
    b = fit.params.as_dict()
    effect = fit.marginal_effects().rows[0][0]
    close(effect, b["x"] + 2 * b["x^2"] * f.x.mean(), atol=1e-7)  # before: b["x"] alone, from the sqrt(w)-scaled design
    from pymetrix.estimation import predictive_margins

    close(predictive_margins(fit).rows[0][0], fit.fitted.mean(), atol=1e-9)  # before: the mean of sqrt(w) times them


def test_a_likelihood_ratio_test_needs_frequency_weights(frame):
    import statsmodels.api as sm
    from pymetrix import compare

    small, big = Equation("bin ~ 1", family=Logit()), Equation("bin ~ x", family=Logit())
    with pytest.raises(SpecificationError, match="not valid with sampling weights"):
        compare(small.fit(data(frame), method=ML(), weights="w"), big.fit(data(frame), method=ML(), weights="w"), test="lr")
    method = ML(weight_kind="frequency")
    result = compare(small.fit(data(frame), method=method, weights="w"), big.fit(data(frame), method=method, weights="w"), test="lr")
    v = _replicated(frame)
    ref = sm.Logit(v.bin, sm.add_constant(v[["x"]])).fit(disp=False)
    close(result.statistic, ref.llr, atol=1e-7)


@pytest.mark.parametrize("family", ["ordered", "multinomial", "nb", "zip"])
def test_frequency_weighted_limited_models_match_replication(frame, family):
    import statsmodels.api as sm
    from statsmodels.discrete.count_model import ZeroInflatedPoisson as RefZIP
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    from pymetrix.estimation.families import Multinomial, NegativeBinomial, OrderedLogit, ZeroInflatedPoisson

    rng = np.random.default_rng(127)
    x = frame.x.to_numpy()
    f = frame.assign(grp=np.digitize(x + rng.logistic(size=len(x)), [-0.6, 0.7]),
                     nb=rng.negative_binomial(1.7, 1.7 / (1.7 + np.exp(0.2 + 0.6 * x))),
                     zip=rng.poisson(np.exp(0.2 + 0.55 * x)) * rng.binomial(1, 0.75, size=len(x)))
    fam, y = {"ordered": (OrderedLogit, "grp"), "multinomial": (Multinomial, "grp"), "nb": (NegativeBinomial, "nb"),
              "zip": (ZeroInflatedPoisson, "zip")}[family]
    v = _replicated(f)
    if family == "ordered":
        ref = OrderedModel(v[y], v[["x"]], distr="logit").fit(method="bfgs", disp=False, gtol=1e-8)
        future = f[["x"]]
    else:
        model = {"multinomial": sm.MNLogit, "nb": sm.NegativeBinomial, "zip": RefZIP}[family]
        ref = model(v[y], sm.add_constant(v[["x"]])).fit(disp=False)
        future = sm.add_constant(f[["x"]])
    fit = Equation(f"{y} ~ x", family=fam()).fit(data(f), method=ML(weight_kind="frequency"), weights="w")
    close(fit.stats["loglike"], ref.llf, atol=2e-5)
    close(fit.stats["bic"], -2 * ref.llf + fit.stats["k"] * np.log(528), atol=5e-5)
    close(fit.predict(data(f)), ref.predict(future), atol=5e-4, rtol=0)


# W3: the summary, reports and provenance say a fit was weighted, by what and what the weights are

def test_weighted_replay_and_report_identify_the_weight(frame, tmp_path):
    """Before: 0 of 2 reporting surfaces (summary, Markdown report) named the weight variable or kind."""
    import statsmodels.api as sm

    from pymetrix.commands import ExportReport, FitEquation, LoadData, Session
    from pymetrix.commands.project import load_project, save_project

    path = tmp_path / "data.csv"
    frame.to_csv(path)
    s = Session()
    s.run(LoadData(str(path), time="time", freq="Q"))
    direct = s.run(FitEquation("y ~ x + end", weights="w", name="fit"))
    ref = sm.WLS(frame.y, sm.add_constant(frame[["x", "end"]]), weights=frame.w).fit()
    proj = save_project(s, tmp_path / "p.pymx")
    replay = Session()
    replay.run_code(s.script())
    for session in (s, replay, load_project(proj)):
        got = session["fit"]
        close(got.params.values, ref.params)
        assert got.weights == "w"
        assert got.provenance.weights == {"name": "w", "kind": "relative inverse variance", "rows": 160, "total": 528.0}
    assert "Weights: w (relative inverse variance)" in direct.summary().notes
    import importlib.util

    for suffix in ("md", "html") + (("xlsx",) if importlib.util.find_spec("openpyxl") else ()):  # Excel: pymetrix[report]
        report = tmp_path / f"r.{suffix}"
        s.run(ExportReport("fit", path=str(report)))
        if suffix == "xlsx":
            from openpyxl import load_workbook

            text = "\n".join(str(c.value) for ws in load_workbook(report) for row in ws.iter_rows() for c in row if c.value)
        else:
            text = report.read_text()
        if suffix == "html":  # the statistics as a list of labels and values (summary_layout)
            assert ">Weights<" in text and ">w (relative inverse variance)<" in text
        else:
            assert "Weights: w (relative inverse variance)" in text, suffix
    provenance = direct.provenance.table()
    assert any("relative inverse variance; total 528 over 160 rows" in str(cell) for row in provenance.rows for cell in row)


def test_the_summary_says_what_likelihood_weights_are(frame):
    eq = Equation("bin ~ x", family=Logit())
    sampling = eq.fit(data(frame), method=ML(), weights="w").summary()
    assert "Weights: w (sampling weights)" in sampling.notes
    assert any(n.startswith("With sampling weights the log likelihood is a pseudo-likelihood") for n in sampling.notes)
    assert not any(n.startswith(("Schwarz", "Akaike", "Hannan", "LR statistic")) for n in sampling.notes)
    frequency = eq.fit(data(frame), method=ML(weight_kind="frequency"), weights="w").summary()
    assert "Weights: w (frequency weights: 160 rows stand for 528 observations)" in frequency.notes
    assert any(n.startswith("Schwarz criterion: 688.6870") for n in frequency.notes)
    assert not any("Weights" in n for n in eq.fit(data(frame), method=ML()).summary().notes)


def test_the_estimate_step_records_the_weight_kind(frame, tmp_path):
    from pymetrix.commands import FitEquation, LoadData, Session
    from pymetrix.commands.project import load_project, save_project

    path = tmp_path / "data.csv"
    frame.to_csv(path)
    s = Session()
    s.run(LoadData(str(path), time="time", freq="Q"))
    s.run(FitEquation("bin ~ x", method="ML", family="logit", weights="w", name="sampled"))
    s.run(FitEquation("bin ~ x", method="ML", family="logit", weights="w", weight_kind="frequency", name="counted"))
    script = s.script()
    assert script.count("weight_kind") == 1 and "weight_kind='frequency'" in script  # the default is left out
    replay = Session()
    replay.run_code(script)
    for session in (s, replay, load_project(save_project(s, tmp_path / "p.pymx"))):
        assert session["sampled"].method.weight_kind == "sampling" and np.isnan(session["sampled"].stats["bic"])
        assert session["counted"].method.weight_kind == "frequency"
        close(session["counted"].stats["bic"], 688.686985, atol=1e-6)
    assert FitEquation("y ~ x", weights="w", weight_kind="frequency").validate(s) == [
        "OLS's weights are relative inverse variances: Weight kind is for ML families"]


def test_a_backtest_of_a_frequency_weighted_fit_refits_with_frequency_weights(frame):
    from pymetrix import backtest

    d = data(frame)
    fit = Equation("bin ~ x", family=Logit()).fit(d, method=ML(cov="white", weight_kind="frequency"), weights="w")
    result = backtest(fit, d, (str(frame.index[120]), str(frame.index[121])), horizon=1)
    assert result.provenance.spec["fit specification"]["weight_kind"] == "frequency"
    refit = Equation("bin ~ x", family=Logit()).fit(d, method=ML(cov="white", weight_kind="frequency"), weights="w",
                                                    span=(None, str(frame.index[120])))
    close(result.errors.iloc[0].forecast, refit.predict(d).loc[frame.index[121]])
