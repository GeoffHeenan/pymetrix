"""Findings from the weights QA sweep (independent QA, December 2026), each against an independent reference.

W1  an infinite weight was dropped silently as if missing; it is now refused, naming the weight and the date.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")  # reference library for these tests
from scipy.special import expit  # noqa: E402

from pymetrix import IV, ML, OLS, Dataset, Equation, Logit, Poisson  # noqa: E402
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
    try:
        from pymetrix.ext.linearmodels import IVGMM, LIML

        out["liml"] = (Equation("y ~ x + end"), LIML(["end"], ["z", "q"]))
        out["gmm"] = (Equation("y ~ x + end"), IVGMM(["end"], ["z", "q"]))
    except ImportError:  # pragma: no cover - linearmodels is optional
        pass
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
