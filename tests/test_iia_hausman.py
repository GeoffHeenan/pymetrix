"""The Hausman-McFadden test of IIA after the choice logit, on Greene and Hensher's mode choice data (statsmodels'
modechoice): the subset fit against statsmodels' ConditionalLogit on the same rows (to 1e-6), the statistic against
the quadratic form by hand and against statsmodels' spec_hausman (to 1e-8), a covariance difference that is not
positive definite (a generalised inverse, reported), and the errors."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, SpecificationError, choice_logit, conditional_logit, hausman_mcfadden
from pymetrix.iia import _restricted
from pymetrix.stats.base import TestResult


@pytest.fixture(scope="module")
def modes():
    from statsmodels.datasets import modechoice

    df = modechoice.load_pandas().data
    df["mode"] = df["mode"].map({1: "air", 2: "train", 3: "bus", 4: "car"})
    df["individual"] = df["individual"].astype(int)
    return Dataset.from_frame(df, entity=["individual", "mode"])


def _statsmodels_subset(modes, drop, others, case_variables=()):
    """The conditional logit on the subset, by statsmodels: rows of the kept alternatives, cases that chose one."""
    import statsmodels.api as sm

    f = modes.frame.reset_index()
    chose = f.loc[f["choice"] == 1].set_index("individual")["mode"]
    f = f.loc[~f["mode"].isin(drop) & ~f["individual"].map(chose).isin(drop)]
    X = f[["gc", "ttme"]].copy()
    for a in others:
        X[a] = (f["mode"] == a).astype(float)
    for v in case_variables:
        for a in others:
            X[f"{v}:{a}"] = (f["mode"] == a) * f[v]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sm.ConditionalLogit(f["choice"], X, groups=f["individual"]).fit(method="newton", tol=1e-12, maxiter=200, disp=0)
    return ref, list(X.columns)


@pytest.mark.reference("hausman_mcfadden",
                       ref="statsmodels MNLogit on the restricted choice set, and spec_hausman",
                       what="restricted coefficients, standard errors and the statistic",
                       tol="1e-6")
def test_dropping_air_against_statsmodels(modes):
    """Air is the base: the subset's constants are against bus, so only the attributes are compared."""
    from statsmodels.sandbox.regression.gmm import spec_hausman

    fit = choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True, case_variables=["hinc"])
    out, names, about = _restricted(fit, ["air"])
    ref, cols = _statsmodels_subset(modes, ["air"], ["car", "train"], ["hinc"])
    assert names == cols
    assert np.allclose(out["beta"], ref.params.to_numpy(), atol=1e-6)
    assert np.allclose(np.sqrt(np.diag(out["cov"])), ref.bse.to_numpy(), rtol=1e-5)
    assert about["cases"] == 152 and not about["base kept"]
    t = hausman_mcfadden(fit, "air")
    assert isinstance(t, TestResult) and t.details["coefficients"] == "gc, ttme"
    b_s, V_s = ref.params.to_numpy()[:2], ref.cov_params().to_numpy()[:2, :2]
    b_f, V_f = np.asarray(fit.values)[:2], np.asarray(fit.cov)[:2, :2]
    by_hand = (b_s - b_f) @ np.linalg.inv(V_s - V_f) @ (b_s - b_f)
    assert t.statistic == pytest.approx(by_hand, rel=1e-5) and t.df == 2
    H, p, df = spec_hausman(b_f, out["beta"][:2], V_f, out["cov"][:2, :2])[:3]
    assert t.statistic == pytest.approx(H, rel=1e-10) and t.p_value == pytest.approx(p, rel=1e-8) and t.df == df
    assert t.details["positive definite"] and "note" not in t.details


def test_base_kept_compares_constants_and_characteristics(modes):
    """Dropping bus keeps the base (air): the constants and income terms of car and train are compared too; here the
    covariance difference is not positive definite, so the statistic uses the generalised inverse, as Stata's
    hausman does, and says so."""
    from statsmodels.sandbox.regression.gmm import spec_hausman

    fit = choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True, case_variables=["hinc"])
    t = hausman_mcfadden(fit, ["bus"])
    common = ["gc", "ttme", "car", "train", "hinc:car", "hinc:train"]
    assert t.details["coefficients"] == ", ".join(common)
    out, names, _ = _restricted(fit, ["bus"])
    ref, _ = _statsmodels_subset(modes, ["bus"], ["car", "train"], ["hinc"])
    assert np.allclose(out["beta"], ref.params.to_numpy(), atol=1e-6)
    i_f = [list(fit.names).index(c) for c in common]
    i_s = [names.index(c) for c in common]
    D = out["cov"][np.ix_(i_s, i_s)] - np.asarray(fit.cov)[np.ix_(i_f, i_f)]
    d = out["beta"][i_s] - np.asarray(fit.values)[i_f]
    assert np.linalg.eigvalsh(D).min() < 0                 # not positive definite
    assert t.statistic == pytest.approx(d @ np.linalg.pinv(D) @ d, rel=1e-10)
    H, p, df = spec_hausman(np.asarray(fit.values)[i_f], out["beta"][i_s], np.asarray(fit.cov)[np.ix_(i_f, i_f)], out["cov"][np.ix_(i_s, i_s)])[:3]
    assert t.statistic == pytest.approx(H, rel=1e-10) and t.df == df == 6 and t.p_value == pytest.approx(p, rel=1e-8)
    assert not t.details["positive definite"] and "generalised inverse" in t.details["note"]
    sub = hausman_mcfadden(fit, "bus", coefficients=["gc", "ttme"])
    assert sub.df == 2 and sub.details["coefficients"] == "gc, ttme"


def test_a_negative_statistic_is_reported(modes):
    fit = choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True, case_variables=["hinc"])
    t = hausman_mcfadden(fit, "train")
    assert t.statistic < 0 and t.p_value == 1.0 and "asymptotic assumptions" in t.details["warning"]


def test_errors(modes):
    fit = choice_logit(modes, "choice", ["gc", "ttme"], alternative_constants=True)
    with pytest.raises(SpecificationError, match="not among"):
        hausman_mcfadden(fit, "ship")
    with pytest.raises(SpecificationError, match="two alternatives"):
        hausman_mcfadden(fit, ["air", "bus", "car"])
    with pytest.raises(SpecificationError, match="not in both"):
        hausman_mcfadden(fit, "bus", coefficients=["bus"])
    f = modes.frame.reset_index()
    panel = conditional_logit(Dataset.from_frame(f, entity=["individual", "mode"]), "choice", ["gc", "ttme"], group="individual")
    with pytest.raises(SpecificationError, match="choice logit"):
        hausman_mcfadden(panel, "air")


def test_the_dialog_records_the_call_and_replays(modes):
    from pymetrix.commands import COMMANDS, Session

    s = Session()
    s.objects["modes"] = modes
    s.run(COMMANDS["FitChoiceLogit"].cls("choice", "gc, ttme", data="modes", alternative_constants=True, name="cl"))
    s.run(COMMANDS["IIATest"].cls(fit="cl", drop="air"))
    assert s.history[-1].code == "iia = hausman_mcfadden(cl, 'air')"
    direct = hausman_mcfadden(s.objects["cl"], "air")
    assert s.objects["iia"].statistic == pytest.approx(direct.statistic, rel=1e-12)
    s.run(COMMANDS["IIATest"].cls(fit="cl", drop="bus, train", coefficients="gc, ttme", name="iia2"))
    assert s.history[-1].code == "iia2 = hausman_mcfadden(cl, ['bus', 'train'], coefficients=['gc', 'ttme'])"
    assert "IIATest" in [step[1] for step in type(s.objects["cl"]).next_steps]
    namespace = {"modes": modes}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces the tests
    assert namespace["iia2"].statistic == pytest.approx(s.objects["iia2"].statistic, rel=1e-12)
    pd.testing.assert_frame_equal(namespace["iia"].to_table().to_frame(), direct.to_table().to_frame())
