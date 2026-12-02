"""Margins (pymetrix.estimation.margins), checked independently: against statsmodels' get_margeff where they
overlap (logit, probit and Poisson, average and at the means, 0/1 regressors as discrete changes), against the
closed-form derivatives for squares and interactions (the effect of x through x, x^2 and x*z), against predictions
computed by hand at chosen values, and against the old term-by-term results, which models without such terms must
reproduce exactly."""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from scipy.special import expit  # noqa: E402

from pymetrix import ML, Dataset, Equation, marginal_effects, predictive_margins  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.estimation import Logit, Multinomial, OrderedLogit, Poisson, Probit, Tobit  # noqa: E402


@pytest.fixture(scope="module")
def mroz():
    return Dataset.example("mroz")  # bundled: Mroz (1987), as in Wooldridge


def _fit(eq, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return eq.fit(data, method=ML())


def _rows(table):
    return {i: r for i, r in zip(table.index, table.rows)}


def _sm(model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp=False, maxiter=200, **kw)


@pytest.mark.parametrize("family, sm_name", [(Logit(), "Logit"), (Probit(), "Probit"), (Poisson(), "Poisson")])
@pytest.mark.parametrize("at", ["overall", "mean"])
@pytest.mark.reference("marginal_effects", ref="statsmodels get_margeff",
                       what="average marginal effects and standard errors", tol="1e-5 (s.e. 2e-3)")
def test_against_statsmodels_get_margeff(mroz, family, sm_name, at):
    import statsmodels.api as sm

    y = "kidslt6" if sm_name == "Poisson" else "inlf"
    fit = _fit(Equation(f"{y} ~ nwifeinc + educ + exper + age + city", family=family), mroz)  # city is 0/1
    X = fit.design
    res = _sm(getattr(sm, sm_name)(mroz.frame.loc[X.index, y].to_numpy(float), X.to_numpy(float)))
    me = res.get_margeff(at=at, dummy=True)
    mine = marginal_effects(fit, at="average" if at == "overall" else "mean")
    got = _rows(mine)
    for j, name in enumerate(X.columns[1:]):
        assert got[name][0] == pytest.approx(me.margeff[j], rel=1e-5, abs=1e-9)
        assert got[name][1] == pytest.approx(me.margeff_se[j], rel=2e-3)


def test_squares_and_interactions_against_the_closed_form(mroz):
    fit = _fit(Equation("inlf ~ educ + exper + exper^2 + age*educ + kidslt6", family=Logit()), mroz)
    b = dict(zip(fit.params.names, fit.params.values))
    X = fit.design.to_numpy(float)
    f = mroz.frame.loc[fit.design.index]
    p = expit(X @ fit.params.values)
    dens = p * (1 - p)
    got = _rows(fit.marginal_effects())  # age is in age*educ only: it needs the data
    assert got["exper"][0] == pytest.approx(np.mean(dens * (b["exper"] + 2 * b["exper^2"] * f["exper"])), rel=1e-6)
    assert "age" not in got and "age*educ" in got  # without the data, age*educ is a variable of its own
    full = _rows(fit.marginal_effects(data=mroz))
    assert full["educ"][0] == pytest.approx(np.mean(dens * (b["educ"] + b["age*educ"] * f["age"])), rel=1e-6)
    assert full["age"][0] == pytest.approx(np.mean(dens * b["age*educ"] * f["educ"]), rel=1e-6)
    assert full["exper"][0] == pytest.approx(got["exper"][0], rel=1e-12)
    old = _rows(fit.marginal_effects(terms=True))  # the old behaviour: each term on its own
    assert old["exper"][0] == pytest.approx(np.mean(dens * b["exper"]), rel=1e-6) and "exper^2" in old
    at_mean = _rows(fit.marginal_effects(at="mean", data=mroz))  # at the means of the variables, the terms rebuilt from them
    xbar = {v: f[v].mean() for v in ("educ", "exper", "age", "kidslt6")}
    index = (b["const"] + b["educ"] * xbar["educ"] + b["exper"] * xbar["exper"] + b["exper^2"] * xbar["exper"] ** 2
             + b["age*educ"] * xbar["age"] * xbar["educ"] + b["kidslt6"] * xbar["kidslt6"])
    pm = expit(index)
    assert at_mean["exper"][0] == pytest.approx(pm * (1 - pm) * (b["exper"] + 2 * b["exper^2"] * xbar["exper"]), rel=1e-6)


def test_a_log_term_by_hand_finite_difference(mroz):
    fit = _fit(Equation("inlf ~ educ + log(faminc) + kidslt6", family=Probit()), mroz)
    with pytest.raises(SpecificationError, match="data="):
        fit.marginal_effects(dydx=["faminc"])
    got = _rows(fit.marginal_effects(data=mroz))
    from scipy.stats import norm

    f = mroz.frame.loc[fit.design.index]
    b = fit.params.values

    def mean_p(faminc):
        X = np.column_stack([np.ones(len(f)), f["educ"], np.log(faminc), f["kidslt6"]])
        return norm.cdf(X @ b).mean()

    h = 1e-2
    assert got["faminc"][0] == pytest.approx((mean_p(f["faminc"] + h) - mean_p(f["faminc"] - h)) / (2 * h), rel=1e-5)


@pytest.mark.reference("predictive_margins", ref="hand calculation (predictions averaged over the sample)",
                       what="predictive margins, contrasts and standard errors", tol="1e-10 (s.e. 1e-6)")
def test_profiles_contrasts_and_predictive_margins(mroz):
    fit = _fit(Equation("inlf ~ educ + exper + age + kidslt6 + city", family=Logit()), mroz)
    X = fit.design.copy()
    b = fit.params.values
    table = predictive_margins(fit, at={"kidslt6": [0, 1, 2]}, contrast=True)
    got = _rows(table)
    by_hand = {}
    for k in (0, 1, 2):
        Xk = X.copy()
        Xk["kidslt6"] = k
        by_hand[k] = expit(Xk.to_numpy(float) @ b).mean()
        assert got[f"kidslt6={k}"][0] == pytest.approx(by_hand[k], rel=1e-10)
    assert got["(kidslt6=2) - (kidslt6=0)"][0] == pytest.approx(by_hand[2] - by_hand[0], rel=1e-10)
    assert table.title == "Predictive margins" and table.columns[0] == "margin"
    # effects at a grid of profiles: one row per profile and variable, the others at their observed values
    me = _rows(fit.marginal_effects(at={"age": [30, 50], "city": 1}, dydx=["educ"], contrast=True))
    assert list(me) == ["educ @ age=30, city=1", "educ @ age=50, city=1", "educ: (age=50, city=1) - (age=30, city=1)"]
    Xp = X.copy()
    Xp["age"], Xp["city"] = 30, 1
    p = expit(Xp.to_numpy(float) @ b)
    assert me["educ @ age=30, city=1"][0] == pytest.approx(np.mean(p * (1 - p)) * b[1], rel=1e-6)
    diff = me["educ: (age=50, city=1) - (age=30, city=1)"]
    assert diff[0] == pytest.approx(me["educ @ age=50, city=1"][0] - me["educ @ age=30, city=1"][0], rel=1e-10) and diff[1] > 0
    # atmeans: the others at their means; a 0/1 variable at a profile still gives its change from 0 to 1
    am = _rows(fit.marginal_effects(at={"educ": 12}, atmeans=True))
    xbar = X.mean()
    xbar["educ"] = 12
    hi, lo = xbar.copy(), xbar.copy()
    hi["city"], lo["city"] = 1, 0
    assert am["city @ educ=12"][0] == pytest.approx(expit(hi.to_numpy() @ b) - expit(lo.to_numpy() @ b), rel=1e-8)


def test_discrete_changes(mroz):
    fit = _fit(Equation("inlf ~ educ + exper + kidslt6", family=Probit()), mroz)
    from scipy.stats import norm

    X = fit.design.copy()
    b = fit.params.values

    def mean_p(**values):
        Xc = X.copy()
        for k, v in values.items():
            Xc[k] = v
        return norm.cdf(Xc.to_numpy(float) @ b).mean()

    sd = X["exper"].std(ddof=1)
    got = _rows(fit.marginal_effects(change={"educ": (12, 16), "kidslt6": 1, "exper": "sd"}))
    assert got["educ"][0] == pytest.approx(mean_p(educ=16) - mean_p(educ=12), rel=1e-10)
    assert got["kidslt6"][0] == pytest.approx(mean_p(kidslt6=X["kidslt6"] + 1) - mean_p(), rel=1e-10)
    assert got["exper"][0] == pytest.approx(mean_p(exper=X["exper"] + sd) - mean_p(), rel=1e-10)
    only = _rows(fit.marginal_effects(dydx=["educ"], change={"kidslt6": 1}))
    assert list(only) == ["educ", "kidslt6"]
    for bad, match in [({"educ": (12, 12)}, "same value"), ({"educ": 0}, "nonzero"), ({"educ": "half"}, "'sd'"), ({"wage": 1}, "not a variable")]:
        with pytest.raises(SpecificationError, match=match):
            fit.marginal_effects(change=bad)


def test_linear_equations_get_margins_with_the_identity_link(mroz):
    ols = Equation("lwage ~ educ + exper + exper^2 + educ*exper").fit(mroz)
    b = dict(zip(ols.params.names, ols.params.values))
    f = mroz.frame.loc[ols.design.index]
    got = _rows(ols.marginal_effects())
    assert got["exper"][0] == pytest.approx(b["exper"] + 2 * b["exper^2"] * f["exper"].mean() + b["educ*exper"] * f["educ"].mean(), rel=1e-6)
    a = np.zeros(len(ols.params.names))  # its standard error: the same linear combination, exactly
    names = list(ols.params.names)
    a[names.index("educ")], a[names.index("educ*exper")] = 1.0, f["exper"].mean()
    assert got["educ"][1] == pytest.approx(np.sqrt(a @ ols.params.cov @ a), rel=1e-5)
    plain = Equation("lwage ~ educ + exper").fit(mroz)
    coefs = _rows(plain.marginal_effects())
    assert coefs["educ"][0] == pytest.approx(plain.params["educ"], rel=1e-8)  # with no such terms the effects are the coefficients
    assert coefs["educ"][1] == pytest.approx(plain.params.se[1], rel=1e-5)
    pm = _rows(plain.predictive_margins(at={"educ": [12, 16]}, contrast=True))
    assert pm["(educ=16) - (educ=12)"][0] == pytest.approx(4 * plain.params["educ"], rel=1e-8)
    with pytest.raises(SpecificationError, match="fe\\(\\)"):
        Equation("lwage ~ educ + fe(city)").fit(mroz).marginal_effects()


def test_models_without_such_terms_give_the_old_numbers(mroz):
    """The old calculation (each regressor's design column moved), restated: what the defaults must still give."""
    fit = _fit(Equation("hours ~ educ + kidslt6 + city", family=Tobit(left=0)), mroz)
    from pymetrix.estimation.limited import _rebuild

    model, theta, _ = _rebuild(fit)
    X = model.inputs["X"]
    for at in ("average", "mean"):
        base = X if at == "average" else X.mean(axis=0, keepdims=True)
        got = _rows(fit.marginal_effects(at=at))
        hi, lo = base.copy(), base.copy()
        hi[:, 3], lo[:, 3] = 1.0, 0.0
        assert got["city"][0] == pytest.approx(np.mean(model.response(theta, {"X": hi}) - model.response(theta, {"X": lo})), rel=1e-12)
        h = 1e-5 * max(np.mean(np.abs(X[:, 1])), 1e-3)
        up, down = base.copy(), base.copy()
        up[:, 1] += h
        down[:, 1] -= h
        assert got["educ"][0] == pytest.approx(np.mean((model.response(theta, {"X": up}) - model.response(theta, {"X": down})) / (2 * h)), rel=1e-9)  # the finite difference is the old one; rounding aside
        assert len(fit.marginal_effects(at=at).notes) == 1


def test_ordered_and_multinomial_models_at_profiles(mroz):
    rng = np.random.default_rng(3)
    n = 600
    x, z = rng.normal(size=n), rng.integers(0, 2, n).astype(float)
    latent = 0.8 * x - 0.5 * z + 0.6 * x * z + rng.logistic(size=n)
    frame = pd.DataFrame({"i": range(n), "x": x, "z": z, "y": np.digitize(latent, [-1.0, 0.5]).astype(float)})
    data = Dataset.from_frame(frame, entity="i")
    ordered = _fit(Equation("y ~ x + z + x*z", family=OrderedLogit()), data)
    table = ordered.marginal_effects(at={"z": [0, 1]}, dydx=["x"], contrast=True)
    got = _rows(table)
    assert sum(got[f"x: P({j}) @ z=1"][0] for j in range(3)) == pytest.approx(0.0, abs=1e-8)
    assert got["x: P(2): (z=1) - (z=0)"][0] == pytest.approx(got["x: P(2) @ z=1"][0] - got["x: P(2) @ z=0"][0], rel=1e-10)
    pm = _rows(predictive_margins(ordered, at={"z": [0, 1]}))
    assert sum(pm[f"P({j}) @ z=0"][0] for j in range(3)) == pytest.approx(1.0, rel=1e-10)
    mnl = _fit(Equation("y ~ x + z", family=Multinomial()), data)
    assert len(mnl.marginal_effects(at={"z": [0, 1]}, dydx="x").index) == 6


def test_refusals(mroz):
    fit = _fit(Equation("inlf ~ educ + kidslt6", family=Logit()), mroz)
    with pytest.raises(SpecificationError, match="not a variable"):
        fit.marginal_effects(at={"wage": 3})
    with pytest.raises(SpecificationError, match="two values"):
        fit.marginal_effects(contrast=True)
    with pytest.raises(SpecificationError, match="at="):
        fit.marginal_effects(at="median")
    with pytest.raises(SpecificationError, match="list of numbers"):
        fit.marginal_effects(at={"educ": "twelve"})
    with pytest.raises(SpecificationError, match="no regressors"):
        _fit(Equation("inlf ~ 1", family=Logit()), mroz).marginal_effects()


def test_the_dialog_records_the_call_and_replays(mroz, tmp_path):
    from pymetrix.commands import Session
    from pymetrix.commands.micro import Margins

    s = Session()
    s.objects["mroz"] = mroz
    s.objects["logit"] = _fit(Equation("inlf ~ educ + exper + exper^2 + kidslt6 + log(faminc)", family=Logit()), mroz)
    cmd = Margins("logit", values="kidslt6: 0 1, educ: 12", dydx="exper, faminc", change="faminc: 10000 20000", contrast=True, data="mroz",
                  name="me")
    assert cmd.validate(s) == []
    s.run(cmd)
    code = s.history[-1].code
    assert "marginal_effects(logit" in code and "'kidslt6': [0.0, 1.0]" in code and "data=mroz" in code and "contrast=True" in code
    direct = marginal_effects(s.objects["logit"], at={"kidslt6": [0, 1], "educ": 12}, data=mroz, dydx=["exper", "faminc"],
                              change={"faminc": (10000, 20000)}, contrast=True)
    assert s.objects["me"].rows == direct.rows and s.objects["me"].index == direct.index
    s.run(Margins("logit", kind="predictions", values="kidslt6: 0 1 2", at="mean", name="pm"))
    assert "predictive_margins(logit" in s.history[-1].code and "atmeans=True" in s.history[-1].code
    assert Margins("logit", kind="predictions", dydx="educ").validate(s)
    assert Margins("logit", contrast=True).validate(s)
    assert Margins("logit", change="educ: 1 2 3").validate(s)
    namespace = {"mroz": mroz, "logit": s.objects["logit"]}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces the margins
    assert np.allclose(np.asarray(namespace["me"].rows, float), np.asarray(direct.rows, float), rtol=1e-10)
    from pymetrix.views import sections

    assert sections(s.objects["me"])  # a Table: shown as it is
