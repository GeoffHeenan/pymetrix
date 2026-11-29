"""HC2 to HC5 with absorbed fixed effects, and Cribari-Neto's HC4 and HC5.

Checks: with fe() terms, statsmodels' ``cov_type="HC2"`` and ``"HC3"`` on least squares with the effects as explicit
dummies (one and two fe() terms, unbalanced, to 1e-10); HC4 and HC5 against the hand formulas of R's
``sandwich::vcovHC`` (``type="HC4"``, ``"HC5"``: n h_ii / k with k the columns of the dummy regression), with and
without fixed effects; the refusal of more fixed-effect levels than the limit.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402

from pymetrix import OLS, Dataset, Equation  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.estimation.covariance import fixed_effect_leverage  # noqa: E402


@pytest.fixture(scope="module")
def cross():
    rng = np.random.default_rng(7)
    n = 160
    firm = rng.choice([f"f{i}" for i in range(9)], size=n, p=np.r_[0.3, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05])
    year = rng.choice([f"y{i}" for i in range(5)], size=n)
    x = rng.normal(size=n) * (1 + (firm == "f8"))
    z = rng.standard_t(3, size=n)
    eff = pd.Series(firm).map({f"f{i}": rng.normal() for i in range(9)}).to_numpy()
    y = 1 + 0.5 * x - 0.2 * z + eff + rng.normal(size=n) * (1 + np.abs(x))
    frame = pd.DataFrame({"id": np.arange(n), "y": y, "x": x, "z": z, "firm": firm, "year": year})
    return Dataset.from_frame(frame, entity="id")


def _dummies(data, *names):
    frame = data.frame
    parts = [pd.get_dummies(frame[names[0]], dtype=float)]
    parts += [pd.get_dummies(frame[n], dtype=float, drop_first=True) for n in names[1:]]
    return pd.concat([frame[["x", "z"]], *parts], axis=1)


def _hand(X, u, kind):
    """R sandwich's meatHC: omega_i from h_ii and n h_ii / k, k = ncol(X)."""
    n, k = X.shape
    B = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, B, X)
    d = n * h / k
    if kind == "hc4":
        omega = u**2 / (1 - h) ** np.minimum(4, d)
    else:
        omega = u**2 / np.sqrt((1 - h) ** np.minimum(d, max(4, n * 0.7 * h.max() / k)))
    return B @ (X.T * omega) @ X @ B


@pytest.mark.parametrize("kind", ["hc2", "hc3"])
@pytest.mark.parametrize("effects", [("firm",), ("firm", "year")])
def test_fixed_effects_match_the_dummy_regression(cross, kind, effects):
    fe = " + ".join(f"fe({e})" for e in effects)
    fit = Equation(f"y ~ x + z + {fe}").fit(cross, method=OLS(cov=kind))
    ref = sm.OLS(cross["y"], _dummies(cross, *effects)).fit(cov_type=kind.upper())
    np.testing.assert_allclose(fit.params.cov, ref.cov_params().loc[["x", "z"], ["x", "z"]].to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("kind", ["hc4", "hc5"])
@pytest.mark.parametrize("effects", [(), ("firm",), ("firm", "year")])
def test_hc4_hc5_match_the_hand_formula(cross, kind, effects):
    fe = "".join(f" + fe({e})" for e in effects)
    fit = Equation(f"y ~ x + z{fe}").fit(cross, method=OLS(cov=kind))
    X = (_dummies(cross, *effects) if effects else sm.add_constant(cross.frame[["x", "z"]])).to_numpy(float)
    u = cross["y"].to_numpy() - X @ np.linalg.lstsq(X, cross["y"].to_numpy(), rcond=None)[0]
    V = _hand(X, u, kind)
    sel = [0, 1] if effects else slice(None)
    names = ["x", "z"] if effects else ["const", "x", "z"]
    assert list(fit.params.names) == names
    np.testing.assert_allclose(fit.params.cov, V[np.ix_(sel, sel)] if effects else V, rtol=1e-10)


def test_hc4_hc5_on_mroz_differ_from_hc3_where_leverage_is_high():
    mroz = Dataset.example("mroz")
    eq = Equation("hours ~ educ + exper + kidslt6 + nwifeinc")
    se = {k: eq.fit(mroz, method=OLS(cov=k)).params.se for k in ("hc3", "hc4", "hc5")}
    assert np.all(se["hc4"] > 0) and np.all(se["hc5"] > 0)
    assert not np.allclose(se["hc3"], se["hc4"])


def test_one_way_leverage_is_one_over_group_size():
    codes = np.array([0, 0, 1, 1, 1, 2])
    np.testing.assert_allclose(fixed_effect_leverage([codes]), [1 / 2, 1 / 2, 1 / 3, 1 / 3, 1 / 3, 1])


def test_two_way_leverage_is_the_dummy_projection():
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 6, 50), rng.integers(0, 4, 50)
    D = np.column_stack([np.eye(6)[a], np.eye(4)[b]])
    np.testing.assert_allclose(fixed_effect_leverage([a, b]), np.diag(D @ np.linalg.pinv(D)), atol=1e-12)


def test_too_many_levels_are_refused():
    codes = np.arange(40)
    with pytest.raises(SpecificationError, match="levels"):
        fixed_effect_leverage([codes, codes % 7], limit=30)


def test_singleton_group_has_leverage_one(cross):
    frame = cross.frame.reset_index().assign(firm=lambda f: np.where(np.arange(160) == 0, "alone", f["firm"]))
    data = Dataset.from_frame(frame, entity="id")
    with pytest.raises(SpecificationError, match="leverage 1"):
        Equation("y ~ x + fe(firm)").fit(data, method=OLS(cov="hc3"))


def test_summary_note_and_dialog(cross):
    from pymetrix.commands import FitEquation, Session

    fit = Equation("y ~ x + fe(firm)").fit(cross, method=OLS(cov="hc5"))
    assert "(HC5)" in str(fit.summary())
    s = Session()
    s.objects["data"] = cross
    assert FitEquation("y ~ x", data="data", cov="hc4").validate(s) == []
    assert any("OLS" in e for e in FitEquation("y ~ x", data="data", method="IV", endog="x", instruments="z", cov="hc4").validate(s))
