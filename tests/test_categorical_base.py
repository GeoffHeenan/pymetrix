"""The reference level of a categorical term, ``C(g, base="b")``: the level left out, as patsy's
``C(g, Treatment(reference="b"))`` and R's ``relevel(factor(g), ref = "b")`` (docs/design/r-translator.md, section 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from pymetrix import ML, Dataset, Equation, Logit
from pymetrix.errors import SpecificationError
from pymetrix.expr import ExpressionError, parse_expression


def _frame(n: int = 300, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": rng.choice(["a", "b", "c"], n), "k": rng.choice([1, 2, 10], n).astype(float),
                       "x": rng.normal(size=n)})
    df["y"] = 1 + df.x + 2 * (df.g == "b") + 0.5 * (df.k == 10) + rng.normal(size=n)
    df["z"] = (df.y + rng.normal(size=n) > 2).astype(float)
    df["id"] = range(n)
    return df


def _data(df: pd.DataFrame) -> Dataset:
    return Dataset.from_frame(df, entity="id")


def _by_level(params: pd.Series, var: str, ref: str) -> dict[str, float]:
    """statsmodels' coefficients renamed as pymetrix names them: C(g)[a]."""
    out = {}
    for name, value in params.items():
        if name == "Intercept":
            out["const"] = value
        elif name.startswith(f"C({var}, Treatment(reference={ref}))[T."):
            out[f"C({var})[{name.split('[T.', 1)[1][:-1]}]"] = value
        elif "C(" not in name:
            out[name] = value
    return out


def test_base_equals_patsy_treatment_reference() -> None:
    df = _frame()
    fit = Equation('y ~ x + C(g, base="b") + C(k, base=10)').fit(_data(df))
    sm = smf.ols("y ~ x + C(g, Treatment(reference='b')) + C(k, Treatment(reference=10.0))", df).fit()
    expected = {**_by_level(sm.params, "g", "'b'"), **_by_level(sm.params, "k", "10.0")}
    assert set(fit.params.names) == set(expected)
    for name, value in zip(fit.params.names, fit.params.values):
        assert value == pytest.approx(expected[name], abs=1e-10)
    se = dict(zip(fit.params.names, np.sqrt(np.diag(fit.params.cov))))
    sm_se = {**_by_level(sm.bse, "g", "'b'"), **_by_level(sm.bse, "k", "10.0")}
    for name, value in se.items():
        assert value == pytest.approx(sm_se[name], abs=1e-10)


def test_without_base_the_first_level_is_left_out() -> None:
    df = _frame()
    plain = Equation("y ~ x + C(g)").fit(_data(df))
    first = Equation('y ~ x + C(g, base="a")').fit(_data(df))
    assert plain.params.names == first.params.names == ("const", "x", "C(g)[b]", "C(g)[c]")
    np.testing.assert_allclose(plain.params.values, first.params.values, rtol=0, atol=1e-12)


def test_the_fitted_values_do_not_depend_on_the_reference() -> None:
    df = _frame()
    a = Equation("y ~ x + C(g)").fit(_data(df))
    c = Equation('y ~ x + C(g, base="c")').fit(_data(df))
    np.testing.assert_allclose(np.asarray(a.fitted), np.asarray(c.fitted), atol=1e-10)
    assert "C(g)[a]" in c.params.names and "C(g)[c]" not in c.params.names


def test_a_logit_takes_a_reference_level() -> None:
    df = _frame()
    fit = Equation('z ~ x + C(g, base="c")', family=Logit()).fit(_data(df), method=ML())
    sm = smf.logit("z ~ x + C(g, Treatment(reference='c'))", df).fit(disp=0)
    expected = _by_level(sm.params, "g", "'c'")
    for name, value in zip(fit.params.names, fit.params.values):
        assert value == pytest.approx(expected[name], abs=1e-6)


def test_without_an_intercept_every_level_has_a_dummy() -> None:
    df = _frame()
    fit = Equation('y ~ x + C(g, base="b") - 1').fit(_data(df))
    assert set(fit.params.names) == {"x", "C(g)[a]", "C(g)[b]", "C(g)[c]"}


def test_predictions_use_the_reference() -> None:
    df = _frame()
    fit = Equation('y ~ x + C(g, base="b")').fit(_data(df))
    pred = np.asarray(fit.predict(_data(df)))
    np.testing.assert_allclose(pred, np.asarray(fit.fitted), atol=1e-10)


def test_the_text_keeps_the_reference() -> None:
    assert str(parse_expression('C(g, base="north")')) == 'C(g, base="north")'
    assert str(parse_expression("C(k, base=2)")) == "C(k, base=2)"
    assert str(parse_expression("C(k, base=-1)")) == "C(k, base=-1)"
    eq = Equation('y ~ x + C(g, base="b")')
    assert eq.categoricals == ("g",) and eq.reference_levels == (("g", "b"),)
    assert Equation("y ~ x + C(g)").reference_levels == ()


def test_a_level_that_is_not_there_is_an_error() -> None:
    with pytest.raises(SpecificationError, match="not a level of g"):
        Equation('y ~ x + C(g, base="zz")').fit(_data(_frame()))


@pytest.mark.parametrize("text, match", [
    ('mean(x, base="a")', "does not take base="),
    ("C(g, base=x)", "base= takes a level in quotes or a number"),
    ('C(g, h, base="a")', "C\\(\\) takes one variable name"),
])
def test_base_is_only_a_level_of_C(text: str, match: str) -> None:
    with pytest.raises(ExpressionError, match=match):
        parse_expression(text)
