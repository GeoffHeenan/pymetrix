"""Where a value stands in its window: movzscore, movrzscore, movpctrank and movquantile, and the expanding forms
expzscore, exprzscore and exppctrank (pymetrix.expr.functions).

Each is checked against pandas' rolling or expanding computation to 1e-12, with missing values, through the
interpreter (data.eval) and the compiled function (compile_exprs, the solvers' path), which must agree; per entity in
a panel; and movpctrank's ties rule by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.expr import parse_expression
from pymetrix.expr.functions import MAD_SCALE

N = 60


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.period_range("2000Q1", periods=N, freq="Q")
    x = np.round(rng.standard_normal(N), 1)  # one decimal: ties in the windows
    x[[12, 30]] = np.nan
    y = rng.standard_normal(N).cumsum()
    return pd.DataFrame({"x": x, "y": y}, index=index)


def _mad(w: np.ndarray) -> float:
    return float(np.median(np.abs(w - np.median(w))))


def _rolling_rzscore(s: pd.Series, n: int) -> pd.Series:
    r = s.rolling(n)
    return (s - r.median()) / (MAD_SCALE * r.apply(_mad, raw=True))


def _expanding_rzscore(s: pd.Series) -> pd.Series:
    e = s.expanding()
    med = e.median()
    mad = e.apply(lambda w: _mad(w[~np.isnan(w)]), raw=True)
    return ((s - med) / (MAD_SCALE * mad)).where(s.notna())


ROLLING = [
    ("movzscore(x, 8)", lambda f: (f["x"] - f["x"].rolling(8).mean()) / f["x"].rolling(8).std()),
    ("movzscore(y, 20)", lambda f: (f["y"] - f["y"].rolling(20).mean()) / f["y"].rolling(20).std()),
    ("movrzscore(x, 9)", lambda f: _rolling_rzscore(f["x"], 9)),
    ("movrzscore(y, 12)", lambda f: _rolling_rzscore(f["y"], 12)),
    ("movpctrank(x, 10)", lambda f: 100 * f["x"].rolling(10).rank(pct=True)),
    ("movpctrank(y, 5)", lambda f: 100 * f["y"].rolling(5).rank(pct=True)),
    ("movquantile(x, 10, 0.9)", lambda f: f["x"].rolling(10).quantile(0.9)),
    ("movquantile(y, 7, 0.25)", lambda f: f["y"].rolling(7).quantile(0.25)),
    ("movquantile(y, 7, 0)", lambda f: f["y"].rolling(7).min()),
    ("movquantile(dlog(exp(y)), 6, 0.5)", lambda f: (f["y"] - f["y"].shift(1)).rolling(6).median()),
]
EXPANDING = [
    ("expzscore(x)", lambda f: ((f["x"] - f["x"].expanding().mean()) / f["x"].expanding().std()).where(f["x"].notna())),
    ("expzscore(y)", lambda f: (f["y"] - f["y"].expanding().mean()) / f["y"].expanding().std()),
    ("exprzscore(x)", lambda f: _expanding_rzscore(f["x"])),
    ("exppctrank(x)", lambda f: 100 * f["x"].expanding().rank(pct=True)),
    ("exppctrank(y)", lambda f: 100 * f["y"].expanding().rank(pct=True)),
]


def _check(got: pd.Series, want: pd.Series, text: str) -> None:
    got, want = got.to_numpy(float), want.to_numpy(float)
    # a zero scale (a constant window) is missing here; pandas gives inf or nan there
    want = np.where(np.isfinite(want), want, np.nan)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12, equal_nan=True, err_msg=text)


@pytest.mark.parametrize("text, reference", ROLLING + EXPANDING, ids=[r[0] for r in ROLLING + EXPANDING])
def test_against_pandas_with_missing_values(text, reference):
    frame = _frame()
    data = Dataset.from_frame(frame)
    got = data.eval(text)
    _check(got, reference(frame), text)
    assert got.notna().sum() > N // 2


@pytest.mark.parametrize("text, reference", ROLLING, ids=[r[0] for r in ROLLING])
def test_compiled_equals_interpreted(text, reference):
    """The compiled function (what solvers use) on the lags as arrays gives the interpreter's values."""
    from pymetrix.expr.compile import compilable, compile_exprs

    frame = _frame()
    data = Dataset.from_frame(frame)
    e = parse_expression(text)
    assert compilable(e)
    compiled = compile_exprs([e])
    columns = [data.lagged(name, lag).to_numpy(float) for name, lag in compiled.refs]
    got = compiled(columns)[0]
    np.testing.assert_allclose(np.asarray(got, float), data.eval(text).to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)
    # and one period at a time on plain numbers (the scalar path)
    t = N - 1
    one = compiled([float(c[t]) for c in columns])[0]
    assert float(one) == pytest.approx(float(data.eval(text).iloc[t]), abs=1e-12, nan_ok=True)
    _check(pd.Series(np.asarray(got, float)), reference(frame).reset_index(drop=True), text)


def test_expanding_forms_are_data_only():
    from pymetrix.expr.compile import compilable

    for text, _ in EXPANDING:
        assert not compilable(parse_expression(text))


def test_pctrank_ties_share_their_average_rank():
    """Ties: 100 (less + (equal + 1) / 2) / n, the value itself among the equal ones."""
    index = pd.period_range("2020Q1", periods=6, freq="Q")
    data = Dataset.from_frame(pd.DataFrame({"x": [1.0, 2.0, 2.0, 2.0, 5.0, 2.0]}, index=index))
    got = data.eval("movpctrank(x, 4)").to_numpy()
    # 2020Q4: window 1, 2, 2, 2 and x = 2: one below, three equal -> 100 (1 + 2) / 4 = 75
    # 2021Q1: window 2, 2, 2, 5 and x = 5: three below, itself -> 100
    # 2021Q2: window 2, 2, 5, 2 and x = 2: none below, three equal -> 100 (0 + 2) / 4 = 50
    np.testing.assert_allclose(got, [np.nan, np.nan, np.nan, 75.0, 100.0, 50.0], equal_nan=True)
    constant = Dataset.from_frame(pd.DataFrame({"x": [3.0] * 5}, index=pd.period_range("2020Q1", periods=5, freq="Q")))
    assert constant.eval("movpctrank(x, 5)").iloc[-1] == pytest.approx(100 * 3 / 5)  # n equal values: 100 (n + 1) / (2n)
    assert np.isnan(constant.eval("movzscore(x, 5)").iloc[-1])  # a zero scale is missing, not infinite
    assert np.isnan(constant.eval("movrzscore(x, 5)").iloc[-1])
    expanding = data.eval("exppctrank(x)").to_numpy()
    np.testing.assert_allclose(expanding, [100.0, 100.0, 100 * (1 + 1.5) / 3, 100 * (1 + 2) / 4, 100.0, 100 * (1 + 2.5) / 6])


def test_per_entity_in_a_panel():
    rng = np.random.default_rng(3)
    rows = []
    for country, n in [("AUS", 30), ("NZL", 25)]:
        for period in pd.period_range("2000Q1", periods=n, freq="Q"):
            rows.append({"country": country, "time": period, "x": rng.standard_normal()})
    frame = pd.DataFrame(rows).set_index(["country", "time"])
    panel = Dataset.from_frame(frame.reset_index(), time="time", entity="country")
    for text, reference in [ROLLING[0], ROLLING[4], ROLLING[6], EXPANDING[3]]:
        got = panel.eval(text)
        for country in ["AUS", "NZL"]:
            one = frame.xs(country, level="country")
            _check(got.xs(country, level="country"), reference(one), f"{text} {country}")


def test_printing_notation_and_errors():
    from pymetrix.expr import Name, diff
    from pymetrix.notation import expression

    e = parse_expression("movquantile(x, 4, 0.9) + movpctrank(x[-1], 3) + movzscore(x, 5) + movrzscore(x, 6)")
    assert str(e) == "movquantile(x, 4, 0.9) + movpctrank(x[-1], 3) + movzscore(x, 5) + movrzscore(x, 6)"
    assert parse_expression(str(e)) == e
    assert {n.lag for n in e.refs()} == set(range(-5, 1))
    assert expression(parse_expression("movquantile(x, 4, 0.9)")) == "movquantile(xₜ, 4, 0.9)"
    for bad, message in [("movquantile(x, 4)", "the window length and the quantile"), ("movquantile(x, 4, 2)", "from 0 to 1"),
                         ("movzscore(x, 1)", "at least 2"), ("movpctrank(x)", "the window length"), ("expzscore(x, 4)", "every period")]:
        with pytest.raises(Exception, match=message):
            parse_expression(bad)
    with pytest.raises(Exception, match="no derivative is offered"):
        diff(parse_expression("movzscore(x, 4)"), Name("x", 0))


def test_help_and_the_function_list():
    from pymetrix.expr.parser import _FUNCTIONS
    from pymetrix.help import topic
    from pymetrix.models.source import function_help

    for name in ["movzscore", "movrzscore", "movpctrank", "movquantile", "expzscore", "exprzscore", "exppctrank"]:
        assert name in _FUNCTIONS
        assert function_help(name).startswith(name + "(")
        assert name in topic("distributions-and-moments").text
    assert "movquantile(x, n, q)" in function_help("movquantile")
    assert "cmovzscore" not in _FUNCTIONS
