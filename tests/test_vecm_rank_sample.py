"""The VECM's automatic rank is tested on the rows the model is fitted to, from an external QA review's fixture: a
control observed only in the later regime made the trace test run on 1890Q3-2012Q2 (rank 1, statistic 20.75) while
the model was fitted on 1983Q1-2012Q2, where the same test gives 10.06 and rank 0."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import VECM, Dataset
from pymetrix.errors import SpecificationError

pytest.importorskip("statsmodels")

VARIABLES = ["consumption", "income"]


def _cointegrated():
    rng = np.random.default_rng(12)
    shocks = rng.multivariate_normal([0, 0], [[0.20, 0.04], [0.04, 0.16]], size=512)
    alpha, beta = np.array([-0.32, 0.08]), np.array([1.0, -1.2])
    gamma = np.array([[0.15, -0.03], [0.08, 0.10]])
    levels, delta = np.zeros_like(shocks), np.zeros(2)
    for t in range(1, len(shocks)):
        delta = alpha * (beta @ levels[t - 1]) + gamma @ delta + shocks[t]
        levels[t] = levels[t - 1] + delta
    return pd.DataFrame(levels, index=pd.period_range("1890Q1", periods=512, freq="Q", name="time"), columns=VARIABLES)


def _changed_regime():
    """Cointegrated until 1982Q2, then two independent random walks, with a control observed only from 1982Q3."""
    first = _cointegrated().iloc[:370]
    rng = np.random.default_rng(21)
    walk = first.iloc[-1].to_numpy() + rng.normal(size=(120, 2)).cumsum(axis=0)
    index = pd.period_range(first.index[-1] + 1, periods=len(walk), freq="Q", name="time")
    last = pd.DataFrame(walk, index=index, columns=VARIABLES)
    last["control"] = rng.normal(size=len(last))
    return pd.concat([first, last]), str(index[0])


def test_the_rank_test_uses_the_fit_rows():
    frame, start = _changed_regime()
    data = Dataset.from_frame(frame)
    spec = VECM(VARIABLES, exog=["control"])
    test = spec.johansen(data)
    assert test.table.to_frame().loc[0, "trace"] == pytest.approx(10.0600, abs=5e-5)
    assert test.rank_trace == 0
    assert tuple(test.provenance.sample) == ("1983Q1", "2012Q2")  # the presample 1982Q3-Q4 for the lagged difference
    assert any("does not model exog control" in n for n in test.table.notes)
    with pytest.raises(SpecificationError, match=r"model's rows \(1983Q1 to 2012Q2\).*rank 0"):
        spec.fit(data)
    # the module-level test on the endogenous series alone still sees every row
    from pymetrix.vecm import johansen

    whole = johansen(data, VARIABLES)
    assert whole.table.to_frame().loc[0, "trace"] == pytest.approx(20.7515, abs=5e-5)
    assert whole.rank_trace == 1


def test_the_rank_selection_is_reported_with_the_fit():
    frame, _ = _changed_regime()
    data = Dataset.from_frame(frame.iloc[:370])
    fit = VECM(VARIABLES).fit(data)
    assert fit.rank == 1
    chosen = fit.provenance.method["rank selection"]
    assert chosen["rank"] == 1 and chosen["test"] == "trace"
    assert chosen["test sample"] == [str(s) for s in fit.provenance.sample] == [str(s) for s in fit.johansen.provenance.sample]
    assert chosen["observations"] == fit.provenance.nobs
    assert "not modelled by the test" not in chosen
    note = next(n for n in fit.summary().notes if n.startswith("Rank: 1"))
    assert "trace test at 5% on" in note and "the model's rows" in note
    # with an exogenous term, the rows are those complete in it, and the note names what the test leaves out
    extra = frame.iloc[:370].assign(control=np.r_[np.full(100, np.nan), np.random.default_rng(3).normal(size=270)])
    withx = VECM(VARIABLES, exog=["control"]).fit(Dataset.from_frame(extra))
    chosen = withx.provenance.method["rank selection"]
    assert chosen["test sample"] == [str(s) for s in withx.provenance.sample]
    assert chosen["not modelled by the test"] == ["exog control"]
    assert any("leaves out exog control" in n for n in withx.summary().notes)
    fixed = VECM(VARIABLES, rank=1).fit(data)
    assert "rank selection" not in fixed.provenance.method
