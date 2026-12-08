"""Rounding (heaping) diagnostics of survey answers (pymetrix.rounding)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, rounding_diagnostics
from pymetrix.errors import SpecificationError
from pymetrix.rounding import rounded


def _panel(seed: int = 0, n: int = 120, periods: int = 6) -> Dataset:
    rng = np.random.default_rng(seed)
    values = np.round(rng.normal(4, 3, n * periods), 1)
    values = np.where(rng.random(n * periods) < 0.3, 5 * np.round(values / 5), values)
    values[rng.random(n * periods) < 0.05] = np.nan
    frame = pd.DataFrame({"id": np.repeat(np.arange(n), periods), "month": np.tile(pd.period_range("2025-01", periods=periods, freq="M"), n),
                          "expected": values, "group": np.repeat(rng.integers(0, 3, n), periods)})
    return Dataset.from_frame(frame, entity="id", time="month")


def _exact(value: float, base: float, scale: float = 1.0) -> float:
    """1{value mod base = 0} in exact decimal arithmetic, on the numbers as written (their shortest decimal form)."""
    return float((Decimal(repr(value)) * Decimal(repr(scale))) % Decimal(repr(base)) == 0)


@pytest.mark.reference("rounding_diagnostics", ref="exact decimal arithmetic (Python decimal) of McMahon, Petersen and Rholes's "
                       "R = 1{value mod x = 0}; pandas means and medians", what="rounding flags, rates, means and medians with and "
                       "without rounders, by group and tenure", tol="exact (flags), 1e-12 (means)")
def test_flags_rates_and_means_against_exact_arithmetic():
    data = _panel()
    rd = rounding_diagnostics(data, "expected", bases=(5, 10, 0.5), by=["group", "month"], tenure=True)
    x = data["expected"].dropna()
    for base in (5, 10, 0.5):
        exact = np.array([_exact(v, base) for v in x])
        flag = rd.flags[f"expected_round{base:g}".replace(".", "_")]
        np.testing.assert_array_equal(flag.reindex(x.index).to_numpy(), exact)
        assert flag.reindex(data.frame.index).isna().sum() == data["expected"].isna().sum()
        key = f"{base:g}"
        assert rd.rates.at[key, "rate"] == pytest.approx(exact.mean(), abs=1e-15)
        assert rd.means.at[key, "mean"] == pytest.approx(x.mean(), abs=1e-12)
        assert rd.means.at[key, "mean, non-rounders"] == pytest.approx(x[exact == 0].mean(), abs=1e-12)
        assert rd.means.at[key, "mean, rounders"] == pytest.approx(x[exact == 1].mean(), abs=1e-12)
        assert rd.means.at[key, "mean less non-rounders' mean"] == pytest.approx(x.mean() - x[exact == 0].mean(), abs=1e-12)
        assert rd.means.at[key, "median, non-rounders"] == pytest.approx(x[exact == 0].median(), abs=1e-12)
    # by group, by period and by tenure: each respondent's 1st, 2nd... answer
    flag5 = pd.Series([_exact(v, 5) for v in x], index=x.index)
    groups = data["group"].reindex(x.index)
    for g, table_rate in rd.by["group"]["rate (5)"].items():
        assert table_rate == pytest.approx(flag5[groups == g].mean(), abs=1e-15)
    assert len(rd.by["month"]) == 6
    tenure = x.groupby(level="id").cumcount() + 1
    for t, table_rate in rd.by["tenure"]["rate (5)"].items():
        assert table_rate == pytest.approx(flag5[tenure == t].mean(), abs=1e-15)
    assert rd.by["tenure"]["answers"].sum() == len(x)


def test_decimals_units_and_zeros():
    flags = rounded([0.3, 0.1 + 0.2, 0.35, 2.5, -10.0, np.nan], 0.1)
    np.testing.assert_array_equal(flags[:5], [1, 1, 0, 1, 1])
    assert np.isnan(flags[5])
    np.testing.assert_array_equal(rounded([0.25, 0.3, 1.05], 5, scale=100), [1, 1, 1])  # percent answers, basis-point bases
    np.testing.assert_array_equal(rounded([0.25, 0.3, 1.05], 10, scale=100), [0, 1, 0])
    frame = pd.DataFrame({"id": range(8), "e": [0.0, 0.0, 5.0, 10.0, 2.3, 3.1, 4.0, 0.0]})
    data = Dataset.from_frame(frame, entity="id")
    counted = rounding_diagnostics(data, "e", bases=(5,))
    dropped = rounding_diagnostics(data, "e", bases=(5,), zeros="drop")
    assert counted.rates.at["5", "rate"] == pytest.approx(5 / 8) and counted.zero_answers == 3
    assert dropped.rates.at["5", "rate"] == pytest.approx(2 / 5) and len(dropped.values) == 5
    assert np.isnan(dropped.flags["e_round5"].iloc[0])
    with pytest.raises(SpecificationError, match="positive"):
        rounding_diagnostics(data, "e", bases=(0,))
    with pytest.raises(SpecificationError, match="panel"):
        rounding_diagnostics(data, "e", tenure=True)
    with pytest.raises(SpecificationError, match="no series"):
        rounding_diagnostics(data, "f")


def test_the_dialog_records_a_call_adds_flags_and_replays(tmp_path):
    from pymetrix.commands import Session
    from pymetrix.commands.survey import RoundingCheck
    from pymetrix.testing import check_project

    session = Session()
    session.objects["data"] = _panel(1)
    command = RoundingCheck("expected", bases="5, 10, 0.5", by="group", tenure=True, zeros="drop", add_flags=True)
    assert command.validate(session) == []
    result = session.run(command)
    assert session.history[-1].code == ("rounding = rounding_diagnostics(data, 'expected', bases=(5, 10, 0.5), by=('group',), "
                                        "tenure=True, zeros='drop')\ndata = data.with_series(**rounding.flags)")
    assert {"expected_round5", "expected_round10", "expected_round0_5"} <= set(session["data"].names)
    assert result.zeros == "drop" and "tenure" in result.by
    assert RoundingCheck("expected", bases="five").validate(session) == ["bases are numbers separated by commas, e.g. 5, 10"]

    replay = Session()
    from pymetrix.commands import LoadExample

    replay.run(LoadExample("sample_macro"))
    check_project(replay, RoundingCheck("g", bases="5, 10", by="quarter"), tmp_path)
