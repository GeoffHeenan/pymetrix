"""Shock paths are positional (calendar-gap QA sweep): a dated Series in time order with every period is read as
the same positions, one with a period missing is refused rather than shifted a period earlier, and a blank value
is refused rather than passed on as NaN; plain arrays and lists work as before."""

import numpy as np
import pandas as pd
import pytest

from pymetrix.errors import SpecificationError

pytest.importorskip("sequence_jacobian")


@pytest.fixture(scope="module")
def model():
    from pymetrix_ha import HAModel

    rbc = pytest.importorskip("sequence_jacobian.examples.rbc")
    return HAModel([rbc.household, rbc.firm, rbc.mkt_clearing],
                   calibration={"eis": 1., "frisch": 1., "delta": .025, "alpha": .11, "L": 1.},
                   steady_state={"unknowns": {"vphi": .92, "beta": 1 / 1.01, "K": 2., "Z": 1.},
                                 "targets": {"goods_mkt": 0., "r": .01, "euler": 0., "Y": 1.}},
                   equilibrium={"unknowns": ["K", "L"], "targets": ["goods_mkt", "euler"]}, horizon=4)


def test_complete_dated_series_and_positional_paths(model):
    t = pd.period_range("2020Q1", periods=3, freq="Q")
    hand = [.1, 0., .2, 0.]  # by hand: the three values in order, padded with zero to the horizon
    np.testing.assert_array_equal(model.shock_paths({"Z": pd.Series([.1, 0., .2], index=t)}, 4)["Z"], hand)
    np.testing.assert_array_equal(model.shock_paths({"Z": pd.Series([.2, .1, 0.], index=t[[2, 0, 1]])}, 4)["Z"], hand)  # sorted
    np.testing.assert_array_equal(model.shock_paths({"Z": [.1, 0., .2]}, 4)["Z"], hand)
    np.testing.assert_array_equal(model.shock_paths({"Z": np.array([.1, 0., .2])}, 4)["Z"], hand)
    np.testing.assert_array_equal(model.shock_paths({"Z": pd.Series([.1, 0., .2])}, 4)["Z"], hand)  # no dates: positions
    days = pd.date_range("2020-01-01", periods=3, freq="QS")
    np.testing.assert_array_equal(model.shock_paths({"Z": pd.Series([.1, 0., .2], index=days)}, 4)["Z"], hand)


def test_dated_series_with_a_gap_is_refused(model):
    t = pd.period_range("2020Q1", periods=3, freq="Q")
    baseline = pd.Series([.1, 0., .2], index=t)
    with pytest.raises(SpecificationError, match=r"gap in its dates: 2020Q2 missing"):
        model.shock_paths({"Z": baseline.drop(index=t[1])}, 4)
    with pytest.raises(SpecificationError, match=r"missing value \(2020Q2\).*give 0"):
        model.shock_paths({"Z": baseline.mask(t == t[1])}, 4)
    with pytest.raises(SpecificationError, match="missing value \\(position 1\\)"):
        model.shock_paths({"Z": [.1, np.nan, .2]}, 4)
    days = pd.DatetimeIndex(["2020-01-01", "2020-07-01", "2020-10-01"])  # quarterly starts, April missing
    with pytest.raises(SpecificationError, match="irregular intervals"):
        model.shock_paths({"Z": pd.Series([.1, .2, 0.], index=days)}, 4)
