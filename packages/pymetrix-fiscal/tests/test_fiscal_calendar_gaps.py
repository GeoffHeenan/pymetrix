"""Years missing from fiscal data (independent QA of pymetrix 0.1.0a24, December 2026).

The fiscal stance, the change in the structural primary balance, took the row before as the year before: with a
year missing, the next year's stance was a two-year change. It is now blank there. A debt history with a year
missing (the identity runs year to year) is refused, and a profile's growth, inflation and effective interest rate
are on the year before, not the row before.
"""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import DataError
from pymetrix_fiscal import DebtProfile, cyclically_adjusted_balance

YEARS = pd.period_range("2015", periods=8, freq="Y", name="year")


def _balances(frame):
    return cyclically_adjusted_balance(frame, method="eu", revenue="rev", expenditure="exp", gap="gap", semi_elasticity=0.5).frame


@pytest.mark.parametrize("how", ["missing year", "blank year"])
def test_the_stance_after_a_missing_year_is_blank(how):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"rev": 40 + rng.normal(0, 1, 8), "exp": 42 + rng.normal(0, 1, 8), "gap": rng.normal(0, 2, 8)}, index=YEARS)
    full = _balances(frame)
    gone = YEARS[4]
    blank = frame.copy()
    blank.loc[gone] = np.nan
    gappy = _balances(frame.drop(gone) if how == "missing year" else blank)
    assert np.isnan(gappy.loc[YEARS[5], "stance"])  # not the change over two years
    assert gappy.loc[YEARS[6], "stance"] == pytest.approx(full.loc[YEARS[6], "stance"])
    assert gappy.loc[YEARS[5], "structural_primary"] == pytest.approx(full.loc[YEARS[5], "structural_primary"])


def _profile_frame():
    ngdp = 1000 * 1.05 ** np.arange(8)
    rgdp = 1000 * 1.02 ** np.arange(8)
    return pd.DataFrame({"debt_lcu": ngdp * 0.5, "ngdp": ngdp, "rgdp": rgdp, "pb_lcu": ngdp * 0.01,
                         "int_lcu": ngdp * 0.02}, index=YEARS)


def test_a_debt_history_with_a_missing_year_is_refused():
    frame = _profile_frame().drop(YEARS[4])
    with pytest.raises(DataError, match="consecutive years: 2019 has no debt ratio"):
        DebtProfile.from_data(Dataset.from_frame(frame), "debt_lcu", gdp="ngdp", real_gdp="rgdp", primary_balance="pb_lcu",
                              interest_paid="int_lcu")
    # the years after it alone are fine, and their growth is on the year before
    later = DebtProfile.from_data(Dataset.from_frame(frame), "debt_lcu", gdp="ngdp", real_gdp="rgdp", primary_balance="pb_lcu",
                                  interest_paid="int_lcu", span=("2020", "2022")).frame
    assert np.isnan(later.loc["2020", "growth"])  # its year before, 2019, is missing: not the change from 2018
    assert later.loc["2021", "growth"] == pytest.approx(2.0)
