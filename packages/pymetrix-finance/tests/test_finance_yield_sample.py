"""Yield curves on the dataset's active sample, from an external QA review's fixture: with the sample ending December
2020, both the static and the dynamic Nelson-Siegel fits used yields to June 2022 and forecast from July 2022 (a first
10-year forecast of 7.34% after a three-point rise only after the cutoff, against 4.22% from the trimmed data). A
sample cutoff must give what trimming gives, and yields after it must change nothing."""

import importlib

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, dynamic_nelson_siegel, yield_curve

yl = importlib.import_module("pymetrix_finance.yields")

SERIES = ["m3", "m6", "y1", "y2", "y3", "y5", "y7", "y10", "y20", "y30"]
MATURITIES = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]
DECAY = 0.64


def _curves(noise=0.0):
    """150 months of Nelson-Siegel yields from persistent factors (decay 0.64), and the same with every yield after
    December 2020 three points higher."""
    rng = np.random.default_rng(128)
    center, persistence = np.array([4.3, -1.15, 0.55]), np.array([0.92, 0.87, 0.78])
    factors = np.tile(center, (150, 1))
    for t in range(1, len(factors)):
        factors[t] += persistence * (factors[t - 1] - center) + rng.normal(0, [0.13, 0.22, 0.30])
    yields = factors @ yl.loadings(np.asarray(MATURITIES, float), DECAY).T
    if noise:
        yields = yields + np.random.default_rng(5).normal(0, noise, yields.shape)
    frame = pd.DataFrame(yields, index=pd.period_range("2010-01", periods=150, freq="M", name="time"), columns=SERIES)
    cutoff = frame.index[-19]
    shifted = frame.copy()
    shifted.loc[cutoff + 1:] += 3
    return frame, shifted, cutoff


def test_the_static_curve_uses_the_active_sample():
    frame, shifted, cutoff = _curves()
    assert str(cutoff) == "2020-12"
    for lam in (DECAY, None):  # the decay given, and estimated over the sample
        selected = yield_curve(Dataset.from_frame(shifted).with_sample(end=str(cutoff)), SERIES, MATURITIES, lam=lam)
        trimmed = yield_curve(Dataset.from_frame(frame.loc[:cutoff]), SERIES, MATURITIES, lam=lam)
        assert tuple(selected.provenance.sample) == ("2010-01", "2020-12")
        assert selected.lam == pytest.approx(trimmed.lam, abs=1e-12)
        pd.testing.assert_frame_equal(selected.factors, trimmed.factors)
        ahead = selected.forecast(1)
        assert ahead.index[0] == pd.Period("2021-01", freq="M")
        pd.testing.assert_frame_equal(ahead, trimmed.forecast(1))
    assert ahead["y10"].iloc[0] == pytest.approx(4.2202, abs=5e-5)


def test_the_dynamic_model_uses_the_active_sample():
    frame, shifted, cutoff = _curves(noise=0.05)
    selected = dynamic_nelson_siegel(Dataset.from_frame(shifted).with_sample(end=str(cutoff)), SERIES, MATURITIES)
    trimmed = dynamic_nelson_siegel(Dataset.from_frame(frame.loc[:cutoff] + (shifted - frame).loc[:cutoff]), SERIES, MATURITIES)
    assert tuple(selected.provenance.sample) == ("2010-01", "2020-12")
    assert selected.factors.index[-1] == pd.Period("2020-12", freq="M")
    assert selected.loglike == pytest.approx(trimmed.loglike, abs=1e-9)
    pd.testing.assert_frame_equal(selected.forecast(3), trimmed.forecast(3))
    unshifted = dynamic_nelson_siegel(Dataset.from_frame(frame).with_sample(end=str(cutoff)), SERIES, MATURITIES)
    pd.testing.assert_frame_equal(selected.forecast(3), unshifted.forecast(3))  # yields after the cutoff change nothing
