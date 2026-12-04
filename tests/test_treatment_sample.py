"""Treatment-effect estimators on the dataset's active sample: regression discontinuity, inverse probability
weighting, synthetic control, synthetic DiD and interactive fixed effects built their data from every row, so a
sample set with ``with_sample`` was ignored. Each must give what trimming the data gives."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, interactive_fe, rdd, synthetic_control, synthetic_did, treatment_effect


def _panel_frame():
    """20 units, 2000-2011; units 0-7 treated from 2005, with an extra effect of 5 from 2009 and a level shift of 40
    in every unit from 2010 that a sample ending in 2008 must not see."""
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(20), 12)
    years = np.tile(np.arange(2000, 2012), 20)
    d = ((units < 8) & (years >= 2005)).astype(float)
    x = rng.normal(size=len(d))
    loading = rng.normal(size=20)[units]
    y = (units / 10 + (years - 2000) / 5 + loading * np.sin(years) + 2 * d + 5 * d * (years >= 2009) + x
         + 40 * (years >= 2010) * (units % 3) + rng.normal(0, 0.3, len(d)))
    return pd.DataFrame({"unit": units, "year": years, "d": d, "x": x, "y": y, "score": rng.normal(size=len(d))})


def _both(frame):
    def panel(f):
        return Dataset.from_frame(f, entity="unit", time="year", freq="Y")

    return panel(frame).with_sample(end="2008"), panel(frame[frame.year <= 2008])


def test_cross_section_estimators_use_the_active_sample():
    selected, trimmed = _both(_panel_frame())
    a, b = rdd(selected, "y", "score", cutoff=0.0), rdd(trimmed, "y", "score", cutoff=0.0)
    assert a.estimate == pytest.approx(b.estimate, abs=1e-12)
    assert a.provenance.nobs == b.provenance.nobs == 20 * 9
    a, b = treatment_effect(selected, "y", "d", ["x"]), treatment_effect(trimmed, "y", "d", ["x"])
    assert a.estimate == pytest.approx(b.estimate, abs=1e-12)
    assert a.provenance.nobs == 20 * 9


def test_panel_estimators_use_the_active_sample():
    selected, trimmed = _both(_panel_frame())
    a, b = synthetic_control(selected, "y", treated=0, start=2005), synthetic_control(trimmed, "y", treated=0, start=2005)
    assert a.effect == pytest.approx(b.effect, abs=1e-10)
    assert a.actual.index[-1] == pd.Period("2008", freq="Y")
    a, b = synthetic_did(selected, "y", "d", se="jackknife"), synthetic_did(trimmed, "y", "d", se="jackknife")
    assert a.att == pytest.approx(b.att, abs=1e-10)
    assert tuple(a.provenance.sample) == ("2000", "2008")
    a, b = interactive_fe(selected, "y", ["x"]), interactive_fe(trimmed, "y", ["x"])
    np.testing.assert_allclose(np.asarray(a.params.values, float), np.asarray(b.params.values, float), atol=1e-8)
