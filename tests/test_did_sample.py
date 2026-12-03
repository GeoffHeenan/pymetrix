"""Difference-in-differences on the dataset's active sample, from an external QA review's fixtures: a sample cutoff
must give what trimming the panel gives, for the staggered estimators (whose panel was built from every row) and for
the single-date estimator's diagnostics (whose group means and trend chart were built from every row while the
regression used the sample)."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, bacon_decomposition, did, staggered_did
from pymetrix.errors import SpecificationError


def _panel(frame):
    return Dataset.from_frame(frame, entity="unit", time="year", freq="Y")


def _staggered_frame():
    """Cohorts adopting in 2003 and 2005 and a never-treated group, 2000-2009, with effects that jump by 10 from 2008."""
    units = np.repeat(np.arange(36), 10)
    years = np.tile(np.arange(2000, 2010), 36)
    cohort = np.repeat([2003, 2005, 9999], 120)
    d = years >= cohort
    effect = np.where(d, 1 + 0.5 * (years - cohort) + 10 * (years >= 2008), 0)
    return pd.DataFrame({"unit": units, "year": years, "d": d.astype(float), "y": units / 10 + (years - 2000) / 5 + effect})


def _single_frame():
    """One adoption date (2005) for units 0-15, a control x that moves with adoption, and an extra effect of 6 from
    2008 that a sample ending in 2007 must not see."""
    rng = np.random.default_rng(42)
    units = np.repeat(np.arange(32), 10)
    years = np.tile(np.arange(2000, 2010), 32)
    d = (units < 16) & (years >= 2005)
    x = rng.normal(size=len(d)) + 4 * d
    noise = rng.normal(0, 0.04, len(d))
    y = units / 10 + (years - 2000) / 5 + 2 * d + 6 * (d & (years >= 2008)) + 0.75 * x + noise
    return pd.DataFrame({"unit": units, "year": years, "d": d.astype(float), "x": x, "y": y})


def _by_hand(frame, mode="never"):
    """ATT(g, t) from group means with base period g - 1, and the overall post-adoption average."""
    wide = frame.pivot(index="unit", columns="year", values="y")
    treated = frame[frame.d == 1].groupby("unit").year.min()
    cohorts = pd.Series(np.inf, index=wide.index)
    cohorts[treated.index] = treated
    cohorts[cohorts == wide.columns[0]] = np.nan  # treated from the start: left out
    effects = {}
    for g in sorted(cohorts.dropna().unique()):
        if not np.isfinite(g):
            continue
        for t in wide.columns:
            if t == g - 1:
                continue
            change = wide[t] - wide[g - 1]
            ctrl = np.isinf(cohorts) if mode == "never" else (cohorts > max(t, g - 1)) & (cohorts != g)
            effects[(g, t)] = change[cohorts == g].mean() - change[ctrl].mean()
    return np.mean([v for (g, t), v in effects.items() if t >= g])


def test_a_staggered_sample_cutoff_is_the_same_as_trimming_the_panel():
    """QA finding: with the sample ending in 2007 the overall ATT was 5.625 (the 2008-2009 jump included) and the
    provenance said 2009; trimming the panel gives 1.8125, which the hand calculation confirms."""
    frame = _staggered_frame()
    short = frame[frame.year <= 2007]
    selected = staggered_did(_panel(frame).with_sample(end="2007"), "y", "d", draws=0)
    trimmed = staggered_did(_panel(short), "y", "d", draws=0)
    assert _by_hand(short) == pytest.approx(1.8125, abs=1e-10)
    assert selected.overall()["ATT"] == pytest.approx(1.8125, abs=1e-10)
    pd.testing.assert_frame_equal(selected.att, trimmed.att)
    pd.testing.assert_frame_equal(selected.event, trimmed.event)
    assert tuple(selected.provenance.sample) == ("2000", "2007")
    assert selected.provenance.nobs == 36 * 8
    assert selected.provenance.sample_source == "active sample of the dataset"
    notyet = staggered_did(_panel(frame).with_sample(end="2007"), "y", "d", control="notyet", draws=0)
    assert notyet.overall()["ATT"] == pytest.approx(_by_hand(short, "notyet"), abs=1e-10)
    # the bootstrap resamples the same units: the same standard errors with the same seed
    boot_a = staggered_did(_panel(frame).with_sample(end="2007"), "y", "d", draws=19, seed=3)
    boot_b = staggered_did(_panel(short), "y", "d", draws=19, seed=3)
    assert boot_a.total == pytest.approx(boot_b.total, abs=1e-12)
    # the shared panel construction: Sun and Abraham and the Goodman-Bacon decomposition
    sa_a = staggered_did(_panel(frame).with_sample(end="2007"), "y", "d", method="sun_abraham")
    sa_b = staggered_did(_panel(short), "y", "d", method="sun_abraham")
    pd.testing.assert_frame_equal(sa_a.event, sa_b.event)
    bacon_a = bacon_decomposition(_panel(frame).with_sample(end="2007"), "y", "d")
    bacon_b = bacon_decomposition(_panel(short), "y", "d")
    assert bacon_a.twfe == pytest.approx(bacon_b.twfe, abs=1e-12)
    assert tuple(bacon_a.provenance.sample) == ("2000", "2007")


def test_units_already_treated_when_the_sample_begins_are_left_out():
    """A sample starting in 2004 finds the 2003 cohort already treated: it has no pre-treatment period, so it is left
    out (as R's did does) and counted in the summary and provenance; the result equals dropping those units by hand."""
    frame = _staggered_frame()
    late = staggered_did(_panel(frame).with_sample(start="2004"), "y", "d", draws=0)
    kept = frame[(frame.year >= 2004) & (frame.unit >= 12)]
    by_hand = staggered_did(_panel(kept), "y", "d", draws=0)
    assert late.already_treated == 12 and late.units == 24
    pd.testing.assert_frame_equal(late.att, by_hand.att)
    assert late.overall()["ATT"] == pytest.approx(_by_hand(frame[frame.year >= 2004]), abs=1e-10)
    assert any("12 units already treated" in n for n in late.summary().notes)
    assert late.provenance.method["already treated at the start of the sample"]["units"] == 12
    assert late.provenance.nobs == 24 * 6
    with pytest.raises(SpecificationError, match="first period of the sample"):
        bacon_decomposition(_panel(frame).with_sample(start="2004"), "y", "d")
    with pytest.raises(SpecificationError, match="every unit"):
        staggered_did(_panel(frame[frame.unit < 12]).with_sample(start="2004"), "y", "d", control="notyet")


def test_an_event_study_finds_adoption_within_the_sample():
    """Units first treated after the sample ends are comparison units, as in the trimmed panel: their adoption date
    from outside the sample used to give them lead indicators."""
    from pymetrix import event_study

    rng = np.random.default_rng(0)
    units, years = np.repeat(np.arange(30), 12), np.tile(np.arange(2000, 2012), 30)
    cohort = np.where(units < 10, 2004, np.where(units < 20, 2009, 9999))
    d = (years >= cohort).astype(float)
    y = units / 10 + (years - 2000) / 5 + 2 * d + 0.5 * ((units >= 10) & (units < 20) & (years >= 2006)) + rng.normal(0, 0.3, len(d))
    frame = pd.DataFrame({"unit": units, "year": years, "d": d, "y": y})
    selected = event_study(_panel(frame).with_sample(end="2007"), "y", "d", window=(-3, 3))
    trimmed = event_study(_panel(frame[frame.year <= 2007]), "y", "d", window=(-3, 3))
    pd.testing.assert_frame_equal(selected.coefficients(), trimmed.coefficients())


def test_single_date_diagnostics_use_the_regression_rows():
    """QA finding: the regression used 256 observations through 2007, but the trend chart ran to 2009 and the treated
    post-adoption mean was 9.582 (every row) instead of 6.905 (the regression's rows)."""
    frame = _single_frame()
    short = frame[frame.year <= 2007]
    fit = did(_panel(frame).with_sample(end="2007"), "y", "d", controls=["x"])
    trimmed = did(_panel(short), "y", "d", controls=["x"])
    assert int(fit.fit.stats["nobs"]) == 256
    assert fit.estimate == pytest.approx(trimmed.estimate, abs=1e-10)
    assert fit.means.loc["treated", "after"] == pytest.approx(6.905, abs=5e-4)
    pd.testing.assert_frame_equal(fit.means, trimmed.means)
    pd.testing.assert_frame_equal(fit.by_time, trimmed.by_time)
    assert fit.by_time.index[-1] == pd.Period("2007", freq="Y")
    hand = short.assign(group=np.where(short.unit < 16, "treated", "control"), era=np.where(short.year >= 2005, "after", "before"))
    cells = hand.groupby(["group", "era"]).y.mean()
    assert fit.means.loc["treated", "after"] == pytest.approx(cells["treated", "after"], abs=1e-12)
    # with controls the estimate is not the difference in the means: the table is labelled, and no equality claimed
    notes = " ".join(fit.summary().notes)
    assert "difference in differences of the means" not in notes
    from pymetrix.views import sections

    titled = dict(sections(fit))
    assert "Unadjusted group means" in titled
    raw = did(_panel(frame).with_sample(end="2007"), "y", "d")
    two_by_two = (cells["treated", "after"] - cells["treated", "before"]) - (cells["control", "after"] - cells["control", "before"])
    assert raw.estimate == pytest.approx(two_by_two, abs=1e-10)
    assert "difference in differences of the means" in " ".join(raw.summary().notes)  # balanced, one date, no controls
    unbalanced = did(_panel(short.drop(index=short.index[3])), "y", "d")
    assert "difference in differences of the means" not in " ".join(unbalanced.summary().notes)
