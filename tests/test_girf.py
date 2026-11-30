"""Generalised impulse responses of threshold, smooth-transition and Markov-switching models (pymetrix.girf)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pymetrix import MSVAR, VAR, Dataset, SmoothTransitionAR, ThresholdAR, threshold_var
from pymetrix.errors import PyMetrixError, SpecificationError
from pymetrix.girf import GeneralisedIRF


def _data(n: int = 400, seed: int = 0) -> Dataset:
    """A threshold AR with clear asymmetry: persistent at or below zero, little persistence above; x follows y."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = (0.9 * y[t - 1] if y[t - 1] <= 0 else 0.1 * y[t - 1]) + rng.standard_normal()
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + rng.standard_normal()
    idx = pd.period_range("1900Q1", periods=n, freq="Q", name="time")
    return Dataset.from_frame(pd.DataFrame({"y": y, "x": x}, index=idx))


@pytest.fixture(scope="module")
def data() -> Dataset:
    return _data()


@pytest.fixture(scope="module")
def tar(data):
    return ThresholdAR("y", lags=1, delay=1).fit(data)


def test_identical_regimes_give_the_linear_irf_for_any_size(tar):
    linear = replace(tar, high=tar.low.copy(), cov_high=tar.cov_low.copy())
    sd, phi = np.sqrt(tar.sigma2), tar.low[1]
    expected = sd * phi ** np.arange(9)
    r = linear.girf(size=(1.0, -1.0, 2.5), horizons=8, draws=50)
    for s, size in enumerate(r.sizes):
        for g in range(len(r.groups)):
            np.testing.assert_allclose(r.values[g, s, :, 0, 0], size * expected, atol=1e-10)
    assert np.allclose(r.differences().to_numpy(), 0, atol=1e-10)


def test_identical_regimes_of_a_threshold_var_give_the_var_cholesky_irf(data):
    tv = threshold_var(data, ["y", "x"], lags=1)
    linear = replace(tv, coefs_high=tv.coefs_low.copy())
    A = tv.coefs_low[1:].T[None]  # (1, K, K): lag 1
    from pymetrix.var import _ma

    expected = _ma(A, 6) @ np.linalg.cholesky(tv.sigma)
    r = linear.girf(horizons=6, draws=40, size=2.0)
    np.testing.assert_allclose(r.values[0, 0], 2.0 * expected, atol=1e-10)
    np.testing.assert_allclose(r.values[1, 0], 2.0 * expected, atol=1e-10)


def test_identical_regimes_of_a_smooth_transition_ar_give_the_linear_irf(data):
    star = SmoothTransitionAR("y", lags=1).fit(data)
    linear = replace(star, phi2=star.phi1.copy())
    expected = np.sqrt(star.sigma2) * star.phi1[1] ** np.arange(7)
    r = linear.girf(size=-1.5, horizons=6, draws=40)
    for g in range(len(r.groups)):
        np.testing.assert_allclose(r.values[g, 0, :, 0, 0], -1.5 * expected, atol=1e-10)


def test_an_odd_draw_count_is_rounded_to_mirrored_pairs(tar):
    """Antithetic pairs make the linear case exact whatever the count: 201 draws are 100 pairs."""
    linear = replace(tar, high=tar.low.copy())
    r = linear.girf(horizons=4, draws=201, history="all")
    expected = np.sqrt(tar.sigma2) * tar.low[1] ** np.arange(5)
    np.testing.assert_allclose(r.values[0, 0, :, 0, 0], expected, atol=1e-10)
    assert r.draws == 200


def test_an_asymmetric_threshold_ar_responds_by_regime(data):
    tar = ThresholdAR("y", lags=1, delay=1, trim=0.15).fit(data)
    r = tar.girf(horizons=6, draws=200, regime="fixed")
    low, high = r.values[0, 0, :, 0, 0], r.values[1, 0, :, 0, 0]
    assert r.groups == ("low", "high")
    assert low[3] > 0.5 * low[0]  # persistent at or below the threshold
    assert abs(high[3]) < 0.1 * high[0]  # dies out at once above it
    ev = tar.girf(horizons=6, draws=200)
    # evolving, a shock in the high regime can push the series into the persistent one, and a positive shock in the low
    # regime pushes it out: the evolving responses lie between the fixed ones
    assert ev.values[1, 0, 3, 0, 0] > high[3] and ev.values[0, 0, 3, 0, 0] < low[3]
    d = ev.differences()
    assert list(d.columns) == ["high minus low: y <- y"]
    assert d.iloc[3, 0] < 0


def test_sign_and_size_asymmetry_show_in_the_low_regime(tar):
    r = tar.girf(size=(1, -1, 2), horizons=6, draws=400, history="low")
    pos, neg, two = (r.values[0, s, :, 0, 0] for s in range(3))
    # a negative shock keeps the series in the persistent regime, a positive one pushes it out
    assert -neg[4] > pos[4]
    assert not np.allclose(two / 2, pos, atol=1e-3)
    scaled = r.scaled()
    assert scaled.shape == (7, 3)


def test_ms_fixed_regime_is_the_existing_irf(data):
    ms = MSVAR(["y", "x"], lags=1, switching="all").fit(data, starts=2)
    for j in range(2):
        g = ms.girf(history=j, regime="fixed", horizons=6, draws=10)
        np.testing.assert_allclose(g.values[0, 0], ms.irf(regime=j, periods=6).values, atol=1e-12)
    ev = ms.girf(horizons=6, draws=200, history=0)
    assert ev.regime_dynamics == "evolve" and "evolve" in ev.summary().notes[0]
    fixed = ms.girf(horizons=6, draws=200, history=0, regime="fixed")
    assert "held fixed" in fixed.summary().notes[0]
    assert not np.allclose(ev.values, fixed.values)  # the lag coefficients switch: the regime path matters


def test_ms_evolve_from_a_date_and_bands(data):
    ms = MSVAR(["y"], lags=1).fit(data, starts=2)
    g = ms.girf(history=["regimes", "1950Q1"], horizons=4, draws=100, bands=8, coverage=0.68, seed=3)
    assert g.groups == ("regime 0", "regime 1", "1950Q1")
    assert g.lower is not None and np.all(g.lower <= g.upper + 1e-12)
    assert g.difference_lower.shape == (2, 1, 5, 1, 1)
    assert "parameter draws" in g.summary().notes[-2] or any("bands" in n for n in g.summary().notes)


def test_the_same_seed_gives_the_same_responses(tar):
    a = tar.girf(size=(1, -1), horizons=5, draws=60, seed=4, bands=5)
    b = tar.girf(size=(1, -1), horizons=5, draws=60, seed=4, bands=5)
    c = tar.girf(size=(1, -1), horizons=5, draws=60, seed=5, bands=5)
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.lower, b.lower)
    assert not np.array_equal(a.values, c.values)


def test_bands_cover_the_point_response_for_threshold_models(tar, data):
    r = tar.girf(horizons=4, draws=100, bands=30)
    assert r.lower.shape == r.values.shape
    assert np.all(r.lower[:, :, 1:] < r.upper[:, :, 1:])
    tv = threshold_var(data, ["y", "x"], lags=1).girf(shock="x", horizons=3, draws=40, bands=5)
    assert tv.shocks == ("x",) and tv.values.shape == (2, 1, 4, 2, 1)


def test_output_frames_tables_and_figure(tar):
    r = tar.girf(size=(1, -1), horizons=4, draws=40, bands=4)
    assert isinstance(r, GeneralisedIRF)
    frame = r.to_frame()
    assert "low, size 1: y <- y lower" in frame.columns
    assert r.response("high", -1.0).iloc[0] == pytest.approx(-np.sqrt(tar.sigma2))
    assert len(r.table().rows) and len(r.difference_table().rows) and len(r.summary().rows) == 4
    fig = r.plot()
    assert len(fig.panels) == 2
    assert "evolve" in repr(r)


def test_threshold_var_with_an_outside_threshold_variable_needs_fixed(data):
    tv = threshold_var(data, ["x"], lags=1, threshold="y")
    with pytest.raises(SpecificationError, match="regime='fixed'"):
        tv.girf(horizons=3, draws=10)
    r = tv.girf(horizons=3, draws=10, regime="fixed")
    assert r.groups == ("regime 1", "regime 2")


def test_bad_arguments_are_refused(tar):
    with pytest.raises(PyMetrixError, match="evolve"):
        tar.girf(regime="sometimes")
    with pytest.raises(SpecificationError, match="nonzero"):
        tar.girf(size=0)
    with pytest.raises(SpecificationError, match="not a regime"):
        tar.girf(history="middle")
    with pytest.raises(SpecificationError, match="not a variable"):
        tar.girf(shock="z")


def test_a_linear_var_matches_its_own_irf_through_identical_regimes(data):
    """The threshold VAR with both regimes equal to a VAR's coefficients reproduces that VAR's Cholesky responses."""
    var = VAR(["y", "x"], lags=1).fit(data)
    irf = var.irf(5, draws=0)
    tv = threshold_var(data, ["y", "x"], lags=1)
    # the VAR's coefficients in the threshold VAR's layout: constant, then lag 1 (columns are equations)
    A = irf.values[1] @ np.linalg.inv(irf.values[0])
    B = np.vstack([np.zeros((1, 2)), A.T])
    sigma = irf.values[0] @ irf.values[0].T
    linear = replace(tv, coefs_low=B, coefs_high=B, sigma=sigma)
    r = linear.girf(horizons=5, draws=20, history="all")
    np.testing.assert_allclose(r.values[0, 0], irf.values, atol=1e-9)


def test_the_dialog_records_the_call_and_its_script_replays(data):
    from pymetrix.commands import Session
    from pymetrix.commands.var_extra import GeneralisedImpulseResponses

    session = Session()
    session.objects["data"] = data
    session.objects["tar"] = ThresholdAR("y", lags=1, delay=1).fit(data)
    cmd = GeneralisedImpulseResponses("tar", size="1, -1", history="low, high", horizons=4, draws=40, regime="fixed", bands=3)
    assert not cmd.validate(session)
    r = session.run(cmd)
    direct = session["tar"].girf(size=(1.0, -1.0), history=["low", "high"], horizons=4, draws=40, regime="fixed", bands=3)
    np.testing.assert_array_equal(r.values, direct.values)
    assert "tar.girf(" in session.script() and "regime='fixed'" in session.script()
    assert GeneralisedImpulseResponses("tar", size="one").validate(session)
    assert cmd.to_code().startswith("girf = tar.girf(size=(1.0, -1.0), history=['low', 'high']")
