"""Business-cycle dating (pymetrix.cycles): Harding and Pagan's BBQ, Bry and Boschan's monthly procedure, the phase
statistics and the concordance of two cycles.

Independent checks: hand-built series whose turning points are known, with each censoring rule at its boundary (a
phase or cycle exactly as long as the rule allows is kept, one period shorter is not; a turning point exactly ``ends``
periods from the start is kept, one nearer is not; an end peak lower than a value nearer the end is dropped); the
phase statistics worked by hand; R's BCDating 0.9.8 (R 4.3.3; GPL-2, run separately and its output recorded) on
twenty simulated random walks and on US real GDP; BBQ on US real GDP (statsmodels' macrodata, 1959Q1-2009Q3, from
FRED) against the NBER's quarterly chronology (pymetrix.recessions); the concordance index against Harding and
Pagan's (2002) identity and its HAC t-test against statsmodels called directly. Bry and Boschan's procedure is checked
on hand-built monthly series only (BCDating implements BBQ, not the monthly procedure)."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from pymetrix import HP, Dataset, concordance, date_cycles
from pymetrix.cycles import _censor
from pymetrix.errors import SpecificationError


def _q(values, start: str = "2000Q1", name: str = "y") -> pd.Series:
    return pd.Series(np.asarray(values, float), index=pd.period_range(start, periods=len(values), freq="Q"), name=name)


def _zigzag(knots, n: int) -> np.ndarray:
    """Straight lines through (position, value) knots: the knots are the only local extremes."""
    x, v = zip(*knots)
    return np.interp(np.arange(n), x, v)


def _turns(dating) -> list[tuple[int, str]]:
    first = dating.values.index[0]
    return [(int(p.ordinal - first.ordinal), t[0].upper()) for p, t in zip(dating.turns["period"], dating.turns["type"])]


# -- BBQ by hand -------------------------------------------------------------------------------------------------------


@pytest.mark.reference("date_cycles", ref="hand-built quarterly series with known turning points (Harding and Pagan 2002 rules)",
                       what="peaks and troughs, each censoring rule at its boundary", tol="exact")
def test_bbq_censoring_rules_at_their_boundaries():
    # a phase of exactly 2 quarters (peak at 6, trough at 8) is kept by the default rule, dropped when 3 are needed:
    # the trough that ends it goes and of the two peaks then in a row the higher (14) is kept
    y = _q(_zigzag([(0, 0), (6, 6), (8, 4), (14, 10), (20, 2), (26, 8)], 27))
    assert _turns(date_cycles(y)) == [(6, "P"), (8, "T"), (14, "P"), (20, "T")]
    assert _turns(date_cycles(y, min_phase=3)) == [(14, "P"), (20, "T")]
    # a cycle (peak to peak) of exactly 5 quarters is kept; with 6 needed the lower peak goes, and the trough left first
    # is then lower than the start, so it goes by the rule for the ends
    y = _q(_zigzag([(0, 0), (5, 5), (7, 3), (10, 6), (16, 0), (22, 6)], 23))
    assert _turns(date_cycles(y)) == [(5, "P"), (7, "T"), (10, "P"), (16, "T")]
    assert _turns(date_cycles(y, min_cycle=6)) == [(10, "P"), (16, "T")]
    # ends: a trough exactly 3 periods from the start is kept with ends=3, dropped with ends=4
    y = _q(_zigzag([(0, 5), (3, 0), (9, 6), (15, 0), (19, 4)], 20))
    assert _turns(date_cycles(y, k=1, ends=3)) == [(3, "T"), (9, "P"), (15, "T")]
    assert _turns(date_cycles(y, k=1, ends=4)) == [(9, "P"), (15, "T")]
    # the first peak (8 at 4) is lower than the first value (10): dropped (Bry and Boschan's rule for the ends)
    y = _q([10, 5, 6, 7, 8, 6, 4, 2, 4, 6, 8, 10, 12, 10, 8, 6, 4, 6, 8, 10])
    assert _turns(date_cycles(y)) == [(7, "T"), (12, "P"), (16, "T")]
    # a peak lower than the trough after it (left by other rules) goes with its phase
    z = np.array([0, 1, 5, 4, 3, 6, 7, 8, 9, 10, 11.0])
    assert _censor(z, [(2, 1), (4, -1), (9, 1)], 1, 1, 0, end_values=False) == [(2, 1), (4, -1), (9, 1)]
    assert _censor(z, [(2, 1), (6, -1), (9, 1)], 1, 1, 0, end_values=False) == [(9, 1)]  # the trough (7) above the peak (5)
    # alternation: of two peaks in a row the higher is kept
    assert _censor(z, [(2, 1), (4, -1), (5, 1), (9, 1)], 1, 1, 0, end_values=False) == [(2, 1), (4, -1), (9, 1)]


@pytest.mark.reference("CycleDating", ref="hand calculation of Harding and Pagan's (2002) phase statistics",
                       what="durations, amplitudes, cumulative movements, excess, steepness, phases", tol="1e-12")
def test_phase_statistics_by_hand():
    y = _q([0, 1, 2, 3, 9, 8, 4, 3, 2, 3, 4, 5, 6, 7, 8, 9, 10, 8, 7, 6])
    d = date_cycles(y)
    assert _turns(d) == [(4, "P"), (8, "T"), (16, "P")]
    rec, exp = d.phase_frame.iloc[0], d.phase_frame.iloc[1]
    # the recession: 9 to 2 over 4 quarters by 8, 4, 3, 2; C = (-1 - 5 - 6 - 7) - (-7) / 2 = -15.5; triangle -14
    assert (rec["phase"], rec["duration"], rec["amplitude"]) == ("recession", 4, -7.0)
    assert rec["cumulative"] == pytest.approx(-15.5, abs=1e-12) and rec["triangle"] == pytest.approx(-14.0, abs=1e-12)
    assert rec["excess"] == pytest.approx(-0.375, abs=1e-12) and rec["steepness"] == pytest.approx(-1.75, abs=1e-12)
    # the expansion: a straight line from 2 to 10 over 8 quarters, so no excess
    assert (exp["phase"], exp["duration"], exp["amplitude"], exp["cumulative"], exp["excess"]) == ("expansion", 8, 8.0, 32.0, 0.0)
    stats = d.statistics()
    assert stats.loc["recession", "phases"] == 1 and stats.loc["expansion", "duration"] == 8
    # 1 from the period after the peak through the trough; before the first turning point the phase leading into it,
    # after the last the phase it begins
    assert d.phases.tolist() == [0] * 5 + [1] * 4 + [0] * 8 + [1] * 3
    assert d.spans() == (("2001Q2", "2002Q1", "recessions (dated)"), ("2004Q2", "2004Q4", "recessions (dated)"))
    assert list(d.peaks.astype(str)) == ["2001Q1", "2004Q1"] and list(d.troughs.astype(str)) == ["2002Q1"]


# -- BBQ against R's BCDating ------------------------------------------------------------------------------------------

# R 4.3.3, BCDating 0.9.8 (archived on CRAN in 2026), on the random walks _walk(seed) written as CSV:
#   d <- read.csv("rw.csv"); for (n in names(d)) { b <- BBQ(ts(d[[n]], start = c(2000, 1), frequency = 4))
#   cat(n, "P:", paste(b@peaks, collapse = ","), "T:", paste(b@troughs, collapse = ","), "\n") }
# positions counted from 1, as R does
BCDATING = {
    0: ([8, 26, 58, 75, 81, 97], [17, 28, 62, 77, 85, 100]),
    1: ([24, 40, 62, 82, 95, 106], [26, 44, 64, 84, 99, 108]),
    2: ([27, 42, 65, 75, 97], [4, 30, 45, 68, 77, 101]),
    3: ([13, 36, 89, 94, 112], [9, 15, 40, 91, 96, 117]),
    4: ([4, 19, 29, 37, 42, 68, 76, 88], [9, 22, 33, 39, 46, 70, 81, 92]),
    5: ([6, 15, 26, 34, 42, 53, 75, 80, 92, 100, 113], [8, 21, 31, 38, 48, 56, 78, 85, 95, 102, 116]),
    6: ([11, 24, 54, 69, 83, 94, 104], [13, 26, 56, 71, 85, 97, 112]),
    7: ([3, 16, 26, 63, 98, 112], [6, 23, 34, 65, 102, 116]),
    8: ([30, 37, 48, 78, 91, 101, 115], [7, 32, 44, 54, 80, 95, 107, 117]),
    9: ([9, 31, 43, 48, 53, 65, 72], [3, 11, 35, 45, 50, 55, 67, 75]),
    10: ([14, 20, 40, 55, 64, 87], [3, 18, 23, 42, 62, 69, 89]),
    11: ([20, 43, 85, 91, 118], [29, 47, 88, 93]),
    12: ([5, 24, 31, 68, 77, 85, 98], [8, 28, 34, 70, 79, 87, 102]),
    13: ([40, 62, 67, 85, 102, 115], [43, 64, 71, 89, 106, 118]),
    14: ([18, 32, 57, 83, 91, 111], [4, 20, 35, 62, 87, 94, 113]),
    15: ([20, 27, 39, 68, 82, 94, 107], [22, 30, 42, 74, 84, 96, 109]),
    16: ([8, 52, 64, 79, 94], [10, 55, 68, 83, 103]),
    17: ([10, 28, 45, 52, 57, 67, 94, 109, 117], [8, 13, 31, 48, 54, 59, 69, 96, 111]),
    18: ([46, 56, 78, 95, 117], [50, 67, 80, 97]),
    19: ([16, 26, 33, 68, 83, 95, 106, 116], [18, 29, 39, 70, 87, 99, 110]),
}
# where the two differ, and why: BCDating does not check the last cycle of peaks or of troughs (walk 14: its peaks
# 111 and 114 are 3 quarters apart, under 5), and applies the cycle rule to all peaks before all troughs, where
# pymetrix takes the shortest cycle first, so a run of short cycles can be resolved differently (walk 3)
DIFFERENT = {3: ([13, 36, 64, 85, 94, 112], [9, 15, 40, 66, 88, 96, 117]), 14: ([18, 32, 57, 83, 91, 114], [4, 20, 35, 62, 87, 94, 116])}


def _walk(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.round(np.cumsum(0.5 + rng.standard_normal(120)), 6)


@pytest.mark.reference("date_cycles", ref="R BCDating 0.9.8 BBQ (R 4.3.3), recorded: 20 simulated random walks of 120 quarters",
                       what="peaks and troughs (18 of 20 identical; the 2 others explained)", tol="exact")
def test_bbq_matches_bcdating_on_random_walks():
    for seed, (peaks, troughs) in BCDATING.items():
        d = date_cycles(_q(_walk(seed)))
        ours = ([t + 1 for t, kind in _turns(d) if kind == "P"], [t + 1 for t, kind in _turns(d) if kind == "T"])
        assert ours == DIFFERENT.get(seed, (peaks, troughs)), seed


# 100 * log real GDP, statsmodels' macrodata (FRED, accessed December 2009; public domain), 1959Q1-2009Q3. BCDating
# 0.9.8's BBQ on it (R 4.3.3): peaks 5 43 60 85 91 126 198, troughs 8 45 65 87 93 129 (positions from 1)
GDP_PEAKS = ["1960Q1", "1969Q3", "1973Q4", "1980Q1", "1981Q3", "1990Q2", "2008Q2"]
GDP_TROUGHS = ["1960Q4", "1970Q1", "1975Q1", "1980Q3", "1982Q1", "1991Q1"]


def _gdp() -> pd.Series:
    import statsmodels.api as sm

    m = sm.datasets.macrodata.load_pandas().data
    return _q(100 * np.log(m["realgdp"].to_numpy()), "1959Q1", "gdp")


@pytest.mark.reference("date_cycles", ref="R BCDating 0.9.8 BBQ (R 4.3.3) on US real GDP (statsmodels macrodata), recorded; the "
                       "NBER's quarterly chronology", what="peaks and troughs; agreement with the NBER's dates",
                       tol="exact (BCDating); NBER: 10 of 13 dates within 1 quarter, all within 3")
def test_bbq_on_us_gdp_against_bcdating_and_the_nber():
    from pymetrix.recessions import turning_points

    d = date_cycles(_gdp())
    assert list(d.peaks.astype(str)) == GDP_PEAKS and list(d.troughs.astype(str)) == GDP_TROUGHS
    nber = turning_points("nber", "Q")
    inside = nber[(nber["peak"] >= "1959Q3") & (nber["trough"] <= "2009Q1")]  # dates the rule for the ends lets BBQ find
    offsets = []
    for kind, ours in (("peak", d.peaks), ("trough", d.troughs)):
        for p in ours:
            gaps = [(p - pd.Period(q, freq="Q")).n for q in nber[kind]]
            offsets.append(min(gaps, key=abs))
    # 1960, 1969-70, 1973-75, 1980, 1981-82, 1990-91 and 2007: every turning point is near one of the NBER's, and no
    # recession is found that the NBER does not date; of its 7 complete recessions in the sample, 2001 is missed (GDP
    # did not fall in two quarters in a row in this vintage)
    assert sorted(offsets, key=abs) == [0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 2, -3, -3]
    assert sum(abs(o) <= 1 for o in offsets) == 10 and max(abs(o) for o in offsets) == 3
    assert len(inside) == 7 and "2001Q1" in set(inside["peak"]) and not (d.peaks == pd.Period("2001Q1", freq="Q")).any()
    from pymetrix.recessions import recession_series

    test = concordance(d, recession_series(d.values.index))
    assert test.details["concordance index"] == pytest.approx(0.9212, abs=5e-5) and test.p_value < 1e-10


def _has_bcdating() -> bool:
    if shutil.which("Rscript") is None:
        return False
    return subprocess.run(["Rscript", "-e", "library(BCDating)"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _has_bcdating(), reason="needs R with the BCDating package (archived on CRAN; not on CI)")
def test_bbq_matches_bcdating_on_its_own_data(tmp_path):
    # BCDating's bundled Iran.non.Oil.GDP.Cycle (GPL-2, so not copied here: read from the package at test time). Its BBQ:
    # peaks 15 26 37 47 57 65 72 77 94 100, troughs 5 24 29 45 53 60 68 74 82 98 102. pymetrix agrees except that it
    # drops trough 98 and peak 100: troughs 98 and 102 are 4 quarters apart, under the 5 of the cycle rule, which
    # BCDating does not check for the last cycle
    out = tmp_path / "iran.csv"
    subprocess.run(["Rscript", "-e", f'library(BCDating); data(Iran.non.Oil.GDP.Cycle); write.csv(as.numeric(Iran.non.Oil.GDP.Cycle), "{out}")'],
                   check=True, capture_output=True)
    y = pd.read_csv(out).iloc[:, -1].to_numpy()
    turns = _turns(date_cycles(_q(y, "1988Q1")))
    assert [t + 1 for t, k in turns if k == "P"] == [15, 26, 37, 47, 57, 65, 72, 77, 94]
    assert [t + 1 for t, k in turns if k == "T"] == [5, 24, 29, 45, 53, 60, 68, 74, 82, 102]


# -- Bry and Boschan, monthly ------------------------------------------------------------------------------------------


def _monthly(spike: tuple[int, float] | None = None) -> pd.Series:
    t = np.arange(240.0)
    y = 100 + 0.1 * t + 5 * np.sin(2 * np.pi * t / 48)
    if spike:
        y[spike[0]] += spike[1]
    return pd.Series(y, index=pd.period_range("2000-01", periods=240, freq="M"), name="ip")


@pytest.mark.reference("date_cycles", ref="hand-built monthly series (Bry and Boschan 1971): a four-year cycle on a trend, whose "
                       "extremes are known, with and without a strike-like outlier", what="peaks and troughs", tol="exact")
def test_bry_boschan_on_hand_built_monthly_series():
    truth = [13, 35, 61, 83, 109, 131, 157, 179, 205, 227]  # the discrete extremes of the smooth series
    d = date_cycles(_monthly())
    assert d.method == "bry_boschan" and [t for t, _ in _turns(d)] == truth
    assert [k for _, k in _turns(d)] == ["P", "T"] * 5
    assert d.provenance.resolved["k"] == 5 and d.provenance.resolved["min_cycle"] == 15 and d.provenance.resolved["ends"] == 6
    # a fall of 30 in month 95, mid-expansion: replaced as an extreme value, so it makes no trough; without the
    # replacement (or by BBQ on the series itself) it does
    struck = _monthly((95, -30.0))
    assert [t for t, _ in _turns(date_cycles(struck))] == truth
    assert 95 in [t for t, _ in _turns(date_cycles(struck, outliers=None))]
    assert 95 in [t for t, _ in _turns(date_cycles(struck, method="bbq"))]
    used = date_cycles(struck).provenance.resolved["by_series"]["ip"]
    assert used["outliers replaced"] >= 1 and 3 <= used["short moving average"] <= 6
    # the monthly rules: a turning point within 6 months of the start is not dated, one 6 months in is
    late = pd.Series(_monthly().to_numpy()[7:], index=pd.period_range("2000-01", periods=233, freq="M"), name="ip")
    assert _turns(date_cycles(late))[0] == (6, "P")
    early = pd.Series(_monthly().to_numpy()[8:], index=pd.period_range("2000-01", periods=232, freq="M"), name="ip")
    assert _turns(date_cycles(early))[0] == (27, "T")


# -- growth cycles, panels, phases as events ---------------------------------------------------------------------------


def test_growth_cycles_date_the_filtered_gap():
    data = Dataset.example("sample_macro").derive(ly="100*log(y)")
    by_option = date_cycles(data, "ly", detrend=HP())
    by_name = date_cycles(data, "ly", detrend="hp")
    on_gap = date_cycles(data.filter("ly", HP()), "ly_cycle")
    pd.testing.assert_frame_equal(by_option.turns, on_gap.turns)
    pd.testing.assert_frame_equal(by_name.turns, on_gap.turns)
    assert by_option.detrend == "HP(lambda=1600)" and by_option.provenance.resolved["detrend"] == "HP(lambda=1600)"
    classical = date_cycles(data, "ly")
    assert len(by_option.turns) > len(classical.turns)  # slowdowns below trend count in the growth cycle
    with pytest.raises(SpecificationError):
        date_cycles(data, "ly", detrend="loess")


def test_a_panel_is_dated_entity_by_entity():
    panel = Dataset.example("crisis_panel")
    d = date_cycles(panel, "credit_gap")
    assert d.panel and len(d.entities) == 12
    for e in ("C01", "C07"):
        alone = date_cycles(panel.frame["credit_gap"].xs(e, level=0).rename("credit_gap"))
        mine = d.turns[d.turns["entity"] == e].drop(columns="entity").reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, alone.turns)
        pd.testing.assert_series_equal(d.phases.xs(e, level=0), alone.phases, check_names=False)
    pairs = d.concordance()
    assert pairs.shape == (12, 12) and np.allclose(np.diag(pairs), 1.0) and np.allclose(pairs, pairs.T)
    assert "C03" in d.plot("C03").title and d.plot().shade


def test_phases_are_events_for_early_warning():
    from pymetrix import event_windows

    d = date_cycles(_gdp())
    w = event_windows(d.phases, horizon=4)
    onsets = w.index[w["onset"] == 1]
    assert [str(p) for p in onsets] == [str(p + 1) for p in d.peaks]  # each recession starts the period after its peak


# -- concordance -------------------------------------------------------------------------------------------------------


@pytest.mark.reference("concordance", ref="Harding and Pagan's (2002) identity for the index; statsmodels OLS with HAC "
                       "(Newey-West) standard errors called directly for the t-test (Harding and Pagan 2006)",
                       what="concordance index, rho_S, t-statistic, p-value", tol="1e-12")
def test_concordance_by_hand_and_against_statsmodels():
    import statsmodels.api as sm
    from scipy import stats

    a = date_cycles(_q(_walk(1)))
    b = date_cycles(_q(_walk(6)))
    test = concordance(a, b)
    x, z = a.phases.to_numpy(), b.phases.to_numpy()
    mx, mz, sx, sz = x.mean(), z.mean(), x.std(), z.std()
    rho = np.corrcoef(x, z)[0, 1]
    assert test.details["concordance index"] == pytest.approx(np.mean(x * z + (1 - x) * (1 - z)), abs=1e-12)
    assert test.details["concordance index"] == pytest.approx(1 + 2 * rho * sx * sz + 2 * mx * mz - mx - mz, abs=1e-12)
    assert test.details["correlation of the phases (rho_S)"] == pytest.approx(rho, abs=1e-12)
    lags = int(np.floor(4 * (120 / 100) ** (2 / 9)))
    fit = sm.OLS(z, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    assert test.details["HAC lags"] == lags == test.provenance.resolved["lags"]
    assert test.statistic == pytest.approx(fit.tvalues[1], abs=1e-12)
    assert test.p_value == pytest.approx(2 * stats.norm.sf(abs(fit.tvalues[1])), abs=1e-12)
    # a cycle against itself concords perfectly; 0/1 series are accepted as well as datings
    assert concordance(a, a.phases, lags=2).details["concordance index"] == 1.0
    assert a.concordance(b).statistic == test.statistic
    with pytest.raises(SpecificationError):
        concordance(a, pd.Series(2.0, index=a.phases.index))


# -- the result, the call and the dialog -------------------------------------------------------------------------------


def test_views_and_the_recorded_call():
    from pymetrix.views import sections

    d = date_cycles(_gdp())
    assert [t for t, _ in sections(d)] == ["Turning points", "Graph", "Phases", "Statistics", "Provenance"]
    assert d.summary().rows and isinstance(d.to_frame(), pd.DataFrame) and "7 peaks, 6 troughs" in repr(d)
    fig = d.plot()
    assert fig.shade[0][:2] == ("1960Q2", "1960Q4") and len(fig.panels[0].layers) == 3
    assert d.table().rows[1][-1] == 3  # quarters from the 1960Q1 peak to the 1960Q4 trough
    assert d.provenance.resolved == {"method": "bbq", "k": 2, "min_phase": 2, "min_cycle": 5, "ends": 2}
    with pytest.raises(SpecificationError):
        date_cycles(_gdp(), method="bry_boschan")  # monthly only
    with pytest.raises(SpecificationError):
        date_cycles(_gdp(), min_phase=0)
    gappy = _gdp().copy()
    gappy.iloc[50] = np.nan
    with pytest.raises(SpecificationError):
        date_cycles(gappy)


def test_the_dialog_records_and_replays_the_call():
    from pymetrix.commands import COMMANDS, DateBusinessCycles, Session
    from pymetrix.commands.menus import menu_order

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro").derive(ly="100*log(y)")
    s.run(DateBusinessCycles("ly", detrend="hp", add_phases=True, name="dating"))
    assert s.history[-1].code.splitlines()[0] == "dating = date_cycles(data, series='ly', detrend='hp')"
    pd.testing.assert_frame_equal(s["dating"].turns, date_cycles(s["data"], "ly", detrend="hp").turns)
    assert "ly_recession" in s["data"].names
    s.run(DateBusinessCycles("ly", method="bbq", min_cycle=6, name="six"))
    assert "min_cycle=6" in s.history[-1].code and s["six"].settings["min_cycle"] == 6
    ns = {**s.initial, "data": Dataset.example("sample_macro").derive(ly="100*log(y)")}
    exec(s.script(), ns)  # noqa: S102 - the recorded script replays
    pd.testing.assert_frame_equal(ns["dating"].turns, s["dating"].turns)
    assert DateBusinessCycles("nothing").validate(s) and DateBusinessCycles("ly", data="none").validate(s)
    places = {info.cls.__name__: path for info, path in menu_order(list(COMMANDS.values()))}
    assert places["DateBusinessCycles"] == "Data → Statistics → Date business cycles…"
