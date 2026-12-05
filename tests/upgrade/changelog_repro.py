"""Reproduce the before and after figures of CHANGELOG.md's "Unreleased" -> "Changed results" entries.

    QT_QPA_PLATFORM=offscreen envA/bin/python -I tests/upgrade/changelog_repro.py OUT/a24.json
    QT_QPA_PLATFORM=offscreen envB/bin/python -I tests/upgrade/changelog_repro.py OUT/a25.json
    python -I tests/upgrade/changelog_repro.py --compare OUT/a24.json OUT/a25.json

Each ``entry_*`` function builds the fixture the entry describes (from the tests the commit that added it changed)
with API that both versions have, and returns the figures by name. ``CLAIMS`` lists what the entry says each figure
was (0.1.0a24) and is (0.1.0a25), with the tolerance its rounding implies. ``--compare`` prints the table.
"""

from __future__ import annotations

import json
import math
import sys
import traceback
import warnings
from pathlib import Path

warnings.simplefilter("ignore")

if "--compare" not in sys.argv:
    import numpy as np
    import pandas as pd

    import pymetrix

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import corpus

    print(pymetrix.__file__, pymetrix.__version__, corpus.which_pymetrix(), flush=True)
    from pymetrix import Dataset, Equation, OLS


ENTRIES = {}


def entry(fn):
    ENTRIES[fn.__name__] = fn
    return fn


def _err(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {str(e)[:300]}"


# -- KPSS lags=0 (tests/test_qa_time_series.py's fixture) ---------------------------------------------------------------
@entry
def kpss_lags_zero():
    n = 104
    rng = np.random.default_rng(349)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.89 * x[t - 1] + 0.03 * t + rng.normal(scale=0.6)
    d = Dataset.from_frame(pd.DataFrame({"x": x}, index=pd.period_range("1994Q1", periods=n, freq="Q")))
    out = {}
    for trend in ("c", "ct"):
        r = d.test("kpss", variable="x", trend=trend, lags=0)
        out[f"{trend}: statistic"] = r.statistic
        out[f"{trend}: p"] = r.p_value
        out[f"{trend}: lags used"] = r.details.get("lags used")
    return out


# -- DFM loadings, the guide's example (gr, gip, gemp, pmi; gy; as known on 15 February 2025) ----------------------------
def _nowcast_data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


@entry
def dfm_loadings():
    from pymetrix import DynamicFactor

    q, m = _nowcast_data()
    fit = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"]).fit(q, m.as_of("2025-02-15"))
    load = fit.to_frame()
    out = {"loglike": fit.stats["loglike"], "nowcast 2025Q1": float(fit.nowcast("gy").loc["2025Q1"].iloc[0])
           if hasattr(fit.nowcast("gy").loc["2025Q1"], "iloc") else float(fit.nowcast("gy").loc["2025Q1"])}
    for s in ("gr", "gip", "gemp", "pmi", "gy"):
        out[f"loading {s}"] = float(load.loc[s].iloc[0])
    return out


# -- lag history before the indicators' sample start (tests/test_mixed_frequency_sample_start.py) -----------------------
def _first(x):
    v = x.loc["2025Q1"]
    return float(v.iloc[0]) if hasattr(v, "iloc") else float(v)


@entry
def mf_lag_history():
    from pymetrix import DynamicFactor, MixedFrequencyBVAR

    q, m = _nowcast_data()
    started = m.with_sample(start="2010-01")
    out = {}
    out["MF-BVAR nowcast 2025Q1"] = _err(lambda: _first(MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=3,
                                                                          seed=0).fit(q, started).nowcast(q, started)))
    out["DFM nowcast 2025Q1"] = _err(lambda: _first(DynamicFactor(monthly=["gr", "gemp", "pmi"], quarterly=["gy"])
                                                    .fit(q, started).nowcast("gy")))
    trimmed = m.select(span=("2010-01", None))  # the indicators trimmed at the sample's start: no lag history
    out["DFM nowcast 2025Q1, data trimmed"] = _err(lambda: _first(DynamicFactor(monthly=["gr", "gemp", "pmi"], quarterly=["gy"])
                                                                  .fit(q, trimmed).nowcast("gy")))
    out["MF-BVAR nowcast 2025Q1, data trimmed"] = _err(lambda: _first(MixedFrequencyBVAR(
        monthly=("gr", "pmi"), quarterly=("gy",), lags=3, seed=0).fit(q, trimmed).nowcast(q, trimmed)))
    return out


# -- Diebold-Mariano with a gap (tests/test_qa_forecast_eval.py) -------------------------------------------------------
@entry
def dm_calendar_lags():
    from pymetrix import Backtest

    def make(actual, prediction, target, h, label):
        return Backtest(pd.DataFrame({"target": target, "origin": (target - h).astype(str), "horizon": h, "variable": "x",
                                      "actual": actual, "forecast": prediction, "error": actual - prediction}), label=label)

    target = pd.period_range("2000Q1", periods=21, freq="Q").delete([6, 9, 10, 15, 16, 17])
    z = np.random.default_rng(4).normal(size=len(target))
    actual = np.zeros(len(target))
    a = make(actual, 1.4 * z + 0.8 * np.roll(z, 1), target, 3, "a")
    b = make(actual, 0.7 * z, target, 3, "b")
    r = a.compare(b, "x", 3)
    return {"HLN statistic": r.statistic, "observations": r.details.get("observations"), "n": len(target)}


@entry
def dm_no_variance():
    from pymetrix import diebold_mariano

    r = diebold_mariano(np.full(12, 2.0), np.full(12, 1.0))
    s = diebold_mariano(np.full(12, 1.0), np.full(12, 1.0))
    return {"4 vs 1 statistic": r.statistic, "4 vs 1 p": r.p_value, "identical statistic": s.statistic,
            "identical p": s.p_value}


# -- missing cluster labels (tests/test_qa_micro.py) ---------------------------------------------------------------------
@entry
def cluster_missing_label():
    from pymetrix import Cluster

    rng = np.random.default_rng(140)
    g, t = np.indices((28, 10))
    x = rng.normal(size=g.shape)
    rng.uniform(0.5, 2, size=g.shape)
    y = 0.8 + 1.3 * x + rng.normal(size=28)[g] + 0.1 * t + rng.normal(size=g.shape) * (1 + x**2 / 4)
    f = pd.DataFrame({"id": g.ravel(), "year": t.ravel() + 2000, "x": x.ravel(), "y": y.ravel()})
    f["group"] = (f.id % 7).astype(float)
    f.loc[f.index[[0, 3, 5]], "group"] = np.nan
    fit = Equation("y ~ x").fit(Dataset.from_frame(f, entity="id", time="year", freq="Y"), method=OLS(cov=Cluster("group")))
    return {"slope": fit.params["x"], "clustered se": fit.params.se[-1], "nobs": fit.provenance.nobs}


# -- two-step Arellano-Bond Hansen J (tests/test_qa_micro.py) -------------------------------------------------------------
@entry
def ab_hansen_j():
    from pymetrix.estimation import ArellanoBond

    rng = np.random.default_rng(120)
    n, t = 95, 8
    alpha = rng.normal(size=n)
    y = np.empty((n, t))
    y[:, 0] = 2 * alpha + rng.normal(size=n)
    for i in range(1, t):
        y[:, i] = 0.55 * y[:, i - 1] + alpha + rng.normal(size=n)
    grid = pd.DataFrame({"id": np.repeat(np.arange(n), t), "year": np.tile(np.arange(2000, 2000 + t), n), "y": y.ravel()})
    fit = Equation("y ~ y[-1]").fit(Dataset.from_frame(grid, entity="id", time="year", freq="Y"),
                                    method=ArellanoBond(lags="2:3", collapse=True, time_effects=False, two_step=True))
    return {"hansen_j": fit.stats["hansen_j"], "hansen_j p": fit.stats.get("hansen_j_pvalue", fit.stats.get("hansen_p")),
            "coefficient": fit.params["y[-1]"]}


# -- backtests carry the fit's specification (tests/test_sweep_sample.py) --------------------------------------------------
@entry
def backtest_specification():
    from pymetrix import VAR, backtest

    rng = np.random.default_rng(6)
    idx = pd.period_range("2000Q1", periods=96, freq="Q", name="time")
    x = rng.normal(size=len(idx))
    stable = np.arange(len(idx)) % 3 != 0
    y = np.where(stable, 1.5, 6.0) * x + rng.normal(size=len(idx)) + np.where(stable, 0.0, 10.0)
    y[:24] += 14 * x[:24]
    data = Dataset.from_frame(pd.DataFrame({"x": x, "y": y, "stable": stable.astype(int),
                                            "w": np.where(stable, 40.0, 0.5)}, index=idx))
    start, origin, target = map(str, idx[[24, 76, 77]])
    out = {}
    for label, settings in (("where", {"where": "stable == 1"}), ("weights", {"weights": "w"})):
        fitted = Equation("y ~ x").fit(data, span=(start, origin), **settings)
        out[f"{label}: direct"] = fitted.forecast(data, span=(target, target), dynamic=True).frame["forecast"].iloc[0]
        out[f"{label}: backtest"] = backtest(fitted, data, (origin, origin), horizon=1).errors["forecast"].iloc[0]
    var = VAR(["y", "x"], lags=2).fit(data, span=(start, origin))
    out["VAR: direct"] = var.forecast(data, (target, target)).frame["y"].iloc[0]
    bt = backtest(var, data, (origin, origin), horizon=1).errors
    out["VAR: backtest"] = bt[bt.variable == "y"]["forecast"].iloc[0]
    return out


# -- weekly and daily data with a value held back (tests/test_sweep_sample.py) ----------------------------------------------
@entry
def weekly_held_value():
    from pymetrix import ReleaseCalendar
    from pymetrix.nowcast_weekly import weekly_to_monthly

    out = {}
    for frequency, days in (("W-SAT", ["2025-01-04", "2025-01-11", "2025-01-18", "2025-01-25", "2025-02-01"]),
                            ("D", list(pd.date_range("2025-01-01", "2025-02-03", freq="D").strftime("%Y-%m-%d")))):
        idx = pd.PeriodIndex(days, freq=frequency, name="time")
        frame = pd.DataFrame({"x": np.arange(1.0, len(idx) + 1)}, index=idx)
        frame.loc[idx[1], "x"] = 1000.0
        data = Dataset.from_frame(frame)
        cal = ReleaseCalendar.from_table(pd.DataFrame({"series": ["x"], "period": [str(idx[1])], "date": ["2025-02-10"]}))
        for day in ("2025-02-05", "2025-02-10"):
            v = weekly_to_monthly(data, day, how="sum", calendar=cal).frame.loc[pd.Period("2025-01", "M"), "x"]
            out[f"{frequency} January on {day}"] = float(v)
    return out


# -- the nowcast backtest's AR benchmark (tests/test_sweep_sample.py's mixed fixture) -------------------------------------
@entry
def nowcast_ar_benchmark():
    from pymetrix import nowcast_backtest

    rng = np.random.default_rng(42)
    months = pd.period_range("2015-01", "2024-12", freq="M", name="time")
    quarters = pd.period_range("2015Q1", "2024Q4", freq="Q", name="time")
    x = rng.normal(size=len(months))
    z = 0.4 * x + rng.normal(size=len(months))
    xq = x.reshape(-1, 3).mean(axis=1)
    g = 1.0 + 1.3 * xq + rng.normal(scale=0.25, size=len(quarters))
    frame = pd.DataFrame({"g": g}, index=quarters).drop(index="2022Q3")
    high = Dataset.from_frame(pd.DataFrame({"x": x, "z": z}, index=months))

    def prediction(quarterly, monthly):
        return pd.Series([0.0], index=pd.PeriodIndex(["2023Q1"], freq="Q"))

    r = nowcast_backtest(prediction, Dataset.from_frame(frame), high, "g", ("2023Q1", "2023Q1"), days=(-1, -1), step=1,
                         lags={"g": 30})
    return {"benchmark (2022Q3 omitted)": float(r.nowcasts["benchmark"].iloc[0])}


# -- growth at risk across an absent quarter (tests/test_sweep_sample.py) ---------------------------------------------------
@entry
def growth_at_risk_gap():
    from pymetrix.growth_at_risk import growth_at_risk

    rng = np.random.default_rng(3)
    idx = pd.period_range("1990Q1", periods=120, freq="Q", name="time")
    frame = pd.DataFrame({"g": rng.normal(2, 1, 120), "f": rng.normal(size=120),
                          "level": 100 + np.cumsum(rng.normal(1, 1, 120))}, index=idx)
    gap = pd.Period("2000Q1", "Q")
    blank = frame.where(pd.Series(frame.index != gap, index=frame.index), axis=0)
    out = {}
    for label, f in (("blank", blank), ("omitted", frame.drop(index=gap))):
        r = growth_at_risk(Dataset.from_frame(f), "g", ["f"], horizons=(4,))
        out[f"{label}: observations h=4"] = len(r.fits[(4, 0.5)].resid)
        out[f"{label}: median slope"] = float(r.fits[(4, 0.5)].params.values[-1])
    return out


# -- the numerical sweep's example (tests/test_sweep_numerical.py) -----------------------------------------------------------
def _sweep_frame():
    rng = np.random.default_rng(2024)
    index = pd.period_range("1990Q1", periods=120, freq="Q", name="time")
    x, z = rng.normal(size=(2, len(index)))
    w = np.exp(0.8 * x + 0.3 * rng.normal(size=len(index)))
    e = rng.normal(size=len(index)) / np.sqrt(w)
    u = np.r_[e[0], e[1:] + 0.5 * e[:-1]]
    y = 0.7 + 1.2 * x - 0.4 * z + u
    return pd.DataFrame({"y": y, "x": x, "z": z, "w": w, "iv": x + 0.5 * rng.normal(size=len(index))}, index=index)


@entry
def wls_forecast_and_likelihood():
    frame = _sweep_frame()
    train = frame.iloc[:-10]
    out = {}
    for factor in (1.0, 100.0):
        data = Dataset.from_frame(frame.assign(w=factor * frame.w))
        fit = Equation("y ~ x + z").fit(data, span=(None, str(train.index[-1])), weights="w")
        span = (str(frame.index[-10]), str(frame.index[-1]))
        fc = fit.forecast(data, span, coefficients=False).frame
        out[f"x{factor:g}: first shock se"] = float(fc["se"].iloc[0])
        full = Equation("y ~ x + z").fit(data, weights="w")
        out[f"x{factor:g}: loglike (full sample)"] = full.stats["loglike"]
        out[f"x{factor:g}: aic (full sample)"] = full.stats["aic"]
    return out


@entry
def hac_calendar():
    frame = _sweep_frame()
    gaps = frame.index[[11, 12, 31, 47, 62, 63, 64]]
    out = {}
    for lags in (1, 3):
        for corr in (True, False):
            fit = Equation("y ~ x + z").fit(Dataset.from_frame(frame.drop(gaps)),
                                            method=OLS(cov="hac", hac_lags=lags, hac_correction=corr))
            out[f"lags {lags}, correction {corr}: se x"] = float(fit.params.se[1])
    return out


@entry
def arma_errors_after_gap():
    from pymetrix import ARMA

    rng = np.random.default_rng(121)
    n = 400
    dates = pd.period_range("1940Q1", periods=n, freq="Q", name="time")
    e = rng.normal(size=n)
    u, y = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        u[t] = 0.46 * u[t - 1] + e[t]
        y[t] = 0.2 + 0.57 * y[t - 1] + u[t]
    frame = pd.DataFrame({"y": y}, index=dates)
    fit = Equation("y ~ y[-1]", errors=ARMA(ar=1)).fit(Dataset.from_frame(frame), span=(str(dates[1]), str(dates[-20])))
    span = (str(dates[len(dates) - 6]), str(dates[-1]))
    out = {"no gap: first se": float(fit.forecast(Dataset.from_frame(frame), span, dynamic=True).frame["se"].iloc[0])}
    for gap in (-12, -10, -9):
        altered = frame.copy()
        altered.iloc[gap, 0] = np.nan
        fc = _err(lambda: fit.forecast(Dataset.from_frame(altered), span, dynamic=True).frame)
        out[f"gap {gap}: first se"] = fc if isinstance(fc, str) else float(fc["se"].iloc[0])
        out[f"gap {gap}: first forecast"] = fc if isinstance(fc, str) else float(fc["forecast"].iloc[0])
    return out


@entry
def two_way_cluster_labels():
    from pymetrix import Cluster

    rng = np.random.default_rng(413)
    pairs = [("A|B", "C"), ("A", "B|C"), ("A|B", "B|C"), ("D", "C"), ("E", "F"), ("A", "C"), ("A", "F"), ("D", "B|C"),
             ("E", "C"), ("D", "F")]
    rows = pd.DataFrame(pairs * 14, columns=["left", "right"])
    rows.index = pd.RangeIndex(len(rows), name="obs")
    rows["x"] = rng.normal(size=len(rows))
    cell = pd.factorize(pd.MultiIndex.from_frame(rows[["left", "right"]]))[0]
    rows["y"] = 1.0 + 1.5 * rows.x + rng.normal(scale=2, size=len(pairs))[cell] + rng.normal(size=len(rows))
    fit = Equation("y ~ x").fit(Dataset.from_frame(rows.reset_index(), entity="obs"), method=OLS(cov=Cluster("left", "right")))
    return {"slope variance": float(fit.params.cov[1, 1])}


# -- tests/test_numerical_leftovers.py's examples ------------------------------------------------------------------------------
def _leftover_frame():
    rng = np.random.default_rng(2031)
    index = pd.period_range("1990Q1", periods=120, freq="Q", name="time")
    x = rng.normal(size=len(index))
    w1 = np.exp(0.9 * x + 0.3 * rng.normal(size=len(index)))
    w2 = np.exp(-0.6 * x + 0.4 * rng.normal(size=len(index)))
    e = rng.normal(size=(2, len(index)))
    e[1] = 0.6 * e[0] + 0.8 * e[1]
    y1 = 0.5 + 1.2 * x + e[0] / np.sqrt(w1)
    y2 = -0.3 + 0.7 * x + e[1] / np.sqrt(w2)
    return pd.DataFrame({"y1": y1, "y2": y2, "x": x, "w1": w1, "w2": w2}, index=index)


@entry
def weighted_simulation_and_band():
    from pymetrix import Model

    frame = _leftover_frame()
    out = {}
    for factor in (1.0, 100.0):
        data = Dataset.from_frame(frame.assign(w1=factor * frame.w1))
        a = Equation("y1 ~ x").fit(data, span=(None, "2017Q4"), weights="w1")
        b = Equation("y2 ~ x").fit(data, span=(None, "2017Q4"), weights="w2")
        out[f"x{factor:g}: s (se_regression)"] = a.stats["se_regression"]
        out[f"x{factor:g}: 2 s"] = 2 * a.stats["se_regression"]
        w0 = factor * frame.w1.iloc[0]
        out[f"x{factor:g}: 2 s / sqrt(w 1990Q1)"] = 2 * a.stats["se_regression"] / math.sqrt(w0)
        sol = _err(lambda: Model([a]).solve(data, ("2018Q1", "2019Q4"), draws=4000, seed=17))
        out[f"x{factor:g}: simulated sd 2018Q1 (4000 draws, seed 17)"] = (
            sol if isinstance(sol, str) else float(sol.simulation["y1"].std(axis=1, ddof=1).iloc[0]))
        sol2 = _err(lambda: Model([a, b]).solve(data, ("2018Q1", "2019Q4"), draws=4000, seed=17))
        if isinstance(sol2, str):
            out[f"x{factor:g}: covariance 2018Q1"] = sol2
        else:
            E = sol2.simulation.errors
            out[f"x{factor:g}: covariance 2018Q1"] = float(np.mean(E[:, 0, 0] * E[:, 0, 1]))
    out["w1 1990Q1"] = float(frame.w1.iloc[0])
    return out


def _ar_frame():
    rng = np.random.default_rng(99)
    n = 100
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + rng.normal()
    x = rng.normal(size=n)
    return pd.DataFrame({"y": 1 + 0.8 * x + e, "x": x}, index=pd.period_range("2000Q1", periods=n, freq="Q", name="time"))


GAP = ["2010Q2", "2010Q3", "2015Q1"]


@entry
def serial_correlation_gaps():
    df = _ar_frame()
    fit = Equation("y ~ x").fit(Dataset.from_frame(df.drop(index=[pd.Period(p, "Q") for p in GAP])))
    return {"durbin_watson": fit.stats["durbin_watson"],
            "BG lags 2": _err(lambda: fit.test("breusch_godfrey", lags=2).statistic),
            "BG lags 2 presample drop": _err(lambda: fit.test("breusch_godfrey", lags=2, presample="drop").statistic),
            "Ljung-Box lags 3": _err(lambda: fit.test("ljung_box", lags=3).statistic),
            "ARCH lags 2": _err(lambda: fit.test("arch", lags=2).statistic)}


@entry
def serial_correlation_weighted():
    ar = _ar_frame()
    rng = np.random.default_rng(5)
    w = np.exp(0.8 * rng.normal(size=len(ar)))
    df = ar.assign(y=ar.y + 0.5 * rng.normal(size=len(ar)) / np.sqrt(w), w=w)
    out = {}
    for label, f in (("full", df), ("gapped", df.drop(index=[pd.Period(p, "Q") for p in GAP]))):
        fit = Equation("y ~ x").fit(Dataset.from_frame(f), weights="w")
        out[f"{label}: durbin_watson"] = fit.stats["durbin_watson"]
        out[f"{label}: Ljung-Box lags 3"] = _err(lambda: fit.test("ljung_box", lags=3).statistic)
        out[f"{label}: Ljung-Box lags 2"] = _err(lambda: fit.test("ljung_box", lags=2).statistic)
        out[f"{label}: ARCH lags 2"] = _err(lambda: fit.test("arch", lags=2).statistic)
        out[f"{label}: BG lags 2"] = _err(lambda: fit.test("breusch_godfrey", lags=2).statistic)
    return out


@entry
def zero_weights():
    rng = np.random.default_rng(8)
    n = 80
    x, z = rng.normal(size=(2, n))
    w = np.exp(0.7 * rng.normal(size=n))
    w[[5, 20, 21, 60]] = 0.0
    y = 1 + 0.5 * x + rng.normal(size=n) / np.sqrt(np.where(w > 0, w, 1))
    data = Dataset.from_frame(pd.DataFrame({"y": y, "x": x, "z": z + 0.7 * x, "w": w},
                                           index=pd.period_range("2000Q1", periods=n, freq="Q", name="time")))
    fit = Equation("y ~ x").fit(data, weights="w")
    white = Equation("y ~ x").fit(data, weights="w", method=OLS(cov="white"))
    return {"slope se": float(fit.params.se[1]), "nobs": fit.stats.get("nobs"), "df_resid": fit.stats.get("df_resid"),
            "HC1 se": float(white.params.se[1]), "se_regression": fit.stats["se_regression"],
            "loglike": fit.stats["loglike"]}


@entry
def toolkit_hac_time():
    from pymetrix import toolkit

    data = Dataset.from_frame(_ar_frame().drop(index=[pd.Period(p, "Q") for p in GAP]))
    d = toolkit.design("y ~ x", data)
    _, u = toolkit.least_squares(d.y, d.X)
    rows = toolkit.covariance("hac", d.X, u, d.df_resid, hac_lags=3)
    out = {"rows: slope se": float(np.sqrt(rows[1, 1]))}
    out["time=: slope se"] = _err(lambda: float(np.sqrt(toolkit.covariance("hac", d.X, u, d.df_resid, hac_lags=3,
                                                                           time=d.index)[1, 1])))
    out["OLS(cov='hac', hac_lags=3): slope se"] = float(Equation("y ~ x").fit(data, method=OLS(cov="hac", hac_lags=3)).params.se[1])
    return out


# -- Dynare predetermined_variables ---------------------------------------------------------------------------------------------
@entry
def dynare_predetermined():
    import tempfile

    from pymetrix import read_mod

    text = "var y k;\nvarexo e;\npredetermined_variables k;\nmodel;\nk(+1) = 0.7*k + e;\ny = k;\nend;\nshocks;\nvar e; stderr 1;\nend;\n"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "pre.mod"
        p.write_text(text)

        def go():
            m = read_mod(p)
            irf = m.solve().irf(4)
            frame = irf.to_frame() if hasattr(irf, "to_frame") else irf
            col = [c for c in frame.columns if "y" in str(c)][0]
            return [round(float(v), 10) for v in frame[col].to_numpy()[:4]]

        return {"irf of y to e": _err(go)}


# -- contributions and policy rules across a gap (tests/test_qa_a24_calendar_gaps.py) -----------------------------------------
@entry
def contributions_gap():
    from pymetrix.indexnumbers import contributions_to_growth

    quarters = pd.period_range("2023Q1", "2024Q4", freq="Q")
    Q = pd.DataFrame({"a": [40, 40, 40, 50, 55, 57, 60, 62.5], "b": [40, 40, 40, 50, 55, 57, 60, 62.5]}, index=quarters)
    P = pd.DataFrame(1.0, index=quarters, columns=["a", "b"])
    gap = pd.Period("2024Q2")
    out = {}
    for method in ("fisher", "laspeyres"):
        full = contributions_to_growth(quantities=Q, prices=P, method=method, change="year")
        g = contributions_to_growth(quantities=Q.drop(gap), prices=P.drop(gap), method=method, change="year")
        out[f"{method}: yoy total 2024Q4, full"] = float(full.loc["2024Q4", "total"])
        out[f"{method}: yoy total 2024Q4, 2024Q2 missing"] = float(g.loc["2024Q4", "total"])
    return out


@entry
def policy_rules_gap():
    from pymetrix.policy_rules import policy_rules

    rates = pd.DataFrame({"r": [1.0, 3.0, 2.0, 2.0], "pi": [2.0] * 4, "gap": [0.0] * 4},
                         index=pd.period_range("2024Q1", "2024Q4", freq="Q"))

    def rules(frame):
        return policy_rules(frame, "r", "pi", gap="gap", rules=["inertial", "first_difference", "balanced_approach"],
                            inflation_target=2.0, neutral_rate=2.0).prescriptions

    return {"inertial 2024Q3, full": float(rules(rates).loc["2024Q3", "Inertial"]),
            "inertial 2024Q3, 2024Q2 missing": float(rules(rates.drop(pd.Period("2024Q2"))).loc["2024Q3", "Inertial"])}


# -- what each entry says (before = 0.1.0a24, after = the candidate), with the tolerance its rounding implies --------------
NAN = "blank"
CLAIMS = [  # (entry heading, function, figure, before, after, tolerance)
    ("KPSS takes lags=0 as zero lags", "kpss_lags_zero", "c: statistic", 1.560, 10.112, 5e-4),
    ("KPSS takes lags=0 as zero lags", "kpss_lags_zero", "c: lags used", 6, 0, 0),
    ("KPSS takes lags=0 as zero lags", "kpss_lags_zero", "ct: statistic", 0.0791, 0.3077, 5e-5),
    ("KPSS takes lags=0 as zero lags", "kpss_lags_zero", "ct: p", 0.10, 0.01, 5e-3),
    ("KPSS takes lags=0 as zero lags", "kpss_lags_zero", "ct: lags used", 5, 0, 0),
    ("The dynamic factor model's loadings are estimated", "dfm_loadings", "loglike", -1547.262, -1534.894, 5e-4),
    ("The dynamic factor model's loadings are estimated", "dfm_loadings", "loading gr", -0.4274, -0.3532, 5e-5),
    ("The dynamic factor model's loadings are estimated", "dfm_loadings", "loading gip", -0.4787, -0.3975, 5e-5),
    ("The dynamic factor model's loadings are estimated", "dfm_loadings", "loading gemp", -0.5165, -0.5079, 5e-5),
    ("The dynamic factor model's loadings are estimated", "dfm_loadings", "loading pmi", -0.5703, -0.6911, 5e-5),
    ("The dynamic factor model's loadings are estimated", "dfm_loadings", "loading gy", -0.0696, -0.0692, 5e-5),
    ("The dynamic factor model's loadings are estimated", "dfm_loadings", "nowcast 2025Q1", 7.5356, 7.1303, 5e-5),
    ("DFM and MF-BVAR keep the months before the sample start", "mf_lag_history", "MF-BVAR nowcast 2025Q1", 0.0904, 0.0439, 5e-5),
    ("DFM and MF-BVAR keep the months before the sample start", "mf_lag_history", "DFM nowcast 2025Q1", 5.1297, 4.7633, 5e-5),
    ("DFM and MF-BVAR keep the months before the sample start", "mf_lag_history", "DFM nowcast 2025Q1, data trimmed", 5.1297, 4.7718, 5e-5),
    ("DFM and MF-BVAR keep the months before the sample start", "mf_lag_history", "MF-BVAR nowcast 2025Q1, data trimmed", 0.0904, 0.0904, 5e-5),
    ("Diebold-Mariano ... count lags in calendar periods", "dm_calendar_lags", "HLN statistic", 8.758536, 6.708254, 5e-7),
    ("Diebold-Mariano ... count lags in calendar periods", "dm_calendar_lags", "observations", None, 15, 0),
    ("A loss differential with no variance", "dm_no_variance", "4 vs 1 statistic", 0.0, math.inf, 0),
    ("A loss differential with no variance", "dm_no_variance", "4 vs 1 p", 1.0, 0.0, 0),
    ("A loss differential with no variance", "dm_no_variance", "identical p", None, 1.0, 0),
    ("A row with a missing cluster label is dropped", "cluster_missing_label", "slope", 1.3612780953, 1.3622177671, 5e-11),
    ("A row with a missing cluster label is dropped", "cluster_missing_label", "clustered se", 0.1154371359, 0.1184593664, 5e-11),
    ("A row with a missing cluster label is dropped", "cluster_missing_label", "nobs", 280, 277, 0),
    ("Two-step Arellano-Bond Hansen's J", "ab_hansen_j", "hansen_j", 0.615227, 0.621526, 5e-7),
    ("Two-step Arellano-Bond Hansen's J", "ab_hansen_j", "hansen_j p", 0.432826, 0.430481, 5e-7),
    ("Forecast backtests re-estimate the fit's own specification", "backtest_specification", "where: backtest", 2.4857, -0.1733, 5e-5),
    ("Forecast backtests re-estimate the fit's own specification", "backtest_specification", "where: direct", -0.1733, -0.1733, 5e-5),
    ("Forecast backtests re-estimate the fit's own specification", "backtest_specification", "weights: backtest", 2.5617, -0.1231, 5e-5),
    ("Forecast backtests re-estimate the fit's own specification", "backtest_specification", "VAR: backtest", 2.3603, -1.0078, 5e-5),
    ("Forecast backtests re-estimate the fit's own specification", "backtest_specification", "VAR: direct", -1.0078, -1.0078, 5e-5),
    ("Weekly and daily data: a month with a value held back", "weekly_held_value", "W-SAT January on 2025-02-05", 8, NAN, 0),
    ("Weekly and daily data: a month with a value held back", "weekly_held_value", "W-SAT January on 2025-02-10", 1008, 1008, 0),
    ("Weekly and daily data: a month with a value held back", "weekly_held_value", "D January on 2025-02-05", 494, NAN, 0),
    ("Weekly and daily data: a month with a value held back", "weekly_held_value", "D January on 2025-02-10", 1494, 1494, 0),
    ("The nowcast backtest's AR benchmark pairs dated lags", "nowcast_ar_benchmark", "benchmark (2022Q3 omitted)", 5.3851, 0.7465, 5e-5),
    ("Growth at risk ... count calendar periods", "growth_at_risk_gap", "blank: observations h=4", 111, 111, 0),
    ("Growth at risk ... count calendar periods", "growth_at_risk_gap", "omitted: observations h=4", 115, 111, 0),
    ("Weighted least-squares forecast uncertainty", "wls_forecast_and_likelihood", "x1: first shock se", 1.1573853, 0.5440320, 5e-8),
    ("Weighted least-squares forecast uncertainty", "wls_forecast_and_likelihood", "x100: first shock se", 11.5738534, 0.5440320, 5e-8),
    ("The weighted Gaussian likelihood is in observation units", "wls_forecast_and_likelihood", "x1: loglike (full sample)", -155.8882481, -140.3722305, 5e-8),
    ("The weighted Gaussian likelihood is in observation units", "wls_forecast_and_likelihood", "x1: aic (full sample)", 317.7765, None, 5e-5),
    ("The weighted Gaussian likelihood is in observation units", "wls_forecast_and_likelihood", "x100: aic (full sample)", 778.2935, None, 5e-5),
    ("Dynamic forecasts with ARMA errors after an old gap", "arma_errors_after_gap", "gap -12: first se", 1.56088973, 0.94563585, 5e-9),
    ("HAC lags in calendar periods", "hac_calendar", "lags 3, correction True: se x", 0.1447297, 0.1475746, 5e-8),
    ("Stochastic simulation of weighted equations", "weighted_simulation_and_band", "x1: simulated sd 2018Q1 (4000 draws, seed 17)", 1.0235, 1.2088, 5e-5),
    ("Stochastic simulation of weighted equations", "weighted_simulation_and_band", "x100: simulated sd 2018Q1 (4000 draws, seed 17)", 10.2354, 1.2088, 5e-5),
    ("Stochastic simulation of weighted equations", "weighted_simulation_and_band", "x1: covariance 2018Q1", 0.4884, 0.6879, 5e-5),
    ("Stochastic simulation of weighted equations", "weighted_simulation_and_band", "x100: covariance 2018Q1", 4.8840, 0.6879, 5e-5),
    ("The fit chart's band of a weighted fit", "weighted_simulation_and_band", "x1: 2 s", 2.0362, None, 5e-5),
    ("The fit chart's band of a weighted fit", "weighted_simulation_and_band", "x1: 2 s / sqrt(w 1990Q1)", None, 1.8502, 5e-5),
    ("The fit chart's band of a weighted fit", "weighted_simulation_and_band", "w1 1990Q1", 1.2112, 1.2112, 5e-5),
    ("Durbin-Watson and the serial-correlation tests count calendar periods", "serial_correlation_gaps", "durbin_watson", 1.054113, 1.033909, 5e-7),
    ("Durbin-Watson and the serial-correlation tests count calendar periods", "serial_correlation_gaps", "BG lags 2", 22.7263, 19.5750, 5e-5),
    ("Durbin-Watson and the serial-correlation tests count calendar periods", "serial_correlation_gaps", "BG lags 2 presample drop", 22.2366, 19.3082, 5e-5),
    ("Durbin-Watson and the serial-correlation tests count calendar periods", "serial_correlation_gaps", "Ljung-Box lags 3", 24.8639, 20.2409, 5e-5),
    ("Durbin-Watson and the serial-correlation tests count calendar periods", "serial_correlation_gaps", "ARCH lags 2", 10.1219, 5.7750, 5e-5),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "full: durbin_watson", 1.172573, 1.032882, 5e-7),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "full: Ljung-Box lags 3", 21.5530, 31.6614, 5e-5),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "full: ARCH lags 2", 4.5176, 13.8506, 5e-5),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "full: BG lags 2", "refused", 23.1653, 5e-5),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "gapped: durbin_watson", 1.221939, 1.110043, 5e-7),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "gapped: Ljung-Box lags 3", 13.6434, 16.2845, 5e-5),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "gapped: ARCH lags 2", 3.0100, 5.2285, 5e-5),
    ("Serial-correlation statistics of a weighted fit", "serial_correlation_weighted", "gapped: BG lags 2", "refused", 14.5646, 5e-5),
    ("A row with weight 0 is left out of the sample", "zero_weights", "slope se", 0.0754212, 0.0774327, 5e-8),
    ("A row with weight 0 is left out of the sample", "zero_weights", "nobs", 80, 76, 0),
    ("A row with weight 0 is left out of the sample", "zero_weights", "df_resid", 78, 74, 0),
    ("A row with weight 0 is left out of the sample", "zero_weights", "HC1 se", 0.0753424, 0.0753933, 5e-8),
    ("A row with weight 0 is left out of the sample", "zero_weights", "se_regression", NAN, 0.9489817, 5e-8),
    ("A row with weight 0 is left out of the sample", "zero_weights", "loglike", NAN, -100.399968, 5e-7),
    ("toolkit.covariance takes time=", "toolkit_hac_time", "rows: slope se", 0.1095642, 0.1095642, 5e-8),
    ("toolkit.covariance takes time=", "toolkit_hac_time", "time=: slope se", "refused", 0.1083251, 5e-8),
    ("toolkit.covariance takes time=", "toolkit_hac_time", "OLS(cov='hac', hac_lags=3): slope se", None, 0.1083251, 5e-8),
    ("Two-way cluster covariance no longer depends on the labels", "two_way_cluster_labels", "slope variance", 0.00318651, 0.00364748, 5e-9),
    ("Dynare models with predetermined_variables", "dynare_predetermined", "irf of y to e", "refused (indeterminate)", [0.0, 1.0, 0.7, 0.49], 1e-9),
    ("Contributions to growth across a calendar gap", "contributions_gap", "laspeyres: yoy total 2024Q4, 2024Q2 missing", 56.25, NAN, 1e-9),
    ("Contributions to growth across a calendar gap", "contributions_gap", "laspeyres: yoy total 2024Q4, full", 25.0, 25.0, 1e-9),
    ("Contributions to growth across a calendar gap", "contributions_gap", "fisher: yoy total 2024Q4, 2024Q2 missing", 56.25, NAN, 1e-9),
    ("Policy rules across a calendar gap", "policy_rules_gap", "inertial 2024Q3, 2024Q2 missing", 1.45, NAN, 1e-9),
    ("Policy rules across a calendar gap", "policy_rules_gap", "inertial 2024Q3, full", 3.15, 3.15, 1e-9),
]


def _matches(value, claim, tol) -> str:
    if claim is None:
        return "-"
    if isinstance(value, str) and value.startswith("ERROR"):
        return "yes" if isinstance(claim, str) and claim.startswith("refused") else "NO (error)"
    if isinstance(claim, str):
        if claim == NAN:
            return "yes" if value is None or (isinstance(value, float) and math.isnan(value)) else "NO"
        return "NO (claimed refused)"
    if isinstance(claim, list):
        return "yes" if isinstance(value, list) and all(abs(a - b) <= tol for a, b in zip(value, claim)) else "NO"
    if value is None or isinstance(value, (str, list)):
        return "NO"
    if math.isinf(claim):
        return "yes" if value == claim else "NO"
    return "yes" if abs(value - claim) <= tol + 1e-12 else "NO"


def compare(a_path: str, b_path: str) -> None:
    a, b = json.load(open(a_path)), json.load(open(b_path))

    def get(d, fn, fig):
        v = d.get(fn, {})
        return v.get(fig, "missing") if isinstance(v, dict) else v

    def show(v):
        if isinstance(v, float):
            return f"{v:.10g}"
        return str(v)

    print("| Entry | Figure | Claimed before | A (0.1.0a24) | before reproduces | Claimed after | B (candidate) | after reproduces |")
    print("|---|---|---|---|---|---|---|---|")
    for heading, fn, fig, before, after, tol in CLAIMS:
        va, vb = get(a, fn, fig), get(b, fn, fig)
        print(f"| {heading} | {fig} | {show(before)} | {show(va)} | {_matches(va, before, tol)} | {show(after)} | {show(vb)} | "
              f"{_matches(vb, after, tol)} |")


def main() -> None:
    if sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
        return
    out = {}
    for name, fn in ENTRIES.items():
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001
            out[name] = f"ERROR {type(e).__name__}: {str(e)[:300]} | {traceback.format_exc()[-600:]}"
        print(name, out[name] if isinstance(out[name], str) else "ok", flush=True)

    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
        return v

    Path(sys.argv[1]).write_text(json.dumps(clean(out), indent=1, default=str))


if __name__ == "__main__":
    main()
