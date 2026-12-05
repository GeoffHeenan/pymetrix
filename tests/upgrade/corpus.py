"""The upgrade corpus: what a user of 0.1.0a24 made, as the steps of a desktop session, and the numbers to compare.

Shared by ``build_corpus.py`` (run with the published 0.1.0a24) and ``check_upgrade.py`` (run with the candidate). It
uses only what both versions have: the dialogs' commands with the arguments 0.1.0a24's dialogs write, and Python
typed in the Immediate window (``Session.run_code``), which the project keeps as code steps.

Not a test module: it needs two environments (PyPI 0.1.0a24 and the checkout), so pytest does not collect it
(``conftest.py`` here ignores the folder).

An item is a name and a list of steps:

- ``("cmd", "FitEquation", {...})``: a dialog's command, by class name and arguments;
- ``("code", "...")``: Python run in the session (the Immediate window);
- ``("howto", "<page>")``: every step of a How do I page's "In the app" section, as 0.1.0a24's ``howto.steps.STEPS``
  writes them (the builder expands it into "cmd" and "raw" steps, so the check replays exactly what 0.1.0a24 ran);
- ``("raw", "@name")``: a page's step that is not a dialog (``howto.steps.run_raw``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

def which_pymetrix() -> str:
    """"a24" for the published 0.1.0a24, "a25" for the candidate (whose core still says 0.1.0a24 before the release
    commit; told apart by a task page only the candidate has). Refuses a pymetrix imported from a source checkout."""
    import pymetrix
    from pymetrix.howto.steps import STEPS

    assert "site-packages" in pymetrix.__file__, f"pymetrix imported from {pymetrix.__file__}: run with -I outside the checkout"
    new = "estimate-a-policy-effect-with-treated-and-comparison-groups" in STEPS
    if pymetrix.__version__ == "0.1.0a24" and not new:
        return "a24"
    assert new, (pymetrix.__version__, pymetrix.__file__)
    return "a25"


EX = ("cmd", "LoadExample", {"dataset": "sample_macro", "name": "data"})
MONTHLY = ("cmd", "LoadExample", {"dataset": "sample_monthly", "name": "monthly"})

# Data with an omitted period, a blank period and weights: many of 0.1.0a25's changes are about these.
GAPPED = '''
import numpy as np, pandas as pd
from pymetrix import Dataset
_rng = np.random.default_rng(2031)
_idx = pd.period_range("1990Q1", periods=100, freq="Q", name="time")
_x = _rng.normal(size=100)
_e = np.zeros(100)
for _t in range(1, 100):
    _e[_t] = 0.5 * _e[_t - 1] + _rng.normal()
_w = np.exp(0.8 * _x + 0.3 * _rng.normal(size=100))
_frame = pd.DataFrame({"y": 1.0 + 0.8 * _x + _e / np.sqrt(_w), "x": _x, "w": _w,
                       "z": _x + 0.5 * _rng.normal(size=100)}, index=_idx)
full = Dataset.from_frame(_frame)
_g = _frame.drop([pd.Period("1995Q2", "Q"), pd.Period("2003Q3", "Q")])
_g.loc[pd.Period("2010Q1", "Q"), "y"] = np.nan
gapped = Dataset.from_frame(_g)
'''

ITEMS: dict[str, list[tuple]] = {}

# -- the How do I pages' recorded steps (0.1.0a24's table), offline ones -------------------------------------------
HOWTO = ["estimate-and-test-an-equation", "estimate-a-var", "bring-in-an-iris-or-dynare-model", "run-a-forecast-round",
         "save-and-share-a-project", "cointegration-in-a-short-sample", "seasonally-adjust-a-series",
         "bring-in-an-eviews-model", "make-a-report", "check-a-forecasts-record", "solve-a-large-backward-looking-model",
         "reconcile-components-to-a-total", "nowcast-gdp", "estimate-the-effect-of-a-policy-change",
         "make-a-surveillance-heatmap", "build-a-qpm-forecast", "evaluate-early-warning-signals",
         "check-whether-a-result-survives"]
for _stem in HOWTO:
    ITEMS[f"howto_{_stem}"] = [("howto", _stem)]

# -- equations: covariances, weights, conditions, samples ------------------------------------------------------------
ITEMS["ols_covariances"] = [
    EX,
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "name": "classic"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "cov": "white", "name": "white"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "cov": "hc3", "name": "hc3"}),
    # the dialog's default HAC lags (0) meant automatic in 0.1.0a24; schema 2 opens it as empty (automatic)
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "cov": "hac", "hac_lags": 0, "name": "hac_auto"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "cov": "hac", "hac_lags": 4, "name": "hac4"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "cov": "hac", "hac_lags": 4,
                            "hac_correction": False, "name": "hac4_nocorr"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y)", "start": "2005Q1", "end": "2019Q4", "name": "span"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y)", "where": "g > 30", "name": "where"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y)", "weights": "g", "name": "wls"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y)", "weights": "g", "cov": "hac", "hac_lags": 2, "name": "wls_hac"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y)", "ar": "1", "method": "ML", "name": "ar1"}),
    ("cmd", "FitEquation", {"formula": "dlog(c) ~ dlog(y)", "variance": "garch", "method": "ML", "name": "garch"}),
    ("cmd", "RunTest", {"source": "classic", "test": "breusch_godfrey", "options": "lags=4", "name": "bg"}),
    ("cmd", "RunTest", {"source": "classic", "test": "white", "options": "", "name": "white_test"}),
    ("cmd", "Forecast", {"fit": "wls", "start": "2023Q1", "end": "2024Q4", "name": "fc_wls"}),
    ("cmd", "FitRolling", {"formula": "dlog(c) ~ dlog(y)", "window": 40, "cov": "hac", "name": "rolling"}),
]

ITEMS["gapped_equations"] = [
    ("code", GAPPED),
    ("cmd", "FitEquation", {"formula": "y ~ x", "data": "full", "cov": "hac", "hac_lags": 3, "name": "full_hac"}),
    ("cmd", "FitEquation", {"formula": "y ~ x", "data": "gapped", "name": "gap_ols"}),
    ("cmd", "FitEquation", {"formula": "y ~ x", "data": "gapped", "cov": "hac", "hac_lags": 3, "name": "gap_hac"}),
    ("cmd", "FitEquation", {"formula": "y ~ x", "data": "gapped", "cov": "hac", "hac_lags": 0, "name": "gap_hac_auto"}),
    ("cmd", "FitEquation", {"formula": "y ~ x", "data": "gapped", "weights": "w", "name": "gap_wls"}),
    ("cmd", "FitEquation", {"formula": "y ~ x", "data": "full", "weights": "w", "name": "full_wls"}),
    ("cmd", "FitEquation", {"formula": "y ~ x + y[-1]", "data": "gapped", "name": "gap_dyn"}),
    ("cmd", "FitEquation", {"formula": "y ~ x", "data": "full", "endog": "x", "instruments": "z", "method": "IV",
                            "name": "iv"}),
    ("cmd", "RunTest", {"source": "gap_ols", "test": "breusch_godfrey", "options": "lags=2", "name": "gap_bg"}),
    ("cmd", "RunTest", {"source": "full_wls", "test": "breusch_godfrey", "options": "lags=2", "name": "wls_bg"}),
    ("code", "dw = {'full_hac': full_hac.stats['durbin_watson'], 'gap_ols': gap_ols.stats['durbin_watson'],\n"
             "      'gap_wls': gap_wls.stats['durbin_watson'], 'full_wls': full_wls.stats['durbin_watson']}\n"
             "ll = {'full_wls': full_wls.stats['loglike'], 'gap_wls': gap_wls.stats['loglike']}"),
    ("cmd", "Forecast", {"fit": "full_wls", "data": "full", "start": "2010Q1", "end": "2012Q4", "name": "fc_wls"}),
]

ITEMS["gmm_systems"] = [
    ("code", GAPPED),
    ("code", "from pymetrix import Equation, GMM, IV\n"
             "gmm_default = Equation('y ~ x').fit(full, method=GMM(instruments=['z', 'z[-1]']))\n"
             "gmm_hac = Equation('y ~ x').fit(full, method=GMM(instruments=['z', 'z[-1]'], cov='hac', hac_lags=2))\n"
             "gmm_iter = Equation('y ~ x').fit(full, method=GMM(instruments=['z', 'z[-1]'], steps='iterated'))\n"
             "gmm_gap = Equation('y ~ x').fit(gapped, method=GMM(instruments=['z', 'z[-1]'], cov='hac', hac_lags=2))"),
]

ITEMS["panel"] = [
    ("cmd", "LoadExample", {"dataset": "grunfeld", "name": "grunfeld"}),
    ("cmd", "FitEquation", {"formula": "invest ~ value + capital", "data": "grunfeld", "name": "pooled"}),
    ("cmd", "FitEquation", {"formula": "invest ~ value + capital", "data": "grunfeld", "cov": "cluster",
                            "cluster": "firm", "name": "clustered"}),
    ("code", "from pymetrix import Equation, RandomEffects, Between, FirstDifference\n"
             "re = Equation('invest ~ value + capital').fit(grunfeld, method=RandomEffects())\n"
             "fd = Equation('invest ~ value + capital').fit(grunfeld, method=FirstDifference())"),
    ("cmd", "LoadExample", {"dataset": "wage_panel", "name": "wages"}),
    ("cmd", "FitEquation", {"formula": "lwage ~ exper + union + married", "data": "wages", "cov": "cluster",
                            "cluster": "nr", "name": "wage_cl"}),
    ("cmd", "FitPanelVAR", {"variables": "invest, value", "by": "firm", "data": "grunfeld", "name": "pvar"}),
]

ITEMS["did"] = [
    ("cmd", "LoadExample", {"dataset": "policy_panel", "name": "panel"}),
    ("cmd", "DifferenceInDifferences", {"outcome": "y", "treatment": "d", "data": "panel", "name": "did"}),
    ("cmd", "DifferenceInDifferences", {"outcome": "y", "treatment": "d", "data": "panel", "controls": "x", "name": "did_x"}),
    ("cmd", "FitStaggeredDiD", {"outcome": "y", "treatment": "d", "data": "panel", "draws": 99, "name": "cs"}),
    ("cmd", "BaconDecompose", {"outcome": "y", "treatment": "d", "data": "panel", "name": "bacon"}),
]

# -- time series -----------------------------------------------------------------------------------------------------
ITEMS["univariate"] = [
    EX,
    ("cmd", "DeriveSeries", {"data": "data", "series": "ly", "formula": "log(y)"}),
    ("cmd", "DeriveSeries", {"data": "data", "series": "dly", "formula": "100*dlog(y)"}),
    ("cmd", "FitSARIMA", {"series": "dly", "order": "1, 0, 1", "name": "arma"}),
    ("cmd", "FitSARIMA", {"series": "ly", "order": "1, 1, 0", "name": "arima"}),
    ("cmd", "FitExponentialSmoothing", {"series": "ly", "trend": "add", "name": "ets"}),
    ("cmd", "FitTheta", {"series": "ly", "name": "theta"}),
    ("cmd", "FitUnobservedComponents", {"series": "ly", "name": "uc"}),
    ("cmd", "Forecast", {"fit": "arima", "start": "2025Q1", "end": "2026Q4", "name": "fc_arima"}),
    ("cmd", "Forecast", {"fit": "ets", "start": "2025Q1", "end": "2026Q4", "name": "fc_ets"}),
    ("cmd", "RunTest", {"source": "data", "test": "kpss", "options": "variable='ly'", "name": "kpss_auto"}),
    ("cmd", "RunTest", {"source": "data", "test": "kpss", "options": "variable='ly', lags=0", "name": "kpss_0"}),
    ("cmd", "RunTest", {"source": "data", "test": "kpss", "options": "variable='ly', lags=4", "name": "kpss_4"}),
    ("cmd", "RunTest", {"source": "data", "test": "adf", "options": "variable='ly'", "name": "adf"}),
    ("cmd", "RunTest", {"source": "data", "test": "phillips_perron", "options": "variable='ly'", "name": "pp"}),
]

ITEMS["multivariate"] = [
    EX,
    ("cmd", "DeriveSeries", {"data": "data", "series": "lc", "formula": "log(c)"}),
    ("cmd", "DeriveSeries", {"data": "data", "series": "ly", "formula": "log(y)"}),
    ("cmd", "DeriveSeries", {"data": "data", "series": "dly", "formula": "100*dlog(y)"}),
    ("cmd", "DeriveSeries", {"data": "data", "series": "dlc", "formula": "100*dlog(c)"}),
    ("cmd", "FitVAR", {"variables": "dly, dlc", "lags": "2", "name": "var"}),
    ("cmd", "ImpulseResponse", {"var": "var", "periods": 8, "draws": 100, "name": "irf"}),
    ("cmd", "Forecast", {"fit": "var", "start": "2025Q1", "end": "2026Q4", "name": "fc_var"}),
    ("cmd", "FitVAR", {"variables": "dly, dlc", "lags": "2", "bayesian": True, "draws": 500, "name": "bvar"}),
    ("cmd", "Forecast", {"fit": "bvar", "start": "2025Q1", "end": "2026Q4", "name": "fc_bvar"}),
    ("cmd", "FitVECM", {"variables": "lc, ly", "lags": 1, "rank": "1", "name": "vecm"}),
    ("cmd", "Forecast", {"fit": "vecm", "start": "2025Q1", "end": "2026Q4", "name": "fc_vecm"}),
]

ITEMS["forecast_round_fan"] = [
    EX,
    ("cmd", "DeriveSeries", {"data": "data", "series": "dly", "formula": "100*dlog(y)"}),
    ("cmd", "FitEquation", {"formula": "dly ~ dly[-1]", "name": "ar"}),
    ("cmd", "Forecast", {"fit": "ar", "start": "2025Q1", "end": "2026Q4", "dynamic": True, "name": "fc"}),
    ("cmd", "RunBacktest", {"fit": "ar", "start": "2012Q1", "end": "2022Q4", "horizon": 8, "name": "bt"}),
    ("cmd", "MakeFanChart", {"forecast": "fc", "variable": "dly", "backtest": "bt", "name": "fan"}),
]

ITEMS["backtests_gapped"] = [
    EX,
    ("cmd", "DeriveSeries", {"data": "data", "series": "dly", "formula": "100*dlog(y)"}),
    ("cmd", "DeriveSeries", {"data": "data", "series": "dlc", "formula": "100*dlog(c)"}),
    ("cmd", "FitEquation", {"formula": "dly ~ dly[-1]", "name": "ar"}),
    ("cmd", "FitEquation", {"formula": "dly ~ dlc[-1]", "name": "adl"}),
    ("cmd", "FitEquation", {"formula": "dly ~ dly[-1]", "where": "dlc > 0", "name": "ar_where"}),
    ("cmd", "FitEquation", {"formula": "dly ~ dly[-1]", "weights": "g", "name": "ar_wls"}),
    ("cmd", "RunBacktest", {"fit": "ar", "start": "2012Q1", "end": "2022Q4", "horizon": 3, "name": "bt_ar"}),
    ("cmd", "RunBacktest", {"fit": "adl", "start": "2012Q1", "end": "2022Q4", "horizon": 3, "name": "bt_adl"}),
    ("cmd", "RunBacktest", {"fit": "ar_where", "start": "2012Q1", "end": "2022Q4", "horizon": 3, "name": "bt_where"}),
    ("cmd", "RunBacktest", {"fit": "ar_wls", "start": "2012Q1", "end": "2022Q4", "horizon": 3, "name": "bt_wls"}),
    ("cmd", "CompareBacktests", {"first": "bt_ar", "second": "bt_adl", "variable": "dly", "horizon": 1, "name": "dm1"}),
    ("cmd", "CompareBacktests", {"first": "bt_ar", "second": "bt_adl", "variable": "dly", "horizon": 3, "name": "dm3"}),
    ("code", "from pymetrix import diebold_mariano\n"
             "import numpy as np, pandas as pd\n"
             "_i = pd.period_range('2010Q1', periods=24, freq='Q')\n"
             "_keep = [p for k, p in enumerate(_i) if k not in (5, 6, 13)]\n"
             "_r = np.random.default_rng(7)\n"
             "e1 = pd.Series(_r.normal(size=len(_keep)), index=pd.PeriodIndex(_keep))\n"
             "e2 = pd.Series(_r.normal(size=len(_keep)) * 1.3 + 0.2, index=pd.PeriodIndex(_keep))\n"
             "dm_gap = diebold_mariano(e1, e2, horizon=3)\n"
             "dm_arr = diebold_mariano(e1.to_numpy(), e2.to_numpy(), horizon=3)"),
]

# -- nowcasting --------------------------------------------------------------------------------------------------------
NOW_BASE = [
    EX, MONTHLY,
    ("cmd", "DeriveSeries", {"data": "data", "series": "gy", "formula": "400*dlog(y)"}),
    ("cmd", "DeriveSeries", {"data": "monthly", "series": "gr", "formula": "1200*dlog(retail)"}),
    ("cmd", "DeriveSeries", {"data": "monthly", "series": "gip", "formula": "1200*dlog(ip)"}),
    ("cmd", "DeriveSeries", {"data": "monthly", "series": "gemp", "formula": "1200*dlog(emp)"}),
]
ITEMS["nowcast_bridge"] = [
    *NOW_BASE,
    ("cmd", "DataAsOf", {"when": "2025-02-15", "data": "monthly", "name": "feb"}),
    ("cmd", "FitBridge", {"formula": "gy ~ gip + pmi", "low": "data", "high": "feb", "name": "bridge"}),
    ("code", "nc_bridge = bridge.nowcast(data, feb)"),
    ("cmd", "BacktestNowcasts", {"model": "bridge", "variable": "gy", "first": "2022Q1", "last": "2024Q4", "low": "data",
                                 "high": "monthly", "step": 28, "name": "nbt"}),
]
ITEMS["nowcast_bridge_sample"] = [
    *NOW_BASE,
    ("cmd", "SetSample", {"data": "data", "start": "2005Q1", "end": "2022Q4"}),
    ("cmd", "FitBridge", {"formula": "gy ~ gip + pmi", "low": "data", "high": "monthly", "name": "bridge_s"}),
    ("code", "nc_bridge_s = bridge_s.nowcast(data, monthly)"),
]
ITEMS["nowcast_dfm_mfbvar"] = [
    *NOW_BASE,
    ("cmd", "DataAsOf", {"when": "2025-02-15", "data": "monthly", "name": "feb"}),
    ("cmd", "FitDynamicFactor", {"monthly": "gr, gip, gemp, pmi", "high": "feb", "quarterly": "gy", "low": "data",
                                 "name": "dfm"}),
    ("code", "nc_dfm = dfm.nowcast('gy')"),
    ("cmd", "FitMixedFrequencyBVAR", {"monthly": "gr, pmi", "quarterly": "gy", "high": "feb", "low": "data",
                                      "draws": 300, "burn": 200, "name": "mfbvar"}),
    ("code", "nc_mf = mfbvar.nowcast(data, feb)"),
]
ITEMS["vintages"] = [
    ("code", '''
import numpy as np, pandas as pd
from pymetrix import VintageTable, Dataset, Equation, backtest
_q = pd.period_range("2005Q1", "2020Q4", freq="Q", name="time")
_r = np.random.default_rng(3)
_y = np.cumsum(_r.normal(0.5, 1, len(_q)))
_rows = []
for _k, _v in enumerate(pd.period_range("2016Q1", "2020Q4", freq="Q")):
    _n = list(_q).index(_v) - 1
    for _j in range(_n + 1):
        _rows.append({"vintage": _v.end_time.normalize().strftime("%Y-%m-%d"), "time": str(_q[_j]),
                      "y": float(_y[_j] + 0.1 * (_n - _j < 4) * (_k % 3))})
long = pd.DataFrame(_rows)
'''),
    ("code", "data = Dataset.from_frame(pd.DataFrame({'y': _y}, index=_q))\n"
             "ar = Equation('y ~ y[-1]').fit(data, span=(None, '2015Q4'))\n"
             "bt_latest = backtest(ar, data, origins=('2016Q1', '2019Q4'), horizon=2)"),
]

# -- disaggregation, index numbers, contributions, policy rules ---------------------------------------------------------
ITEMS["disaggregation"] = [
    EX,
    ("cmd", "ConvertFrequency", {"data": "data", "freq": "Y", "how": "sum", "name": "annual"}),
    ("cmd", "Disaggregate", {"formula": "y ~ c + i", "low": "annual", "high": "data", "method": "chow-lin",
                             "add_to_high": False, "name": "chowlin"}),
    ("cmd", "Disaggregate", {"formula": "y ~ c", "low": "annual", "high": "data", "method": "denton",
                             "add_to_high": False, "name": "denton"}),
    ("cmd", "Disaggregate", {"formula": "y ~ c", "low": "annual", "high": "data", "method": "fernandez",
                             "add_to_high": False, "name": "fernandez"}),
]
ITEMS["index_numbers"] = [
    ("code", '''
import numpy as np, pandas as pd
from pymetrix import Dataset
_idx = pd.period_range("2015Q1", periods=32, freq="Q", name="time")
_r = np.random.default_rng(11)
_p = np.exp(np.cumsum(_r.normal(0.01, 0.01, (32, 3)), axis=0))
_qn = np.exp(np.cumsum(_r.normal(0.005, 0.02, (32, 3)), axis=0)) * [50, 30, 20]
prices = Dataset.from_frame(pd.DataFrame({"p1": _p[:, 0], "p2": _p[:, 1], "p3": _p[:, 2], "q1": _qn[:, 0],
                                          "q2": _qn[:, 1], "q3": _qn[:, 2], "v1": _p[:, 0] * _qn[:, 0],
                                          "v2": _p[:, 1] * _qn[:, 1], "v3": _p[:, 2] * _qn[:, 2]}, index=_idx))
'''),
    ("cmd", "IndexNumbers", {"series_name": "fisher", "operation": "index", "data": "prices", "prices": "p1, p2, p3",
                             "quantities": "q1, q2, q3", "formula": "fisher"}),
    ("cmd", "IndexNumbers", {"series_name": "laspeyres", "operation": "index", "data": "prices", "prices": "p1, p2, p3",
                             "quantities": "q1, q2, q3", "formula": "laspeyres", "chained": True}),
    ("cmd", "IndexNumbers", {"series_name": "p1_reb", "operation": "rebase", "data": "prices", "series": "p1",
                             "base": "2018"}),
    ("code", "from pymetrix import contributions_to_growth\n"
             "_f = prices.frame\n"
             "contrib = contributions_to_growth(_f[['v1', 'v2', 'v3']], _f[['p1', 'p2', 'p3']], method='laspeyres')\n"
             "contrib_yoy = contributions_to_growth(_f[['v1', 'v2', 'v3']], _f[['p1', 'p2', 'p3']], method='laspeyres',\n"
             "                                      change='year')\n"
             "_fg = _f.drop(pd.Period('2019Q2', 'Q'))  # a quarter missing from the data\n"
             "contrib_gap = contributions_to_growth(_fg[['v1', 'v2', 'v3']], _fg[['p1', 'p2', 'p3']], method='laspeyres')\n"
             "contrib_gap_yoy = contributions_to_growth(_fg[['v1', 'v2', 'v3']], _fg[['p1', 'p2', 'p3']],\n"
             "                                          method='laspeyres', change='year')"),
]
ITEMS["policy_rules"] = [
    ("code", '''
import numpy as np, pandas as pd
from pymetrix import Dataset
_idx = pd.period_range("2015Q1", "2024Q4", freq="Q", name="time")
_r = np.random.default_rng(5)
_f = pd.DataFrame({"rate": np.round(2 + np.cumsum(_r.normal(0, .3, len(_idx))), 2),
                   "infl": np.round(2 + _r.normal(0, 1, len(_idx)), 2),
                   "gap": np.round(_r.normal(0, 1.5, len(_idx)), 2)}, index=_idx)
rates = Dataset.from_frame(_f)
rates_gap = Dataset.from_frame(_f.drop(pd.Period("2024Q2", "Q")))
'''),
    ("cmd", "PolicyRuleBenchmarks", {"rate": "rate", "inflation": "infl", "data": "rates", "gap": "gap", "name": "rules"}),
    ("cmd", "PolicyRuleBenchmarks", {"rate": "rate", "inflation": "infl", "data": "rates_gap", "gap": "gap",
                                     "name": "rules_gap"}),
]

# -- a Dynare model with predetermined variables, beside the page's ----------------------------------------------------
ITEMS["dynare_predetermined"] = [
    ("code", '''
from pathlib import Path
Path("pre.mod").write_text("""var y k;
varexo e;
predetermined_variables k;
model;
k(+1) = 0.7*k + e;
y = k;
end;
shocks;
var e; stderr 1;
end;
""")
'''),
    ("cmd", "ImportDynare", {"path": "pre.mod", "name": "pre"}),
    ("cmd", "SolveRationalExpectations", {"equations": "pre", "name": "pre_sol"}),
]

# -- finance plugin ------------------------------------------------------------------------------------------------------
ITEMS["finance"] = [
    ("code", '''
import numpy as np, pandas as pd
from pymetrix import Dataset
_d = pd.period_range("2020-01-01", periods=800, freq="D", name="time")
_r = np.random.default_rng(9)
prices = Dataset.from_frame(pd.DataFrame({"a": 100 * np.exp(np.cumsum(_r.standard_t(5, 800) * 0.01)),
                                          "b": 50 * np.exp(np.cumsum(_r.standard_t(5, 800) * 0.015))}, index=_d))
'''),
    ("cmd", "Returns", {"prices": "a, b", "data": "prices"}),
    ("cmd", "ValueAtRisk", {"series": "a_ret", "data": "prices", "window": 250, "name": "var_hist"}),
    ("cmd", "ValueAtRisk", {"series": "a_ret", "data": "prices", "window": 250, "method": "garch", "refit": 100,
                            "name": "var_garch"}),
]


# -- the numbers of an object ------------------------------------------------------------------------------------------

LIMIT = 4000  # numbers kept per object


def _num(v: Any) -> float | None:
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    return None


def _frame_numbers(frame: Any, prefix: str, out: dict) -> None:
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    if not isinstance(frame, pd.DataFrame):
        return
    num = frame.select_dtypes(include=[np.number, "bool"])
    for col in num.columns:
        vals = num[col].to_numpy()
        for idx, v in zip(num.index, vals):
            if len(out) >= LIMIT:
                return
            out[f"{prefix}[{idx}|{col}]"] = float(v)


def _dict_numbers(d: Any, prefix: str, out: dict, depth: int = 0) -> None:
    if depth > 3 or not isinstance(d, dict):
        return
    for k, v in d.items():
        n = _num(v)
        if n is not None:
            out[f"{prefix}.{k}"] = n
        elif isinstance(v, dict):
            _dict_numbers(v, f"{prefix}.{k}", out, depth + 1)
        elif isinstance(v, (list, tuple)) and v and all(_num(x) is not None for x in v) and len(v) < 200:
            for i, x in enumerate(v):
                out[f"{prefix}.{k}[{i}]"] = _num(x)


def numbers(obj: Any) -> tuple[dict[str, float], list[str]]:
    """The numbers of a result, by name; and what could not be read (errors)."""
    out: dict[str, float] = {}
    errors: list[str] = []
    n = _num(obj)
    if n is not None:
        return {"value": n}, errors
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        _frame_numbers(obj, "frame", out)
        return out, errors
    if isinstance(obj, dict):
        _dict_numbers(obj, "dict", out)
        return out, errors
    if isinstance(obj, np.ndarray) and obj.dtype.kind in "fiub":
        for i, v in enumerate(obj.ravel()[:LIMIT]):
            out[f"array[{i}]"] = float(v)
        return out, errors
    # a Dataset, or a subclass (0.1.0a25's forecasts are a Dataset subclass, Forecast)
    if any(c.__name__ == "Dataset" for c in type(obj).__mro__):
        try:
            _frame_numbers(obj.frame, "data", out)
        except Exception as e:  # noqa: BLE001
            errors.append(f"frame: {e!r}")
        if type(obj).__name__ == "Dataset":
            return out, errors
        # a subclass (a solution or forecast that became a Dataset): its other numbers too, as for any result
    for attr in ("statistic", "p_value"):
        try:
            v = getattr(obj, attr, None)
            if _num(v) is not None:
                out[attr] = float(v)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{attr}: {e!r}")
    try:
        cv = getattr(obj, "critical_values", None)
        if isinstance(cv, dict):
            _dict_numbers(cv, "critical", out)
        det = getattr(obj, "details", None)
        if isinstance(det, dict):
            _dict_numbers(det, "details", out)
    except Exception as e:  # noqa: BLE001
        errors.append(f"details: {e!r}")
    try:
        p = getattr(obj, "params", None)
        if p is not None and hasattr(p, "values") and hasattr(p, "names"):
            vals = np.asarray(p.values, float).ravel()
            names = list(p.names)
            for k, v in zip(names, vals):
                out[f"params[{k}]"] = float(v)
            try:
                se = np.asarray(p.se, float).ravel()
                for k, v in zip(names, se):
                    out[f"se[{k}]"] = float(v)
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        errors.append(f"params: {e!r}")
    try:
        st = getattr(obj, "stats", None)
        if isinstance(st, dict):
            _dict_numbers(st, "stats", out)
    except Exception as e:  # noqa: BLE001
        errors.append(f"stats: {e!r}")
    if hasattr(obj, "to_frame"):
        try:
            _frame_numbers(obj.to_frame(), "frame", out)
        except Exception as e:  # noqa: BLE001
            errors.append(f"to_frame: {type(e).__name__}: {str(e)[:200]}")
    return out, errors


def session_numbers(objects: dict) -> tuple[dict[str, dict[str, float]], dict[str, list[str]]]:
    nums, errs = {}, {}
    for key, obj in objects.items():
        if key.startswith("_") or callable(obj) and not hasattr(obj, "to_frame") and not hasattr(obj, "params"):
            continue
        if type(obj).__module__ in ("builtins",) and not isinstance(obj, (int, float, dict)):
            continue
        if type(obj).__name__ in ("module", "type", "function", "Path", "PosixPath"):
            continue
        n, e = numbers(obj)
        if n:
            nums[key] = n
        if e:
            errs[key] = e
    return nums, errs


def close(a: float, b: float, rtol: float = 1e-10, atol: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is b
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= atol + rtol * abs(b)
