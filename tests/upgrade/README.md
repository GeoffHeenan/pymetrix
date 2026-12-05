# Upgrade check: 0.1.0a24 to the 0.1.0a25 candidate

What a user made with the published pymetrix 0.1.0a24 (projects, the scripts the app writes, results) must open and run
in 0.1.0a25 with the same numbers, except where CHANGELOG.md's "Unreleased" → "Changed results" says a number changes,
and each such entry's before and after figures must reproduce.

Checked on 5 December 2026 against `main` at 732337a (core version string still `0.1.0a24`, the release commit not yet
made). Not part of the pytest run (`conftest.py` here ignores the folder): it needs two environments.

## Files

| File | Runs in | What it does |
|---|---|---|
| `corpus.py` | both | The corpus (36 items: 18 How do I pages' recorded steps, as 0.1.0a24's `howto.steps.STEPS` writes them, and 18 workflows of dialog commands and Immediate-window code), the number extractor and the comparison rule. `which_pymetrix()` tells A from B (the candidate still says 0.1.0a24) and refuses a pymetrix imported from a checkout. |
| `build_corpus.py` | A | Runs each item in a `Session`, saves `<item>.pymx` (project), `<item>.py` (`Session.script()`), `<item>.json` (the steps as run, every result's numbers, the script's numbers in A, warnings, steps that failed in A). |
| `check_upgrade.py` | B | For each item: **open** the project (`load_project(trust=True)`), **open_fresh** (the same with saved results of slow steps ignored, as after the version bump), **script** (0.1.0a24's script in a fresh namespace), **recompute** (the same steps in a new session), **rescript** (the script the candidate writes for that session). Compares with A at rtol 1e-10, atol 1e-12; retries A's failed steps; lists new warnings. |
| `summarize.py` | any | Every difference, grouped by item, stage and result. |
| `changelog_repro.py` | A, B | The fixtures of the "Changed results" entries with figures; `--compare` prints the table below. |

## Reproduce

```sh
# scratch folder outside the checkout; R is the checkout
uv venv -p 3.13 envA && VIRTUAL_ENV=envA uv pip install "pymetrix[excel,qt,panel,arch]==0.1.0a24" \
    pymetrix-finance pymetrix-seasonal pymetrix-eviews pymetrix-labbook pymetrix-guide
VIRTUAL_ENV=envA uv pip freeze | grep -vi '^pymetrix' > constraints.txt     # B gets the same third-party versions
uv venv -p 3.13 envB && VIRTUAL_ENV=envB uv pip install -c constraints.txt "$R[excel,qt]" linearmodels arch \
    $R/packages/pymetrix-finance $R/packages/pymetrix-seasonal $R/packages/pymetrix-eviews \
    $R/packages/pymetrix-labbook $R/packages/pymetrix-guide $R/packages/pymetrix-fiscal
export QT_QPA_PLATFORM=offscreen
envA/bin/python -I $R/tests/upgrade/build_corpus.py corpusA            # about 2 minutes
envB/bin/python -I $R/tests/upgrade/check_upgrade.py corpusA checkB    # about 5 minutes
python3 -I $R/tests/upgrade/summarize.py checkB/results.json > summary.txt
envA/bin/python -I $R/tests/upgrade/changelog_repro.py repro_a24.json
envB/bin/python -I $R/tests/upgrade/changelog_repro.py repro_a25.json
python3 -I $R/tests/upgrade/changelog_repro.py --compare repro_a24.json repro_a25.json
```

Both environments had identical third-party packages (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0,
linearmodels 7.1, PySide6 6.12.1; `uv pip freeze` diff empty). `pymetrix-fiscal` is not on PyPI, so it has no
0.1.0a24 baseline.

## Result

36 projects, 36 scripts. Numbers compared: 84,351 per stage for open, open_fresh, recompute and rescript, 72,669 for
0.1.0a24's scripts (two of them fail in both versions, below): 410,073 comparisons in all. **Every project opened**
(no failed step on opening), **every candidate-written script ran**, no new warning or deprecation, and **every
numeric difference is explained by a "Changed results" entry**. The open, open_fresh and script stages agree with
each other everywhere; recompute differs from them only where the old dialog setting `hac_lags=0` is migrated on
opening (expected, below).

Items whose numbers are all unchanged (rtol 1e-10): 16 of the 18 How do I pages (all but nowcast-gdp), VAR with
bootstrap IRFs, BVAR (Minnesota, 500 draws), VECM and their forecasts; ARMA/ARIMA, ETS, Theta, unobserved components,
ADF, Phillips-Perron, KPSS with automatic and explicit non-zero lags; OLS with classic, White, HC3 and HAC (explicit
lags, with and without the small-sample correction), spans, AR(1) errors, GARCH, rolling HAC; IV; GMM (default,
HAC, iterated) on a sample without gaps; pooled, clustered (one-way), random-effects and first-difference panels, panel
VAR; DiD with and without controls, Callaway-Sant'Anna, Bacon decomposition; equation and VAR backtests on
consecutive targets with Diebold-Mariano at horizons 1 and 3, fan chart from a backtest; bridge equation, its
nowcast and nowcast backtest; MF-BVAR; vintage backtests; Chow-Lin, Denton, Fernández; Fisher, chained Laspeyres and
rebased indices, contributions without gaps; policy rules without gaps; the finance plugin's returns and historical
and GARCH VaR.

### Findings

| Priority | What | A (0.1.0a24) | B (candidate) | Tolerance | Explained by |
|---|---|---|---|---|---|
| Medium | Opening a 0.1.0a24 project restores its pickled results of slow steps, because the cache check is only `manifest["cache"]["package_version"] == __version__` and the candidate still says 0.1.0a24. A slow step's 0.1.0a24 result then sits beside recomputed inputs: a TrackNowcast result (cached) on a DynamicFactor (never cached, `needs_backend`) that 0.1.0a25 re-estimates. Reproducer below. Goes away once the release commit sets 0.1.0a25; any build between releases that keeps the version string (editable installs, CI wheels of `main`) has the same problem with projects saved by the last release. | tracking 4.2365 (2025Q1, first day) | opened with `trust=True`: 4.2365 (0.1.0a24's); `trust=False` or recomputed: 4.3497 | exact | unexplained (release-process issue, not a numerical change) |
| Low | 0.1.0a24's own scripts fail (in A as in B) when a result is named like the function that made it, and when a plugin function is called: `did = did(panel, 'y', 'd')` then `did(...)` → `TypeError: 'DiD' object is not callable`; `prices = returns(prices, ['a', 'b'])` → `NameError: name 'returns' is not defined`. The candidate writes `pymetrix.did(...)` and `from pymetrix_finance import returns` and its scripts run; scripts exported by 0.1.0a24 must be exported again. | script fails | 0.1.0a24's script still fails; candidate's script runs, same numbers | - | "Fixed": "A result named like a pymetrix function no longer breaks the script", "Scripts import every function they call" (not a changed result) |
| Low | The DFM-loadings entry's "before" figures are not 0.1.0a24's: log likelihood -1547.262 and nowcast 7.5356 (and "5.1297 (EM on the trimmed data)" in the lag-history entry) are EM from the stationary start (`refine=False` in the candidate gives -1547.262, 7.53562, 5.12967), the state after the processor fix in this same release. 0.1.0a24 gives -1541.008, 7.53576 and 5.15194 here. The loadings' before figures are right (they are the principal-components start either way). | -1541.008 / 7.5358 / 5.1519 | -1534.894 / 7.1303 / 4.7718 (as claimed) | 5e-4 | inaccurate "before" in "The dynamic factor model's loadings are estimated" |
| Low | Same for the weighted, gapped serial-correlation figures: "1.221939 is 1.110043, 13.6434 is 16.2845, 3.0100 is 5.2285" have as "before" the calendar-paired statistics of the unweighted residuals (an intermediate state: 1.2219390 computed by hand), not 0.1.0a24's row-order ones. | DW 1.233258, LB(3) 16.5520, ARCH(2) 3.4719 | 1.110043, 16.2845, 5.2285 (as claimed) | 5e-7 | inaccurate "before" in "Serial-correlation statistics of a weighted fit" |
| Low | The MF-BVAR's "moves from 0.0904 to 0.0439" is from data trimmed at January 2010; a 0.1.0a24 user with `with_sample(start="2010-01")` got 0.3477 (0.1.0a24 ignored the sample, the subject of another entry). Worth saying, as the DFM's figure says "EM on the trimmed data". | 0.0904 trimmed; 0.3477 with the sample | 0.0439 | 5e-5 | imprecise "before" in "The dynamic factor model and the mixed-frequency BVAR keep the months before ..." |
| Low | Two-step and iterated GMM with HAC weighting on a gapped sample change their **coefficients** and J, not only standard errors; the entry speaks only of covariances. Corpus `gmm_systems/gmm_gap` (`GMM(instruments=['z','z[-1]'], cov='hac', hac_lags=2)`, two omitted quarters and a blank). | const 0.718771, x 0.693028, J 0.129815 | 0.731682, 0.688911, 0.090443 | 1e-10 | "HAC lags in calendar periods" (incomplete: say point estimates of efficient GMM move too) |
| Info | Forecasts are now a `Dataset` subclass (`pymetrix._lineage.Forecast`): `isinstance(fc, Dataset)` holds, `type(fc) is Dataset` no longer does. Numbers unchanged. | `Dataset` | `Forecast(Dataset)` | - | not in the changelog; harmless unless code tests the exact type |
| Info | A dialog step `FitEquation(cov="hac", hac_lags=0)` opened from a 0.1.0a24 project keeps 0.1.0a24's automatic lag (schema 2 opens 0 as empty: same numbers), and 0.1.0a24's script (`OLS(cov='hac')`) too; only a command built directly with `hac_lags=0` in 0.1.0a25 gives zero lags. | se dlog(y) 0.031353, 3 lags | open/script: same; direct command: 0.027922, 0 lags | 1e-10 | "`hac_lags=0` means zero lags everywhere" (verified) |
| Info | `RuntimeWarning: invalid value encountered in log` in `ols_covariances` (A and B alike, not new). | - | - | - | pre-existing |

Reproducer for the Medium finding (run the first part with 0.1.0a24, the second with the candidate):

```python
# 0.1.0a24
from pymetrix.commands import COMMANDS, Session, project
C = {i.cls.__name__: i.cls for i in COMMANDS.values()}
s = Session()
s.run(C["LoadExample"](dataset="sample_macro", name="data"))
s.run(C["LoadExample"](dataset="sample_monthly", name="monthly"))
s.run(C["DeriveSeries"](data="data", series="gy", formula="400*dlog(y)"))
s.run(C["DeriveSeries"](data="monthly", series="gr", formula="1200*dlog(retail)"))
s.run(C["FitDynamicFactor"](monthly="gr, pmi", high="monthly", quarterly="gy", low="data", name="dfm"))
s.run(C["TrackNowcast"](model="dfm", variable="gy", quarter="2025Q1", low="data", high="monthly", before=90, name="flow"))
project.EXPENSIVE = 0.0          # stands for a step slower than 2 s, which is what a real project caches
project.save_project(s, "dfm_cached.pymx")
# candidate (still 0.1.0a24 in pymetrix._version)
from pymetrix.commands import project
a = project.load_project("dfm_cached.pymx", trust=True).objects["flow"].to_frame()["nowcast"].iloc[0]   # 4.2365: 0.1.0a24's
b = project.load_project("dfm_cached.pymx", trust=False).objects["flow"].to_frame()["nowcast"].iloc[0]  # 4.3497: recomputed
```

In the corpus run this happened once (the nowcast-gdp page's TrackNowcast took over 2 s in A on the first build), so
the `open` stage showed 0.1.0a24's tracking next to the candidate's DFM; `open_fresh` was right.

### Expected differences (each explained)

Stage `open` (identical in open_fresh, script, recompute, rescript unless noted). "n" is how many numbers of that result
differ.

| Item / result | n | First difference: A → B | Explained by |
|---|---|---|---|
| univariate / `kpss_0` (KPSS, `lags=0`) | 2 | statistic 1.749970 → 9.843242; lags used 5 → 0 | KPSS takes `lags=0` as zero lags |
| ols_covariances / `wls`, `wls_hac` | 5 each | loglike 248.3230 → 433.9116 (AIC, BIC, HQ); DW 2.907243 → 2.883230 | weighted Gaussian likelihood; serial-correlation statistics of a weighted fit |
| ols_covariances / `fc_wls` (weighted forecast) | 24 | se 2023Q1 0.0199025 → 0.0024600 (and bands) | WLS forecast uncertainty in the target's units |
| ols_covariances / `where` (`where="g > 30"`) | 1 | DW 2.5962002 → 2.5961381 | Durbin-Watson counts calendar periods (rows left out by `where`) |
| ols_covariances / `hac_auto` (recompute, rescript only) | 7 | se dlog(y) 0.0313526 → 0.0279219; hac_lags 3 → 0 | `hac_lags=0` means zero lags (direct command; opened project unchanged) |
| gapped_equations / `gap_hac` (HAC 3 lags, gaps) | 5 | se x 0.1435061 → 0.1446584; DW | HAC lags in calendar periods; Durbin-Watson |
| gapped_equations / `gap_hac_auto` (dialog 0 = automatic) | 6 | hac_lags 3 → 4; se x 0.1435061 → 0.1423480 | HAC lags in calendar periods ("the automatic lag is the rule applied to the calendar periods the sample spans") |
| gapped_equations / `gap_ols`, `gap_dyn`, `dw` | 1, 1, 3 | DW 1.194879 → 1.118352; 2.000423 → 1.483473 | Durbin-Watson counts calendar periods |
| gapped_equations / `gap_bg` (Breusch-Godfrey, 2 lags) | 4 | 16.86900 → 15.40850 | Durbin-Watson and the serial-correlation tests |
| gapped_equations / `gap_wls`, `full_wls`, `ll` | 5, 5, 2 | loglike -164.29722 → -162.80235; DW 1.189997 → 0.935696 | weighted likelihood; weighted serial correlation |
| gapped_equations / `fc_wls` | 36 | se 2010Q1 1.298079 → 2.654053 | WLS forecast uncertainty |
| gmm_systems / `gmm_gap` | 11 | coefficients, se, J (see Findings) | HAC lags in calendar periods (GMM) |
| backtests_gapped / `ar_where`, `ar_wls` | 1, 5 | DW 1.494118 → 0.939158; loglike -324.126 → -140.060 | Durbin-Watson; weighted likelihood |
| backtests_gapped / `bt_where`, `bt_wls` | 9, 9 | RMSE h=1 0.903913 → 1.077899; 0.903913 → 0.888336 | forecast backtests re-estimate the fit's own specification |
| backtests_gapped / `dm_gap` (`diebold_mariano` on period-indexed errors with gaps) | 2 | statistic -0.524979 → -0.482951 | Diebold-Mariano counts lags in calendar periods (the array form `dm_arr` unchanged) |
| index_numbers / `contrib_gap`, `contrib_gap_yoy` | 4, 16 | 2019Q3 0.396961 → blank | contributions to growth across a calendar gap |
| policy_rules / `rules_gap` | 6 | 2024Q3 inertial -0.26675 → blank; 2024Q4 first difference -0.92 → -0.65 (year-ago slack by date) | policy rules across a calendar gap |
| nowcast_bridge_sample / `bridge_s`, `nc_bridge_s` | 16, 1 missing | const -61.2328 → -57.1397; the 2025Q1 nowcast is now of 2023Q1 | bridge equations use the quarterly data's active sample; a historical nowcast is of the quarter after the sample |
| nowcast_dfm_mfbvar / `dfm`, `nc_dfm` | 7, 1 | loglike -1541.008 → -1534.894; 2025Q1 7.535757 → 7.130307 | the DFM's loadings are estimated |
| howto_nowcast-gdp / `dfm`, `april`, `news`, `flow` | 12, 12, 16, 37 | loglike -1501.280 → -1480.973; tracking 5.346094 → 5.504105 | the DFM's loadings are estimated |

Steps that failed in 0.1.0a24 and run in the candidate: Breusch-Godfrey on a weighted fit (serial-correlation
statistics of a weighted fit), and solving the `predetermined_variables` Dynare model (Dynare models with
`predetermined_variables`).

### Changelog entries with figures

`changelog_repro.py` builds each entry's fixture (from the tests changed by the commit that added it) and compares
with the figures the entry states (tolerance from their rounding): 81 figures of 25 entries, 155 before or after
values claimed, 126 reproduce. The ones that do not:

- **The fixture is not in the repository** (the figures come from a QA report's or sweep's own data; the repository's
  test of the same behaviour uses other data). The behaviour reproduces, the figures cannot be checked:
  KPSS (lag counts 6 and 5 → 0 reproduce; the repository fixture's statistics are 1.578 → 10.311 and 0.1827 → 0.7764,
  and on it the trend case's p-value is 0.022 in 0.1.0a24, so the "changed the 5% conclusion" remark does not hold
  there); WLS forecast standard error and weighted likelihood (on `tests/test_sweep_numerical.py`'s frame, ×100
  weights multiply 0.1.0a24's shock se by 10 and move its AIC from 400.79 to 953.41; in the candidate both are
  invariant: reproduces); HAC 0.1447297 → 0.1475746; the nowcast backtest's AR benchmark 5.3851 → 0.7465.
- **Stochastic simulation's sd** 1.0235 / 10.2354 → 1.2088: with 4,000 draws and seed 17, the covariance figures of the
  same entry (0.4884 / 4.8840 → 0.6879) reproduce exactly, the sd ones do not (1.0209 / 10.2089 → 1.2057; s = 1.0181
  and the analytic 1.2024 agree). Probably another seed; harmless.
- **Before figures of an intermediate state** (Findings above): DFM log likelihood -1547.262, nowcast 7.5356, 5.1297;
  weighted gapped Durbin-Watson 1.221939, Ljung-Box 13.6434, ARCH 3.0100.

| Entry | Figure | Claimed before | A (0.1.0a24) | before reproduces | Claimed after | B (candidate) | after reproduces |
|---|---|---|---|---|---|---|---|
| KPSS takes lags=0 as zero lags | c: statistic | 1.56 | 1.57781831 | NO | 10.112 | 10.31080565 | NO |
| KPSS takes lags=0 as zero lags | c: lags used | 6 | 6 | yes | 0 | 0 | yes |
| KPSS takes lags=0 as zero lags | ct: statistic | 0.0791 | 0.1827275121 | NO | 0.3077 | 0.7764207111 | NO |
| KPSS takes lags=0 as zero lags | ct: p | 0.1 | 0.02247718296 | NO | 0.01 | 0.01 | yes |
| KPSS takes lags=0 as zero lags | ct: lags used | 5 | 5 | yes | 0 | 0 | yes |
| The dynamic factor model's loadings are estimated | loglike | -1547.262 | -1541.008148 | NO | -1534.894 | -1534.894092 | yes |
| The dynamic factor model's loadings are estimated | loading gr | -0.4274 | -0.4274166634 | yes | -0.3532 | -0.3532023955 | yes |
| The dynamic factor model's loadings are estimated | loading gip | -0.4787 | -0.4787138721 | yes | -0.3975 | -0.3975131035 | yes |
| The dynamic factor model's loadings are estimated | loading gemp | -0.5165 | -0.5165403906 | yes | -0.5079 | -0.5078790813 | yes |
| The dynamic factor model's loadings are estimated | loading pmi | -0.5703 | -0.5702909213 | yes | -0.6911 | -0.6910526372 | yes |
| The dynamic factor model's loadings are estimated | loading gy | -0.0696 | -0.06958686664 | yes | -0.0692 | -0.06923701571 | yes |
| The dynamic factor model's loadings are estimated | nowcast 2025Q1 | 7.5356 | 7.535757398 | NO | 7.1303 | 7.130306864 | yes |
| DFM and MF-BVAR keep the months before the sample start | MF-BVAR nowcast 2025Q1 | 0.0904 | 0.3477108823 | NO | 0.0439 | 0.04389292317 | yes |
| DFM and MF-BVAR keep the months before the sample start | DFM nowcast 2025Q1 | 5.1297 | 5.464600905 | NO | 4.7633 | 4.763312903 | yes |
| DFM and MF-BVAR keep the months before the sample start | DFM nowcast 2025Q1, data trimmed | 5.1297 | 5.151941016 | NO | 4.7718 | 4.7718332 | yes |
| DFM and MF-BVAR keep the months before the sample start | MF-BVAR nowcast 2025Q1, data trimmed | 0.0904 | 0.0903724125 | yes | 0.0904 | 0.0903724125 | yes |
| Diebold-Mariano ... count lags in calendar periods | HLN statistic | 8.758536 | 8.758535947 | yes | 6.708254 | 6.708254064 | yes |
| Diebold-Mariano ... count lags in calendar periods | observations | None | 15 | - | 15 | 15 | yes |
| A loss differential with no variance | 4 vs 1 statistic | 0 | 0 | yes | inf | inf | yes |
| A loss differential with no variance | 4 vs 1 p | 1 | 1 | yes | 0 | 0 | yes |
| A loss differential with no variance | identical p | None | 1 | - | 1 | 1 | yes |
| A row with a missing cluster label is dropped | slope | 1.361278095 | 1.361278095 | yes | 1.362217767 | 1.362217767 | yes |
| A row with a missing cluster label is dropped | clustered se | 0.1154371359 | 0.1154371359 | yes | 0.1184593664 | 0.1184593664 | yes |
| A row with a missing cluster label is dropped | nobs | 280 | 280 | yes | 277 | 277 | yes |
| Two-step Arellano-Bond Hansen's J | hansen_j | 0.615227 | 0.6152273547 | yes | 0.621526 | 0.6215264322 | yes |
| Two-step Arellano-Bond Hansen's J | hansen_j p | 0.432826 | 0.43282638 | yes | 0.430481 | 0.4304806193 | yes |
| Forecast backtests re-estimate the fit's own specification | where: backtest | 2.4857 | 2.485697086 | yes | -0.1733 | -0.1732642667 | yes |
| Forecast backtests re-estimate the fit's own specification | where: direct | -0.1733 | -0.1732642667 | yes | -0.1733 | -0.1732642667 | yes |
| Forecast backtests re-estimate the fit's own specification | weights: backtest | 2.5617 | 2.561703128 | yes | -0.1231 | -0.1230713483 | yes |
| Forecast backtests re-estimate the fit's own specification | VAR: backtest | 2.3603 | 2.360277171 | yes | -1.0078 | -1.007775344 | yes |
| Forecast backtests re-estimate the fit's own specification | VAR: direct | -1.0078 | -1.007775344 | yes | -1.0078 | -1.007775344 | yes |
| Weekly and daily data: a month with a value held back | W-SAT January on 2025-02-05 | 8 | 8 | yes | blank | None | yes |
| Weekly and daily data: a month with a value held back | W-SAT January on 2025-02-10 | 1008 | 1008 | yes | 1008 | 1008 | yes |
| Weekly and daily data: a month with a value held back | D January on 2025-02-05 | 494 | 494 | yes | blank | None | yes |
| Weekly and daily data: a month with a value held back | D January on 2025-02-10 | 1494 | 1494 | yes | 1494 | 1494 | yes |
| The nowcast backtest's AR benchmark pairs dated lags | benchmark (2022Q3 omitted) | 5.3851 | 1.155634045 | NO | 0.7465 | 1.139642066 | NO |
| Growth at risk ... count calendar periods | blank: observations h=4 | 111 | 111 | yes | 111 | 111 | yes |
| Growth at risk ... count calendar periods | omitted: observations h=4 | 115 | 115 | yes | 111 | 111 | yes |
| Weighted least-squares forecast uncertainty | x1: first shock se | 1.1573853 | 1.257510819 | NO | 0.544032 | 1.158449813 | NO |
| Weighted least-squares forecast uncertainty | x100: first shock se | 11.5738534 | 12.57510819 | NO | 0.544032 | 1.158449813 | NO |
| The weighted Gaussian likelihood is in observation units | x1: loglike (full sample) | -155.8882481 | -197.3968884 | NO | -140.3722305 | -197.9902947 | NO |
| The weighted Gaussian likelihood is in observation units | x1: aic (full sample) | 317.7765 | 400.7937768 | NO | None | 401.9805893 | - |
| The weighted Gaussian likelihood is in observation units | x100: aic (full sample) | 778.2935 | 953.4141991 | NO | None | 401.9805893 | - |
| Dynamic forecasts with ARMA errors after an old gap | gap -12: first se | 1.56088973 | 1.560889727 | yes | 0.94563585 | 0.9456358549 | yes |
| HAC lags in calendar periods | lags 3, correction True: se x | 0.1447297 | 0.1428061517 | NO | 0.1475746 | 0.1430004219 | NO |
| Stochastic simulation of weighted equations | x1: simulated sd 2018Q1 (4000 draws, seed 17) | 1.0235 | 1.020893825 | NO | 1.2088 | 1.205689632 | NO |
| Stochastic simulation of weighted equations | x100: simulated sd 2018Q1 (4000 draws, seed 17) | 10.2354 | 10.20893825 | NO | 1.2088 | 1.205689632 | NO |
| Stochastic simulation of weighted equations | x1: covariance 2018Q1 | 0.4884 | 0.4884021191 | yes | 0.6879 | 0.6879382469 | yes |
| Stochastic simulation of weighted equations | x100: covariance 2018Q1 | 4.884 | 4.884021191 | yes | 0.6879 | 0.6879382469 | yes |
| The fit chart's band of a weighted fit | x1: 2 s | 2.0362 | 2.036176752 | yes | None | 2.036176752 | - |
| The fit chart's band of a weighted fit | x1: 2 s / sqrt(w 1990Q1) | None | 1.850186757 | - | 1.8502 | 1.850186757 | yes |
| The fit chart's band of a weighted fit | w1 1990Q1 | 1.2112 | 1.211155241 | yes | 1.2112 | 1.211155241 | yes |
| Durbin-Watson and the serial-correlation tests count calendar periods | durbin_watson | 1.054113 | 1.054113215 | yes | 1.033909 | 1.033908711 | yes |
| Durbin-Watson and the serial-correlation tests count calendar periods | BG lags 2 | 22.7263 | 22.72626174 | yes | 19.575 | 19.57496933 | yes |
| Durbin-Watson and the serial-correlation tests count calendar periods | BG lags 2 presample drop | 22.2366 | 22.23656964 | yes | 19.3082 | 19.30818137 | yes |
| Durbin-Watson and the serial-correlation tests count calendar periods | Ljung-Box lags 3 | 24.8639 | 24.86394702 | yes | 20.2409 | 20.24092977 | yes |
| Durbin-Watson and the serial-correlation tests count calendar periods | ARCH lags 2 | 10.1219 | 10.12186691 | yes | 5.775 | 5.774978544 | yes |
| Serial-correlation statistics of a weighted fit | full: durbin_watson | 1.172573 | 1.172572928 | yes | 1.032882 | 1.032881961 | yes |
| Serial-correlation statistics of a weighted fit | full: Ljung-Box lags 3 | 21.553 | 21.55296612 | yes | 31.6614 | 31.6614201 | yes |
| Serial-correlation statistics of a weighted fit | full: ARCH lags 2 | 4.5176 | 4.517620417 | yes | 13.8506 | 13.85055123 | yes |
| Serial-correlation statistics of a weighted fit | full: BG lags 2 | refused | ERROR NotImplementedError: breusch_godfrey for weighted fits | yes | 23.1653 | 23.16531752 | yes |
| Serial-correlation statistics of a weighted fit | gapped: durbin_watson | 1.221939 | 1.233258288 | NO | 1.110043 | 1.110042633 | yes |
| Serial-correlation statistics of a weighted fit | gapped: Ljung-Box lags 3 | 13.6434 | 16.55199456 | NO | 16.2845 | 16.28452566 | yes |
| Serial-correlation statistics of a weighted fit | gapped: ARCH lags 2 | 3.01 | 3.471852096 | NO | 5.2285 | 5.228488871 | yes |
| Serial-correlation statistics of a weighted fit | gapped: BG lags 2 | refused | ERROR NotImplementedError: breusch_godfrey for weighted fits | yes | 14.5646 | 14.56464412 | yes |
| A row with weight 0 is left out of the sample | slope se | 0.0754212 | 0.07542115095 | yes | 0.0774327 | 0.07743273461 | yes |
| A row with weight 0 is left out of the sample | nobs | 80 | 80 | yes | 76 | 76 | yes |
| A row with weight 0 is left out of the sample | df_resid | 78 | 78 | yes | 74 | 74 | yes |
| A row with weight 0 is left out of the sample | HC1 se | 0.0753424 | 0.07534241222 | yes | 0.0753933 | 0.07539330207 | yes |
| A row with weight 0 is left out of the sample | se_regression | blank | None | yes | 0.9489817 | 0.9489816579 | yes |
| A row with weight 0 is left out of the sample | loglike | blank | None | yes | -100.399968 | -100.3999682 | yes |
| toolkit.covariance takes time= | rows: slope se | 0.1095642 | 0.1095642408 | yes | 0.1095642 | 0.1095642408 | yes |
| toolkit.covariance takes time= | time=: slope se | refused | ERROR TypeError: covariance() got an unexpected keyword argument 'time' | yes | 0.1083251 | 0.1083251376 | yes |
| toolkit.covariance takes time= | OLS(cov='hac', hac_lags=3): slope se | None | 0.1095642408 | - | 0.1083251 | 0.1083251376 | yes |
| Two-way cluster covariance no longer depends on the labels | slope variance | 0.00318651 | 0.003186512123 | yes | 0.00364748 | 0.003647476836 | yes |
| Dynare models with predetermined_variables | irf of y to e | refused (indeterminate) | ERROR ModelError: the solution is not unique: 1 stable roots for 0 predetermined variables (indeterminacy, Blanchard-Kahn). E.g. a Taylor rule that responds less than one for one to inflation | yes | [0.0, 1.0, 0.7, 0.49] | [-0.0, 1.0, 0.7, 0.49] | yes |
| Contributions to growth across a calendar gap | laspeyres: yoy total 2024Q4, 2024Q2 missing | 56.25 | 56.25 | yes | blank | None | yes |
| Contributions to growth across a calendar gap | laspeyres: yoy total 2024Q4, full | 25 | 25 | yes | 25 | 25 | yes |
| Contributions to growth across a calendar gap | fisher: yoy total 2024Q4, 2024Q2 missing | 56.25 | 56.25 | yes | blank | None | yes |
| Policy rules across a calendar gap | inertial 2024Q3, 2024Q2 missing | 1.45 | 1.45 | yes | blank | None | yes |
| Policy rules across a calendar gap | inertial 2024Q3, full | 3.15 | 3.15 | yes | 3.15 | 3.15 | yes |

Entries without figures, or not checked with figures:

| Entry | Outcome |
|---|---|
| Two-step Arellano-Bond and Blundell-Bond: the system GMM figure (0.946248 → 0.911159) | not checked (its 90 by 8 fixture is not in the tests; the difference GMM figure is, and reproduces) |
| `hac_lags=0` means zero lags everywhere | checked in the corpus: opened projects and 0.1.0a24 scripts keep the automatic lag; a direct `hac_lags=0` gives White (0 lags) |
| World Bank years without a value; SDMX units and multipliers | not checked (network connectors) |
| Bridge equations follow the indicators' active sample | not checked separately (the quarterly sample is, in `nowcast_bridge_sample`) |
| Univariate time-series models refuse an omitted period | not checked (the corpus has no univariate model on a gapped series) |
| Iterated GMM that stops at `max_iter` | not checked (the corpus's iterated GMM converges and is unchanged) |
| Staggered DiD refuses a period missing for every unit | not checked (the corpus's panel has every period) |
| The fiscal stance after a missing year | not checked: `pymetrix-fiscal` is not on PyPI, so there is no 0.1.0a24 baseline |
| DFMs no longer depend on the processor | not checked across processors; the DFM figures on this machine are above |
| The other mixed-frequency estimators use the active samples; temporal disaggregation uses the active samples | DFM/MF-BVAR checked through the lag-history figures; disaggregation only without a sample (unchanged) |
| A historical nowcast is of the quarter after the sample | checked: `nowcast_bridge_sample`'s nowcast is no longer of 2025Q1 |

## Not covered

Qt dialogs themselves (the corpus runs the dialogs' commands, as the app records them, not the widgets); connectors
(network); `pymetrix-fiscal` (no PyPI release); ML families with missing cluster labels and linearmodels'
`hac_lags=0` (the entry's first paragraph); univariate models, Markov switching and state-space models on gapped
series; temporal disaggregation and reconciliation with an active sample; weekly data in a nowcast backtest; MIDAS;
Excel workbooks and reports; the EViews, seasonal, labbook and guide plugins beyond the How do I pages that use them.
