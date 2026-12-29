# Speed report: where the time goes, and what to fix first

> **Status (29 December 2026).** A report only: nothing in the library was changed. The baseline is branch
> `perf/negbin-scores` (PR #65), which already stops the maximum-likelihood Newton polish at the log likelihood's
> rounding error. The measurement scripts are in `scripts/perf/`.

## How this was measured

- **Machine.** A 4-core Linux container (Intel Xeon, 2.3 GHz) with Python 3.13, NumPy 2.5.3, SciPy 1.18.1,
  pandas 3.0.5 and statsmodels 0.15.0. BLAS ran on one thread (`OMP_NUM_THREADS=1`), as on a busy CI runner. GitHub's
  macOS runners are about 1.5 to 2 times slower per test than this machine.
- **CI logs.** The `tests` workflow runs pytest with `-q` and no `--durations`, so its logs give only job totals.
  The full macOS job took 81 minutes for 12,152 tests (run 52319490485). Per-test times therefore come from local
  runs of chosen files with `--durations=80 -p no:xdist`: 129 estimator test files from `tests/`, the
  release-gate files, and the test folders of the finance, macro, mixedfreq and official-stats plugins. The whole
  suite was never run locally. The plugin folders were run on their own, so tests marked `slow` (nightly in CI)
  ran too; the tables say where a test is one of them.
- **Estimators.** `scripts/perf/time_estimators.py` times 35 estimators on synthetic data with fixed seeds: a
  cross-section of 5,000, a quarterly VAR(2) of 200 periods, a 200 × 20 panel, and the example nowcasting data. Its
  `--profile NAME` option writes a cProfile file. cProfile inflates totals 1.5 to 3 times, so shares are quoted
  from profiles and seconds from unprofiled runs.
- **Proposed fixes.** Each fix below marked "measured" was checked by a script in `scripts/perf/` that runs the
  library's code next to the rewrite on the same inputs:
  - `ffbs_check.py`;
  - `quantile_lp_check.py`;
  - `nowcast_pipeline_check.py`, which monkeypatches the two fixes for one run only.

## Estimator timings (seconds, one run after a warm-up)

| Model | Time | Model | Time |
|---|---|---|---|
| OLS, IV, GMM, logit, HAC OLS (n = 5,000 or T = 200) | < 0.01 | negative binomial (classic or white) | 0.20 |
| zero-inflated Poisson | 0.14 | ordered probit | 0.11 |
| multinomial logit (4 outcomes) | 0.70 | Tobit | 0.07 |
| Heckman two-step / ML | 0.01 / 0.29 | quantile regression (n = 5,000) | 0.03 |
| fixed effects (200 × 20) | 0.07 | regression with GARCH(1,1)-t errors | 0.03 |
| SARIMA(2,0,1) | 0.15 | Markov switching (2 regimes, AR 1) | 0.30 |
| unobserved components (statsmodels) | 0.35 | own `StateSpace` UC model (6 parameters) | 2.24 |
| regression with ARMA(2,1) errors (T = 200) | 1.00 | VAR(4), 4 variables | 0.01 |
| VAR(4) IRF, 499 residual-bootstrap draws | 0.52 | BVAR, Minnesota prior, optimised | 0.05 |
| **BVAR with stochastic volatility, 750 draws** | **8.8** | **TVP-VAR, 450 draws** | **10.4** |
| MS-VAR (2 regimes) | 1.3 | **at-risk, skewed t, 2 horizons × 200 periods** | **15.9** |
| **at-risk skewed-t backtest, 40 origins** | **13.2** | Monte Carlo, 200 OLS replications | 0.79 |
| dynamic factor model (statsmodels) | 0.99 | **bridge-equation nowcast backtest, 2019–24** | **24.4** |
| quantile bridge, fit and nowcast | 0.37 | MIDAS (exponential Almon) | 0.04 |
| Chow-Lin disaggregation, 240 quarters | 0.06 | mixed logit, 500 × 3, 200 draws | 0.13 |

After PR #65 the cross-section maximum-likelihood families take 0.1 to 0.3 s. That is no longer where the time goes.
Five areas now dominate:

- the skewed t fitted to quantiles (at risk);
- the nowcast pipeline's data handling;
- the Gibbs samplers' state draws;
- per-draw provenance in posterior simulation;
- one state-space optimiser that fails and falls back to Nelder-Mead.

## The slowest tests

These are local durations on one thread. Setup time is a module fixture shared by the file's tests.

| Test | Seconds | Where the time goes |
|---|---|---|
| `test_at_risk.py::test_bootstrap_bands` | 75.0 | skewed-t fits (item A1) |
| `test_at_risk.py::test_constraints_and_the_mode` | 41.9 | skewed-t fits, about 240 likelihood evaluations each with a mode held (A1) |
| `test_release_gates_a31_risk.py` (fixture, path b) | 35.7 | skewed-t and skew-normal fits (30 s profiled), entropy integrals (18 s profiled) (A1, A2) |
| `test_demo_gdp_nowcast.py` (4 tests) | 28–31 each | nowcast backtests and tracking: `as_of`, `to_freq`, `release_days` (N1–N3) |
| `test_release_gates_a31_risk.py` (density fixture) | 25.0 | quantile-bridge backtest and calibration (N1–N3, A1) |
| `test_at_risk_benchmarks.py::test_bvar_sv_backtest_and_benchmark` (setup) | 23.1 | `ffbs` (S1) |
| `test_at_risk.py` (projections fixture) | 23.0 | skewed-t fits (A1) |
| `test_at_risk_benchmarks.py::test_garch_benchmark_against_the_model` | 21.9 | skewed-t fits (27 s profiled), GARCH refits (6 s profiled) (A1) |
| `test_release_gates_journeys.py::test_gate5_demo_three_ways[qpm]` | 21.6 | DSGE demo (macro plugin) |
| `test_at_risk_panel.py::test_workers_give_the_same_numbers` | 20.6 | skewed-t fits; panel quantile LPs (A1, Q1) |
| `test_stochastic_simulation.py` (three tests and a fixture) | 11–19 each | per-draw solution and filter provenance about 35%; filter and solve the rest (P1) |
| `test_nowcast_news_shapley.py` (two tests) | 15.5, 11.6 | the test's brute-force check; `to_freq` (N1) |
| `pymetrix-mixedfreq: test_replications.py::test_dfm_against_statsmodels_dynamic_factor_mq` | 100.4 | `statespace_tv` univariate filter in a finite-difference L-BFGS-B (T1) |
| `pymetrix-mixedfreq: test_experiment.py::test_direct_likelihood_beats_interpolation` (marked slow: nightly only) | 49.7 | the same (T1) |
| `pymetrix-mixedfreq: test_dfm.py` (fixture; one test) | 21.3; 19.5 | the same: `_univariate` 78% of the fit, `np.outer` alone 36% (T1) |
| `pymetrix-macro: test_mvf_real_time.py` (fixture) | 19.2 | refilters 39%, `as_of` with recomputed derived series 31% |
| `test_tvpvar.py`, `test_bvar_sv.py` (fixtures and tests) | 5.6–8.9 | `ffbs` (S1) |
| `test_dynamic_error_forecasts.py::…[arma]` | 6.6 | `arma_predict`'s per-period Python loop (T2) |
| `pymetrix-finance: test_finance_copula_gof_d.py::test_size_200_replications` (marked slow: nightly only) | 431.4 | `elliptical_cdf_d`, Genz's integration over a Sobol sample, for every bootstrap refit (F1) |
| `pymetrix-finance: test_finance_copula_estimation.py::test_goodness_of_fit_size_200_replications` | 48.6 | copula goodness-of-fit bootstraps |

**On macOS replay deferral.** A step that runs for 2 s or more (`EXPENSIVE` in `commands/project.py`) has its
results saved with the project, and a reopened Manual project defers it. The two tests that hit this on macOS
(commit bb3dcca) are:

- `gar_sn` in the a31 risk gate. It is a skew-normal at-risk fit over two horizons and 72 periods. Here the fit
  takes 1.34 s and `risk()` another 0.86 s, so a macOS runner passes 2 s. Item A1 covers the skew normal too,
  because it uses the same quantile grid with ν = ∞. A 1.5× gain would bring it back under 2 s, but not with a
  safe margin.
- The release project's `arima` step: 1.46 s here, all in statsmodels' SARIMAX.

The tests' workaround of saving steps as quick ones should stay whatever is fixed.

## Ranked findings

**Risk to numerical results:**

- **none:** the same floating-point operations in the same order: bit-identical, checked where marked.
- **rounding:** the same mathematics in a different order or form: differences of a few ulps. Where the result then
  goes through an iterative optimiser, the optimiser can stop at a point that differs within its tolerance. That is
  marked "rounding → tolerance".
- **could change estimates:** a different algorithm, optimum or stopping point. **Owner's decision.**

"Share" is the share of the named workload's profiled time.

### Shared code: one fix helps many models

| # | Location | What is slow | Measured time and share | Likely cause | Proposed fix | Expected gain | Risk | Models and tests affected |
|---|---|---|---|---|---|---|---|---|
| **S1** | `tvpvar.py:ffbs` | the forward-filter, backward-sampler, called for every state block in every Gibbs draw | BVAR-SV: 96% of 8.8 s. TVP-VAR: 97% of 10.4 s. 3.9 ms per scalar call, 7.6 ms with 21 states | A Python loop over periods that calls `np.linalg.solve`, `cholesky` and `np.eye` on 1 × 1 and small matrices; NumPy's call overhead is 85% of the cost. Each stochastic-volatility step is a scalar problem run through the matrix path | (a) A scalar path when there is one state and one observation (every volatility draw), with the same recursions in Python floats and the backward normals drawn in one call (same stream). (b) For more states, the backward pass's gains and Cholesky factors in one stacked `solve` / `cholesky` over all periods, since they do not depend on the draws. Only the mean stays in the loop | **Measured:** scalar 17.7× per call (3.91 → 0.22 ms); 21 states 1.36× (7.65 → 5.61 ms). Estimate: BVAR-SV about 8–10×, TVP-VAR about 2.5× | **none**: draws bit-identical from the same generator (`scripts/perf/ffbs_check.py`) | `BVARSV` and its at-risk benchmark and backtests; `TVPVAR`; `test_bvar_sv.py`, `test_tvpvar.py`, `test_at_risk_benchmarks.py` (about 45 s of tests) |
| **N1** | `data/dataset.py:Dataset.to_freq` | converting monthly to quarterly data | 35% of a bridge backtest's profile; 431–700 calls per backtest at 8–23 ms each | `expected` builds one `pd.period_range` per output period (70,700 calls in one backtest) to count the sub-periods | Count them at once: `target.asfreq(old, "end").asi8 - target.asfreq(old, "start").asi8 + 1` | **Measured with N2:** bridge backtest 21.8 → 15.9 s (1.4×). The counts were checked equal for M→Q, M→Y, Q→Y, Q→Y-JUN, W→M and M→Y-MAR | **none**: an integer count; the backtest's scores were identical (`nowcast_pipeline_check.py`) | every nowcast model (bridge, MIDAS, quantile bridge, components, targeted predictors) in backtests, tracking and news; `to_freq` everywhere; `test_demo_gdp_nowcast.py`, `test_nowcast_*`, release gates 6 and 7 |
| **N2** | `release_calendar.py:release_days`, called from `nowcast.as_of` | every `as_of` re-resolves every series' release days | 15% of a bridge backtest (6.7 s of 44.9 profiled); 1,400 calls | On each day of a backtest the dataset, lags and calendar are the same; only the cut-off day differs | Compute once per (dataset, lags, calendar) and pass it to `as_of`, for example as an optional `days=` argument used by `nowcast_backtest`, `nowcast_tracking` and the real-time study. Avoid a global cache keyed on `id()` | in the 1.4× above | **none** (scores identical) | as N1, plus `real_time_study` (macro MVF real-time tests) |
| **N3** | `nowcast.as_of` | masking a value after its release day | 1.35 s of 11 s in `as_of` (8,400 `frame.loc` assignments) | one `frame.loc[mask, name] = nan` per series, and a full `frame.copy()` | Build the boolean matrix and apply `frame.mask(hidden)` once | about 10% of `as_of` | **none** | as N1 |
| **P1** | `models/stochastic.py:posterior` → `models/plans.py:_solve_plan`, `_lineage.solution_record`, `_capture.data_fingerprint`, `_lineage.filter_lineage` | provenance rebuilt for every posterior draw | about 35% of `test_stochastic_simulation`'s posterior forecasts: `solution_record` 8.5 s, fingerprints 1.6 s, `filter_lineage` 4.8 s of 40 s profiled, over 1,600 draws | Each draw goes through the public solve and filter, which record the data's fingerprint, release dates and tunes. The data are the same for every draw | Build the record once per `posterior` call, and give the internal per-draw path a way to skip it (a keyword, or the private functions under the public ones). The returned result's provenance stays as it is | about 1.5× on posterior forecasts | **none** for estimates. The result's provenance must be checked equal | DSGE posterior forecasts and stochastic simulation (macro plugin); any loop that calls public `solve`/`filter` per draw |
| **T1** | `statespace_tv.py:TimeVaryingSystem._univariate` | the augmented univariate Kalman filter behind state-space disaggregation and the mixed-frequency plugin | 78% of a mixed-frequency DFM fit; `np.outer` alone is 36% (3.8 million calls) | `np.outer` and `np.eye` overhead in a loop over periods × series, and a finite-difference L-BFGS-B gradient (13 likelihoods each) | (a) Replace `np.outer(k, v)` with `k[:, None] * v[None, :]`, the same products, and preallocate. (b) Later, an analytic score of the profile likelihood, or the optional `numba` path (`fast` extra), as the core Kalman filter already has | (a) estimate 1.4–1.8× on the filter. (b) 5–10× on the fit | (a) **none** (the same elementwise products). (b) **rounding → tolerance** | `pymetrix-mixedfreq` DFM, regression and multi-country models (tests of 100, 50, 21 and 19 s); state-space temporal disaggregation |
| **SS1** | `statespace.py:StateSpace.fit` | L-BFGS-B fails, then a Nelder-Mead polish and a second L-BFGS-B run | UC model: 2.24 s, 1,837 likelihood evaluations. L-BFGS-B stopped "ABNORMAL" after 581, Nelder-Mead took 1,123, and the rerun 133 more, stopping "ABNORMAL" again | A forward-difference gradient: steps that cross a bound or a failing system return the 1e12 penalty, which wrecks the line search. On this model the first run stopped at log L −326.66; the true optimum is −304.37 | Central differences that stay inside the bounds (or an analytic Kalman score), and standard deviations estimated on a log scale. Then run Nelder-Mead only when the result fails `_at_optimum` | estimate 3–5× on models that now fall back; none on models that converge now (an AR(1): 60 evaluations) | **could change estimates.** The optimiser's path changes, and where L-BFGS-B now converges, to a different point within its tolerance. On this model the fix should reach the same optimum faster: **owner's decision**, with before/after checks on the tests' state-space models | every `StateSpace` model (UC, custom models), the dialogs that fit them |
| **A2** | `quantile_risk.py:_entropy` | downside and upside relative entropy, one adaptive quadrature per period | 18 s profiled in the a31 risk gate (276,000 integrand calls); 9% of the two-horizon at-risk fit and `risk()` | The scalar integrand goes through `Predictive.pdf`, which converts arrays and dispatches on the kind for every point | (a) Keep `quad`, but give it a plain closure over the density's precomputed constants. (b) Or integrate all periods at once with a fixed high-order Gauss–Kronrod rule on the same interval | (a) about 2× on this piece. (b) 10× or more | (a) **rounding**. (b) **rounding** at quadrature tolerance (about 1e-10, inside `quad`'s 1.5e-8) | `AtRisk.risk`, `risk_bands`, at-risk tables and dialogs |
| **ML1** | `estimation/limited.py:maximise`, `covariance`; `estimation/numdiff.py:hessian` | the remaining ML cost after PR #65 | negative binomial (n = 5,000): BFGS's finite-difference gradient 57%, the covariance's second Hessian 12%. Heckman ML: 54% and 19% | (a) A numerical gradient costs 2p likelihoods. (b) `hessian` evaluates f(x) twice for every diagonal entry: 2k redundant evaluations of 2k(k+1). (c) `covariance` recomputes the Hessian at θ̂ just after the Newton loop computed one at the previous step | (a) Analytic scores per family (each likelihood is written in closed form). (b) Evaluate f(x) once in `hessian`. (c) Return the last Hessian from `maximise` when the final step was the stopping step and was shorter than `tol`. Otherwise recompute | (a) about 2–3× per fit. (b) 15% of a Hessian when k = 5. (c) 10–20% | (a) **rounding → tolerance**: the Newton polish ends at the same optimum. (b) **rounding**: x + h − h ≠ x in the last bit. (c) **could change standard errors** by O(last step) ≈ 1e-9 relative: owner's decision, or keep recomputing | negative binomial, ZIP, ordered, multinomial, Tobit and Heckman ML (`limited.py`); `numdiff.hessian` also serves GARCH and ARMA covariances, the state space, mixed logit, conditional-logit effects and interventions |
| **U1** | `ui/qt.py`, the step runner | a step that finishes waits for the next 100 ms tick | up to 100 ms of latency on every step that takes longer than 50 ms | `QTimer` polls `done` every 100 ms | When the worker finishes, quit the loop at once (a queued signal, or `QTimer.singleShot(0, loop.quit)` posted from the worker) | responsiveness only: 0–100 ms per step | **none** | every step run from the app |

### One model each

| # | Location | What is slow | Measured time and share | Likely cause | Proposed fix | Expected gain | Risk | Models and tests affected |
|---|---|---|---|---|---|---|---|---|
| **A1** | `stats/predictive.py:fit_skewt`, `fit_skewnormal`, `_standard_quantiles` | the skewed t (and skew normal) fitted to each period's predicted quantiles | at risk: 88% of 15.9 s. `test_at_risk` bootstrap (75 s) and mode (42 s): mostly here. About 110–240 Nelder-Mead evaluations per fit, at 0.30 ms each | Every evaluation rebuilds the distribution function on a 1,201-node grid for four quantiles. The density's `stdtr` (Student t CDF) is 85% of the cost | (a) Evaluate the grid outward from z = 0, only as far as the outermost quantile needed (57% of the nodes for 5%–95%). (b) Fit horizons in parallel processes: each horizon's warm-started chain is independent, and `workers` exists already for panels. (c) Not recommended: looser Nelder-Mead tolerances; `xatol` 1e-5 saved only 10% and moved parameters by 3e-6 | (a) about 1.3× on the fit. (b) up to × horizons | (a) **rounding → tolerance**: the cumulative sum is taken in a different order. Quantiles move by about 1e-15, and Nelder-Mead may then stop elsewhere within `xatol` = 1e-6. (b) **none** | every at-risk fit (`at_risk`, `FitAtRisk`, its backtests, bands, scenarios, panel), quantile-bridge densities; `gar_sn` macOS deferral; `test_at_risk*.py` (over 300 s locally) and the a31 risk gate |
| **Q1** | `estimation/quantile.py:quantile_lp` (and `panel_quantile_lp`) | the exact quantile regression as a primal LP with 2n + k variables | n = 200: 6 ms. n = 4,000: 0.40 s. n = 10,000: 2.3 s, growing faster than n | HiGHS on the primal problem, with an n × n identity block twice | Solve the dual: n variables in [0, 1] and k equality constraints. The coefficients are the constraints' marginals. Keep the primal when there are restrictions, bounds or penalties, or translate those too | **Measured:** 2.4× (n = 200), 7× (1,000), 24× (4,000), 50× (10,000) | **could change estimates** where the minimiser is not unique (ties, tiny samples): the same objective at a different vertex. On the test data coefficients agreed to 1e-15 (`quantile_lp_check.py`): **owner's decision** | at-risk projections, panel at risk (n = entities × periods) and their bootstraps; quantile VAR; tail evaluation |
| **T2** | `estimation/timeseries.py:arma_predict` (regressions with ARMA errors) | the exact Kalman filter in a Python loop, inside BFGS with a forward-difference gradient | ARMA(2,1) errors, T = 200: 1.0 s, 87% in `arma_predict` (842 calls × 200 periods) | per-period NumPy calls on 2 × 2 and 3 × 3 matrices | (a) Stop updating P once it repeats exactly. That was 2× on one model and none on two others, so it is not enough on its own. (b) After the first max(p, q + 1) periods, P is near steady state; run the innovations as one `lfilter` from there. (c) Or `numba` (`fast` extra) | (b) about 5× | (a) **none**. (b) **rounding → tolerance** | `Equation(..., errors=ARMA(...))` fits and dynamic forecasts; `test_dynamic_error_forecasts.py` |
| **M1** | `estimation/limited.py:_multinomial` | multinomial logit | 0.70 s (n = 5,000, 4 outcomes, 12 parameters); `logsumexp` 67% | SciPy's `logsumexp` carries array-API overhead, and the numerical gradient costs 24 likelihoods | A hand-written max-shift `logsumexp` and the analytic score X'(D − P) | about 4× | **rounding → tolerance** | `Multinomial` |
| **F1** | `pymetrix_finance/copulas.py:elliptical_cdf_d` (via `cramer_von_mises`, `gof_test`) | the Gaussian and t copulas' CDF in d dimensions, at every observation, for every bootstrap replication | 81% of `test_size_power_and_seed` (8.2 s of 11.3 s profiled); the nightly 200-replication test takes 431 s | It is already vectorised: the cost is `ndtr`/`ndtri` on n × N arrays (N Sobol points), inherent to Genz's method | (a) Fewer Sobol points inside the bootstrap than for the reported statistic. (b) SciPy's compiled `multivariate_normal.cdf` / `multivariate_t.cdf` (Genz–Bretz) | not measured; (a) is proportional to N | **could change results**: a different integration error changes the bootstrap p-values in the last digits. **Owner's decision** | copula goodness-of-fit (finance plugin), nightly size tests |
| **R1** | `real_time_study.py:_estimate_ends` (macro MVF real-time) | each end date rebuilds the data as known, recomputes derived series, then refilters | 42 s fixture: `as_of` and `_recompute` 31%; the filter 39% | the derived series are recomputed from scratch at each end | N1–N3 first, then recompute derived series only from the first period that changed | about 1.3× after N1–N3 | **none** | `real_time` studies (macro plugin) |

## Decisions for the owner

These fixes could change estimates beyond rounding. Each needs your call before a PR:

1. **SS1**: the `StateSpace` optimiser's gradient and fallback. Expect better optima on models that now fall
   back, and fits that differ within tolerance on models that converge now.
2. **Q1**: the dual quantile LP. It gives the same objective, but can return a different minimiser when the
   minimiser is not unique.
3. **ML1(c)**: reusing the last Newton Hessian for the covariance. Standard errors would differ by about 1e-9
   relative. Keeping the recomputation is fine.
4. **F1**: fewer Sobol points, or SciPy's integrator, inside the copula goodness-of-fit bootstrap. The bootstrap
   p-values change in their last digits.
5. **A1(a)**, **T1(b)**, **T2(b)**, **M1** and **ML1(a)** are "rounding → tolerance". The mathematics is the same,
   but an iterative optimiser may stop at a different point within its tolerance. If any change at the 1e-6 level
   in a reported estimate matters (a stored reference, a replication to many digits), these need approval too. Each
   PR should state the largest change seen.

## Recommended order of fix PRs

Each PR should be small, change one place, and include a before/after check. Rerun the affected tests and
`scripts/perf/time_estimators.py` on the models named, then compare:

- for "none" items: estimates, standard errors and log likelihoods **bit for bit**, and the same draws;
- for "rounding" items: estimates and standard errors within **1e-8 relative** and log likelihoods within
  **1e-10 relative**;
- for "rounding → tolerance" items: estimates within the optimiser's own `xatol` / `tol` (stated in the PR) and
  log likelihoods within 1e-8 relative.

| Order | PR | Items | Check | Why this order |
|---|---|---|---|---|
| 1 | `ffbs`: scalar path and batched backward pass | S1 | identical draws for fixed seeds (`ffbs_check.py`); BVAR-SV and TVP-VAR posterior means identical | the largest gain, no risk, one function |
| 2 | `to_freq` counts in one step | N1 | the counts identical across the frequency pairs; `to_freq` output equal on the example datasets | one line, broad reach |
| 3 | `release_days` once per backtest; `as_of` masks at once | N2, N3 | backtest, tracking and news tables identical (`nowcast_pipeline_check.py`) | completes the nowcast-pipeline gain |
| 4 | provenance once per posterior | P1 | posterior forecast draws identical; the result's provenance record equal | the macro plugin's slowest tests |
| 5 | `statespace_tv` without `np.outer` | T1(a) | profile likelihood bit-identical; mixed-frequency estimates identical | the slowest plugin tests, no risk |
| 6 | the step runner quits as soon as the worker is done | U1 | GUI tests pass; a step's timing in the app | small, independent |
| 7 | `_entropy` with a direct density | A2(a) | entropies within 1e-10 | small |
| 8 | at-risk horizons in parallel | A1(b) | at-risk tables identical with 1 and n workers (as the panel's `workers` test does) | exact gain for multi-horizon fits |
| 9 | the skewed-t grid only as far as needed | A1(a) | quantiles within 1e-14; fitted parameters within `xatol`; the a31 gate's stored numbers | owner sign-off on "rounding → tolerance" |
| 10 | `numdiff.hessian`: f(x) once | ML1(b) | Hessians within 1e-10 relative; every ML family's standard errors within 1e-8 | shared, small |
| 11 | analytic scores for the `limited.py` families, multinomial first | ML1(a), M1 | estimates, standard errors and log likelihoods against current main within tolerance; Greene's count and Heckman replications | one family per PR |
| 12 | `StateSpace` optimiser | SS1 | **owner's decision first**; the state-space tests' estimates and likelihoods, with a note of every model whose optimum improved | changes optima |
| 13 | dual quantile LP | Q1 | **owner's decision first**; objectives equal to 1e-12; coefficients equal where the minimiser is unique; R's `quantreg` references | changes the solver |
| 14 | ARMA errors' innovations by `lfilter` after the start-up periods | T2(b) | estimates within BFGS tolerance; statsmodels ARIMA references | one model |
| 15 | copula goodness-of-fit integration | F1 | **owner's decision first**; statistics within the integration error; p-values reported before and after | nightly test time only |

**Also worth doing, outside the library.** Add `--durations=30` to the `tests` workflow's pytest command. The CI
logs would then carry per-test times, so the next audit can rank tests by macOS time instead of by local runs.
