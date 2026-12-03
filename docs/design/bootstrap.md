# One bootstrap interface: `Bootstrap(...)` wherever bands are made

> **Status (2 December 2026).** Built: phase 1 (VAR `irf`, `girf`, `fevd`, `historical_decomposition`; VECM `irf`;
> the dialogs' Bootstrap group), phase 2 (local projections, single equations, studentized intervals, Estimate →
> Bootstrap intervals…; the old `pymetrix.simulation.Bootstrap` deprecated) and, in phase 3, panel VARs (`irf` and
> `historical_decomposition`, the entities' pairs bootstrap) and a VAR's `conditional_forecast` (section 10), in
> `pymetrix.bootstrap`, with their dialogs' Bootstrap group. Decided against: `bootstrap=` on `FittedEquation.forecast`
> (section 10). Left (section 7, Next): MS-VARs, proxy SVARs on the engine, VECM variance and historical
> decompositions, joint bands, and removing the deprecated alias.

Design note, 30 November 2026 · **phases 1 and 2 built**: VARs and VECMs, then local projections and single equations
(`pymetrix.bootstrap`, sections 8 and 9) · builds on
the VAR and VECM code as it is (`src/pymetrix/var.py`, `src/pymetrix/vecm.py`), the process machinery
(`pymetrix._processes`), provenance ([provenance.md](provenance.md)) and the gaps listed in
[`docs/known-gaps.md`](../known-gaps.md) (historical decompositions and bands)

## The question

pymetrix's uncertainty for time-series models is uneven. A point-identified VAR's impulse responses have a
parametric bootstrap with Gaussian shocks, and nothing else: no residual bootstrap, no wild bootstrap for
heteroskedastic errors, no blocks for errors that are not independent. A VECM's responses have a residual bootstrap
only when asked for, and its decompositions none. A proxy SVAR has its own moving-block bootstrap, and an MS-VAR
draws from its estimates' asymptotic distribution. Each was written for its model, with its own arguments and its
own way of saying (or not saying) what it did. What one interface gives the common choices, where they are
statistically valid, and reports what was done: the procedure, the draws requested and those that succeeded, and
the failures and how they were handled?

## Short answer

- **One settings object, `Bootstrap`,** accepted as `bootstrap=` by every method that makes bands. Its fields:
  `kind` (`"residual"`, `"wild"`, `"block"`, `"parametric"`, `"pairs"`), `draws`, `block_length`, `wild_dist`
  (`"rademacher"`, `"mammen"`, `"normal"`), `seed`, `bias_correct`, `workers`, and, last, `design` (`"recursive"`,
  `"fixed"`), `block_type` (`"moving"`, `"stationary"`), `interval` (`"percentile"`, `"hall"`) and `explosive`
  (`"keep"`, `"redraw"`). A string is shorthand: `bootstrap="wild"` is `Bootstrap("wild")`.
- **Defaults do not move.** `bootstrap=None` (the default everywhere) is what the method did before: a VAR's
  parametric bootstrap with its `draws=500` and `seed=0`, a VECM's residual bootstrap only with `draws`. The
  existing `draws=` and `seed=` fill a `Bootstrap` whose own `draws` or `seed` are left at `None`, so
  `var.irf(draws=200, bootstrap="wild")` draws 200 times. The default bands are the same, bit for bit.
- **One engine,** `pymetrix.bootstrap`: the resampling schemes, the recursive and fixed designs, Kilian's
  bias correction, intervals, workers and failure accounting. Models supply only how to rebuild their data and
  re-estimate.
- **Every banded result reports how its bands were made**: a `BootstrapReport` on the result (`irf.bootstrap`),
  copied into its provenance (`method["bootstrap"]`), a line in its table's notes, and a "Bootstrap" view.
- **Phase 1:** VAR (`irf`, `girf`, `fevd`, `historical_decomposition`) and VECM (`irf`). **Phase 2:** local
  projections (`LocalProjection.fit(..., bootstrap=)`) and single equations (`FittedEquation.bootstrap(...)`), with
  studentized intervals (section 9). MS-VARs and proxy SVARs next (section 7).

## 1. Vocabulary

```python
from pymetrix import Bootstrap

var.irf(20, bootstrap=Bootstrap("wild", draws=999, wild_dist="mammen", seed=1))
var.irf(20, bootstrap=Bootstrap("residual", bias_correct=True))      # Kilian (1998)
var.fevd(20, bootstrap="block")                                      # moving blocks, the default length
vecm.irf(20, bootstrap=Bootstrap("wild", draws=499))
```

| Field | Values | Default | Meaning |
| --- | --- | --- | --- |
| `kind` | residual, wild, block, parametric, pairs | residual | how the errors (or the observations) are drawn |
| `draws` | int or None | None | replications; None takes the method's `draws=` |
| `block_length` | int or None | None | block bootstrap: length (mean length for stationary blocks); None: Jentsch and Lunsford's rule, round(5.03 T^(1/4)), as the proxy SVAR |
| `wild_dist` | rademacher, mammen, normal | rademacher | the wild bootstrap's multipliers, mean 0 and variance 1 |
| `seed` | int or None | None | None takes the method's `seed=` |
| `bias_correct` | bool | False | Kilian's bootstrap-after-bootstrap (VARs, recursive design) |
| `workers` | int or None | None | processes for the re-estimation (`pymetrix._processes`); None or 1: in this process |
| `design` | recursive, fixed | recursive | rebuild the series from the initial values, or hold the regressors at the data |
| `block_type` | moving, stationary | moving | Künsch's moving blocks, or Politis and Romano's stationary blocks (geometric lengths, wrapped) |
| `interval` | percentile, hall, studentized | percentile | how the draws become a band (studentized: regressions only) |
| `explosive` | keep, redraw | keep | what to do with a draw whose estimate is not stable |

The settings are a frozen dataclass, so a call records them (the codec saves dataclasses by field) and a step
replays them. Fields are added last; existing ones keep their defaults.

The draws are made in one random stream from `seed`, in order, before any re-estimation: the resampled errors (or
rows) of draw *k* do not depend on `workers`, so the bands are the same with one process or eight (to rounding: each process's linear algebra may differ in the last bits).

## 2. Which kinds are valid for which model

| Model | residual | wild | block | parametric | pairs | fixed design | bias correction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VAR (least squares or restricted) | yes | yes | yes | yes (default) | yes | yes | yes, recursive only |
| VECM | yes (default) | yes | yes | yes | no | no | no |
| Bayesian VAR, BVAR-SV | no: bands from the posterior | | | | | | |
| Sign-identified VAR | as the VAR, percentile only | | | | | | |
| Local projection (least squares, time series) | yes (iid rows) | yes | yes | no | yes (blocks of periods) | always | no |
| Single equation (OLS) | yes | yes | yes | no | yes (rows, or blocks) | always (pairs: rows) | no |
| Panel VAR (GMM or within) | no | no | no | no | yes: whole entities (the only kind) | (pairs) | no |
| VAR conditional forecast | as the VAR | | | | | | |

- **Residual (iid)** resampling of the centred residuals assumes the errors are independent and identically
  distributed. It is the textbook bootstrap for VAR responses (Runkle 1987; Lütkepohl 2005, appendix D).
- **Wild** multiplies each period's residual vector by one draw η_t (the same for every equation, so the
  contemporaneous correlation is kept). It is valid under conditional heteroskedasticity of unknown form, such as
  GARCH errors, where the residual bootstrap is not (Gonçalves and Kilian 2004). Rademacher (±1) is the default;
  Mammen's two-point distribution matches a third moment; the normal is the smooth choice. In the recursive design
  the wild bootstrap is valid for martingale-difference errors; in the fixed design (regressors held at the data)
  too, and Gonçalves and Kilian find it often more accurate in small samples.
- **Block** resampling, in moving blocks (Künsch 1989) or stationary blocks (Politis and Romano 1994), keeps
  dependence within a block: for errors that are uncorrelated but not independent, and for responses whose
  estimators' distributions depend on fourth moments that the wild bootstrap misses (Brüggemann, Jentsch and
  Trenkler 2016). Moving blocks are centred position by position (Jentsch and Lunsford 2019), so the bootstrap
  errors have mean zero.
- **Parametric** draws Gaussian errors with the estimated covariance: the VAR's default, kept for continuity.
- **Pairs** resamples whole observations (the current values with their lags and deterministic terms): valid
  under heteroskedasticity, but it breaks the time ordering of the regressors, so it is a fixed-design scheme for
  VARs only.
- **Recursive versus fixed design.** Recursive rebuilds each series from the sample's initial values with the
  estimated coefficients and the drawn errors, y*_t = ν + Σ A_l y*_{t-l} + u*_t, and re-estimates: it carries the
  estimators' small-sample bias, so it is the design for bias correction and for responses. Fixed holds the
  regressors at the data, y*_t = ν + Σ A_l y_{t-l} + u*_t: cheaper and robust, valid for wild and block errors,
  but it does not reproduce the dependence of the regressors on past errors.
- **Kilian's bias correction** (1998, bootstrap-after-bootstrap): a first bootstrap estimates the bias of the
  lag coefficients, b = mean(A*) − Â; the corrected Ã = Â − b is used if it is stable, and otherwise the
  correction is shrunk, Â − δb with δ = 1, 0.99, ..., until it is. The second bootstrap draws from Ã, and each
  draw's estimate is corrected by the same b (shrunk the same way when it would leave the stable region). The point
  estimate stays the least-squares one; the report gives δ. It needs the recursive design: under the fixed design
  least squares is unbiased for the bootstrap's own coefficients.
- **VECM.** The bootstrap must respect the cointegration: each draw is rebuilt from the estimated VECM, with its
  rank, cointegrating vectors, adjustment, short-run and deterministic terms, from the first lags + 1 observations,
  with resampled residuals, and re-estimated with the same rank, lags and deterministic case (Cavaliere, Rahbek
  and Taylor 2012 for the rank-restricted bootstrap; JMulTi and R's vars do the same for responses). Every draw has
  K − r unit roots by construction; the report checks it. Residual, wild (Cavaliere, Rahbek and Taylor 2010 for
  heteroskedastic errors) and block kinds are offered; the fixed design and pairs are not, since they would not
  produce a cointegrated series, and bias correction is not (the bias of the cointegrating vectors is a different
  problem).

A kind that is not valid for the model is a `SpecificationError` that says which ones are.

## 3. What the result reports

A `BootstrapReport` (frozen dataclass): `kind`, a one-line `procedure` ("wild bootstrap (Rademacher), recursive
design"), `requested`, `succeeded`, `failed` (fits that raised: collinear regressors, a singular covariance),
`explosive` (draws whose estimate is not stable), `redrawn`, `handling` (in words: "failed fits redrawn; 3
explosive draws kept"), `seed`, `block_length`, `wild_dist`, `design`, `bias_correct` with `bias_shrink` (δ),
`interval`, `coverage`, `workers` and the first few failure messages.

- **Failed fits** are always replaced by further draws, up to as many again as were requested; if fewer succeed,
  the bands use those that did and the report says so. If none does, a `BootstrapError` (a `PyMetrixError`).
- **Explosive draws** are kept by default, as before and as most packages do; `explosive="redraw"` replaces them
  (Kilian's correction has its own rule). Either way they are counted. For a VECM, "explosive" means a root
  outside the unit circle beyond the K − r unit roots.
- It is on the result (`irf.bootstrap`, `fevd.bootstrap`, `hd.bootstrap`), in the result's provenance
  (`provenance.method["bootstrap"]`, with the seed), as a note under its table, and as a "Bootstrap" view.

## 4. Interval types

- **Percentile** (Efron): the α/2 and 1 − α/2 quantiles of the draws. The default, as before.
- **Hall's percentile** (the "basic" interval): 2θ̂ − q_{1−α/2}, 2θ̂ − q_{α/2}. It corrects for a draw
  distribution that is shifted from the estimate (the VAR's small-sample bias), at the cost of bands that can
  leave a variance share's [0, 1] range (clipped there).
- **Studentized** (bootstrap-t) intervals, θ̂ − q*_{1−α/2} se(θ̂), θ̂ − q*_{α/2} se(θ̂), where q* are the quantiles of
  t* = (θ* − θ̂) / se(θ*), need a standard error for each draw. For coefficients and local projections that is cheap:
  each draw is re-estimated with the fit's own covariance (classic, White, HC, or HAC with the projection's h + 1
  lags), and `interval="studentized"` is offered there (built, phase 2). For VAR responses it needs a bootstrap
  inside each draw (or the delta method's standard errors), so VARs and VECMs refuse it.
- Joint (sup-t) bands are left for later: the report and draws are kept on the result for them.

## 5. Workers and seeds

`workers=n` sends the re-estimations to `n` processes through `pymetrix._processes.run_in_processes`, as sweeps and
MCMC chains do. The errors are drawn here first, so the result does not depend on `n`; if the jobs cannot be sent
(nothing picklable), they run here. The seed is the method's `seed=` unless the `Bootstrap` gives one; the
provenance records it with the random generator.

## 6. In the app

The impulse-response, variance-decomposition and historical-decomposition dialogs get a "Bootstrap" group of
Advanced fields: Bootstrap kind ("model default" keeps today's), Block length (0: automatic), Wild distribution,
Bias correction and Bootstrap design. The step records a `Bootstrap(...)` only when a field differs from its
default, so steps saved before replay as they were.

## 7. Rollout

1. **This batch:** the engine; VAR `irf`, `girf`, `fevd`, `historical_decomposition`; VECM `irf`; the dialogs.
2. **Built (phase 2):** local projections (wild, block, pairs and residual bootstraps of all horizons together, and
   studentized intervals from their HAC or robust standard errors) and single equations (pairs, residual, wild and
   block bootstraps of the coefficients, beside the existing robust covariances); the local-projection dialog's
   Bootstrap group and Estimate ▸ Bootstrap intervals…; the old `pymetrix.simulation.Bootstrap` retired as a
   deprecated alias (section 9).
3. **Next:** MS-VARs (a bootstrap of the EM fit, expensive: workers), proxy SVARs (their moving-block bootstrap
   moved onto the engine, with the wild bootstrap of Mertens and Ravn 2013 as an option), VECM variance and
   historical decompositions, joint bands. Built from this list: panel VARs and the VAR's conditional forecast
   (section 10).

## 8. Built (phase 1)

- `pymetrix.bootstrap`: `Bootstrap`, `BootstrapReport`, `BootstrapError`, `resample_errors`, `block_indices`,
  `wild_multipliers`, `recursive_var`, `interval`, `kilian_bias`, `var_draws`, `default_block_length`.
- `FittedVAR.irf/girf/fevd/historical_decomposition(..., bootstrap=None)`; `FittedVECM.irf(..., bootstrap=None)`.
- `IRF`, `FEVD` and `Decomposition` have `bootstrap` (the report) and, for IRF and FEVD, `provenance` as their last
  fields.

## 9. Built (phase 2): local projections and single equations

**What the literature says, and the choice made.** Montiel Olea and Plagborg-Møller (2021) show that a local
projection augmented with one extra lag of every variable, with heteroskedasticity-robust (Eicker-Huber-White)
standard errors, gives valid inference at short and long horizons, persistent data included, without HAC
corrections: the lag augmentation makes the regression's effective regressor the innovation, whose products with the
h-step error are serially uncorrelated. So the analytic bands are often enough: `cov="white"` (the lag-augmented
form) or `cov="hac"` (Newey-West with h + 1 lags), unchanged and still the default, bit for bit. They also find a
bootstrap improves the bands' small-sample coverage. They use a recursive wild bootstrap from a VAR; a local
projection here has no generative model of its own (its response, shock and controls are any expressions), so the
bootstrap is **fixed-design**: each horizon's regressors are held at the data and only the regressand is redrawn,
y*_{t+h} = x_t' b̂_h + e*_{t+h}, and all horizons are drawn **jointly**, from one draw of the periods, so the
estimates' correlation across horizons is kept (as joint bands later will need):

- `wild`: period t's residuals at every horizon times one multiplier η_t. Valid under
  heteroskedasticity when the scores are serially uncorrelated, which is what lag augmentation gives: the choice to
  pair with `cov="white"`, as Montiel Olea and Plagborg-Møller recommend.
- `block`: blocks of consecutive periods' residual rows (moving, centred by position, or stationary), from the periods
  every horizon has. It keeps the MA(h) overlap of multi-horizon errors: the choice without lag augmentation
  (`cov="hac"`).
- `pairs`: blocks of the data's periods, every horizon's regressand with its regressors (each horizon takes the drawn
  periods it has); blocks are automatic (Jentsch and Lunsford's length) unless `block_length` is given, since the
  errors overlap; robust to heteroskedasticity and to misspecified conditional means.
- `residual`: periods' residual rows drawn one at a time: iid errors only (block length 1).
- Intervals: percentile (default), Hall's, or studentized from each draw's re-estimated standard error (the fit's
  own: White or Newey-West with h + 1 lags). The 68% and the 1 − α bands both come from the draws; `se` stays the
  analytic standard error and the draws' standard deviation is a new `bootstrap se` column.
- Not offered: parametric (no error distribution is estimated), the recursive design, Kilian's correction, panels
  (clustered by entity: a cluster bootstrap would be needed) and LP-IV (a fixed-design bootstrap of 2SLS with a
  drawn regressand but fixed first stage would understate the first stage's uncertainty); each is a
  `SpecificationError`. State-dependent projections are bootstrapped, both states' responses from the same draws.

**Single equations** (`fit.bootstrap(kind="pairs", draws=999, seed=0, alpha=0.05)`, a `CoefficientBootstrap`): pairs
(rows drawn with replacement: Freedman 1981; valid under heteroskedasticity; with `block_length`, blocks of rows for
time series), residual (fixed design, centred residuals: iid errors), wild (fixed design, Rademacher, Mammen or normal
multipliers: Wu 1986, Liu 1988, Mammen 1993; heteroskedasticity of unknown form, and the most accurate of the three in
small samples, Davidson and Flachaire 2008) and block (fixed design, blocks of residuals: dependent errors). Each draw
is re-estimated with the fit's covariance, so the table gives the estimate, its analytic standard error, the bootstrap
standard error, and percentile, Hall's and bootstrap-t intervals, with the `BootstrapReport` on `.bootstrap`, in its
provenance and as notes. For linear OLS without weights, restrictions, absorbed `fe()` or clustered errors (refused
with the reason).

**Forecasts.** `FittedEquation.forecast(..., errors="bootstrap")` already resamples the residuals (iid) in its
stochastic simulation of dynamic forecasts; it is left as it is (section 10 says why).

**The old class.** `pymetrix.simulation.Bootstrap` (kind, `reps`, block length, seed) was never taken by any method
and is not in `pymetrix`'s namespace, but it is importable from a released module and, as a dataclass, could sit in
a project's saved settings. Deleting it would break both; it is therefore a **deprecated alias**: the name warns
(`DeprecationWarning`) and gives a function building `pymetrix.Bootstrap(kind, draws=reps, ...)`, and the codec reads
a saved `pymetrix.simulation:Bootstrap` as `pymetrix:Bootstrap` with `reps` as `draws` (`TYPE_ALIASES`,
`FIELD_ALIASES`). It can be removed in a later release.

**Built:** `Regression`, `regression_draws`, `regression_bands`, `studentized`, `CoefficientBootstrap`,
`bootstrap_equation` in `pymetrix.bootstrap`; `Bootstrap.interval` takes `"studentized"`; `FittedEquation.bootstrap`;
`LocalProjection.fit(..., bootstrap=None)` and `FittedLocalProjection.bootstrap` (last field); the local-projection
dialog's Bootstrap group (kind, draws, seed, block length and type, wild weights, band type) and **Estimate ▸ Bootstrap
intervals…** (also a Next step after an equation).

## 10. Built (phase 3, part): panel VARs and conditional forecasts; equation forecasts decided against

**Panel VARs** (`FittedPanelVAR.irf(..., bootstrap=None)`, `.historical_decomposition(..., bootstrap=None)`). The
default bands are unchanged, bit for bit: draws of the coefficients from their estimated (entity-clustered)
distribution, the residual covariance held. The bootstrap is the **pairs** kind, and only it: whole entities are drawn
with replacement (the cluster bootstrap; the asymptotics of a short panel are in the number of entities, and drawing
entities keeps each one's dependence over time and heteroskedasticity across them), and the panel VAR is estimated
again on each draw by the same GMM (or within least squares), each with its own residual covariance and so its own
impact matrix. Residual, wild, block and parametric kinds are refused: the transformed residuals (forward orthogonal
deviations or demeaned) are not the model's errors, and rebuilding an entity recursively would need its presample
values and fixed effect, a different procedure (a wild cluster bootstrap) left for later. The draws are rebuilt from
the rows the fit kept (`levels`), which hold the lags only, so a fit with more instrument lags than lags is refused.
Draws, seed, workers, failure accounting and the report come from `run_draws`; the report is on the `IRF` and every
entity's `Decomposition`, and in the provenance.

**A VAR's conditional forecast** (`FittedVAR.conditional_forecast(..., bootstrap=None)`). By default its intervals
reflect the shocks only. With `bootstrap=`, the VAR is re-estimated on each draw (`var_draws`: any kind a VAR takes,
Kilian's correction included) and one path meeting the conditions is drawn under each draw's coefficients,
covariance and impact matrix, as a Bayesian VAR does with its posterior draws (Waggoner and Zha for exact
conditions; the truncated-normal Gibbs sampler for ranges). The columns are then the paths' mean, sd, median and
percentile interval (other interval types are refused), and the report is in the metadata. `draws` and `seed` stay
the paths'; the bootstrap's draws default to 500 and its seed to the method's.

**In the app.** The Impulse responses dialog takes panel VARs, and it and the Historical decomposition dialog take
Bootstrap kind pairs for one (percentile or Hall's bands, the dialog's Draws, Seed and Coverage); other kinds, Kilian's
correction, a block length and the fixed design are refused with the method's reasons, and "model default" keeps the
coefficient draws. The Conditional forecast dialog's Bootstrap group has Bootstrap kind ("none", the default, keeps
the shocks-only intervals), Bootstrap draws (500), Block length, Wild bootstrap weights, Bias correction and
Bootstrap design; its Seed seeds the bootstrap too. Each step writes `bootstrap=` only when the group asks for it, so
steps saved before replay as they were.

**A single equation's forecast: no `bootstrap=`.** Its dynamic forecasts simulate the equation as a one-equation
model (`Model.solve(draws=...)`), with errors drawn `"normal"` or resampled (`errors="bootstrap"`, which is the
residual kind applied to the shocks) and, with `coefficients=True`, the coefficients drawn from their normal
approximation once a path. A `bootstrap=` in this vocabulary means re-estimating on resampled data (as the engine does
everywhere else); here it would have to replace the model solver's coefficient draws with `regression_draws`'
re-estimates (only for linear OLS without weights, restrictions or absorbed effects) and its error draws with wild or
block draws, inside a simulation shared with every model. That changes the simulation's contract for one case, so the
argument is not added: `errors="bootstrap"` keeps its meaning and is documented as the residual bootstrap of the
shocks, and `fit.bootstrap(...)` gives the coefficients' bootstrap.

## References

- Brüggemann, R., C. Jentsch and C. Trenkler (2016), "Inference in VARs with conditional heteroskedasticity of
  unknown form", *Journal of Econometrics* 191, 69–85.
- Cavaliere, G., A. Rahbek and A. M. R. Taylor (2010), "Cointegration rank testing under conditional
  heteroskedasticity", *Econometric Theory* 26, 1719–1760.
- Cavaliere, G., A. Rahbek and A. M. R. Taylor (2012), "Bootstrap determination of the co-integration rank in
  vector autoregressive models", *Econometrica* 80, 1721–1740.
- Davidson, R. and E. Flachaire (2008), "The wild bootstrap, tamed at last", *Journal of Econometrics* 146,
  162–169.
- Freedman, D. A. (1981), "Bootstrapping regression models", *Annals of Statistics* 9, 1218–1228.
- Gonçalves, S. and L. Kilian (2004), "Bootstrapping autoregressions with conditional heteroskedasticity of
  unknown form", *Journal of Econometrics* 123, 89–120.
- Jentsch, C. and K. G. Lunsford (2019), "The dynamic effects of personal and corporate income tax changes in the
  United States: comment", *American Economic Review* 109, 2655–2678.
- Kilian, L. (1998), "Small-sample confidence intervals for impulse response functions", *Review of Economics and
  Statistics* 80, 218–230.
- Künsch, H. R. (1989), "The jackknife and the bootstrap for general stationary observations", *Annals of
  Statistics* 17, 1217–1241.
- Liu, R. Y. (1988), "Bootstrap procedures under some non-i.i.d. models", *Annals of Statistics* 16, 1696–1708.
- Lütkepohl, H. (2005), *New Introduction to Multiple Time Series Analysis*, Springer.
- Mammen, E. (1993), "Bootstrap and wild bootstrap for high dimensional linear models", *Annals of Statistics* 21,
  255–285.
- Montiel Olea, J. L. and M. Plagborg-Møller (2021), "Local projection inference is simpler and more robust than you
  think", *Econometrica* 89, 1789–1823.
- Politis, D. N. and J. P. Romano (1994), "The stationary bootstrap", *Journal of the American Statistical
  Association* 89, 1303–1313.
- Runkle, D. E. (1987), "Vector autoregressions and reality", *Journal of Business and Economic Statistics* 5,
  437–442.
- Wu, C. F. J. (1986), "Jackknife, bootstrap and other resampling methods in regression analysis", *Annals of
  Statistics* 14, 1261–1295.
