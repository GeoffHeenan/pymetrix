# One bootstrap interface: `Bootstrap(...)` wherever bands are made

Design note, 30 November 2026 · **phase 1 built** for VARs and VECMs (`pymetrix.bootstrap`, section 8) · builds on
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
- **Phase 1:** VAR (`irf`, `girf`, `fevd`, `historical_decomposition`) and VECM (`irf`). Local projections and
  single equations next; MS-VARs and proxy SVARs after (section 7).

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
| `interval` | percentile, hall | percentile | how the draws become a band |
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
- **Studentised** intervals need a standard error for each draw. For coefficients and local projections that is
  cheap and comes with the next batch; for VAR responses it needs a bootstrap inside each draw (or the delta
  method's standard errors), so it is not offered for them yet.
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
2. **Next:** local projections (block and wild bootstraps of the projections' residuals, and studentised
   intervals from their HAC standard errors) and single equations (pairs, wild and block bootstraps for
   coefficients, beside the existing robust covariances).
3. **Later:** MS-VARs (a bootstrap of the EM fit, expensive: workers), proxy SVARs (their moving-block bootstrap
   moved onto the engine, with the wild bootstrap of Mertens and Ravn 2013 as an option), VECM variance and
   historical decompositions, panel VARs, joint bands.

## 8. Built (phase 1)

- `pymetrix.bootstrap`: `Bootstrap`, `BootstrapReport`, `BootstrapError`, `resample_errors`, `block_indices`,
  `wild_multipliers`, `recursive_var`, `interval`, `kilian_bias`, `var_draws`, `default_block_length`.
- `FittedVAR.irf/girf/fevd/historical_decomposition(..., bootstrap=None)`; `FittedVECM.irf(..., bootstrap=None)`.
- `IRF`, `FEVD` and `Decomposition` have `bootstrap` (the report) and, for IRF and FEVD, `provenance` as their last
  fields.

## References

- Brüggemann, R., C. Jentsch and C. Trenkler (2016), "Inference in VARs with conditional heteroskedasticity of
  unknown form", *Journal of Econometrics* 191, 69–85.
- Cavaliere, G., A. Rahbek and A. M. R. Taylor (2010), "Cointegration rank testing under conditional
  heteroskedasticity", *Econometric Theory* 26, 1719–1760.
- Cavaliere, G., A. Rahbek and A. M. R. Taylor (2012), "Bootstrap determination of the co-integration rank in
  vector autoregressive models", *Econometrica* 80, 1721–1740.
- Gonçalves, S. and L. Kilian (2004), "Bootstrapping autoregressions with conditional heteroskedasticity of
  unknown form", *Journal of Econometrics* 123, 89–120.
- Jentsch, C. and K. G. Lunsford (2019), "The dynamic effects of personal and corporate income tax changes in the
  United States: comment", *American Economic Review* 109, 2655–2678.
- Kilian, L. (1998), "Small-sample confidence intervals for impulse response functions", *Review of Economics and
  Statistics* 80, 218–230.
- Künsch, H. R. (1989), "The jackknife and the bootstrap for general stationary observations", *Annals of
  Statistics* 17, 1217–1241.
- Lütkepohl, H. (2005), *New Introduction to Multiple Time Series Analysis*, Springer.
- Politis, D. N. and J. P. Romano (1994), "The stationary bootstrap", *Journal of the American Statistical
  Association* 89, 1303–1313.
- Runkle, D. E. (1987), "Vector autoregressions and reality", *Journal of Business and Economic Statistics* 5,
  437–442.
