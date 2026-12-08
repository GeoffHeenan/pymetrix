# Potential output with a multivariate filter

> **Status (8 December 2026, evening).** Phase 3 is complete: check 5 runs on real data, US GDP vintages from
> ALFRED (ends from 1995Q1) and euro-area ones from the ECB's Real-Time Database (ends from 2000Q4, its vintages
> starting in 2001), committed as fixtures with the owner's approval, and the quarterly MVF has joined its quarterly
> table. On both economies both filters, held at their priors' modes, revise less than HP; section 16, item 3 has
> the tables and their caveats. The owner kept the QPM's labour-block calibration (section 16).
>
> **Status (8 December 2026, later).** Phase 3 is built, except check 5's run on real data: the fixture script and the test
> are in place, and the fixtures committed are synthetic stand-ins until the script is run with a FRED key and access
> to the ECB's data API. Built: check 5 (`packages/pymetrix-macro/tests/test_mvf_real_time.py`,
> `scripts/make_real_time_fixtures.py`), the QPM with the filter's labour block (`templates.qpm(unemployment=True)`)
> and both QPMs as IRIS files, the how-to *Take a multivariate filter's potential output into a QPM forecast round*,
> and the lab, an exercise pack in `pymetrix-macro`. What phase 3 decided, and what needs the owner, is in section 16.
>
> **Status (8 December 2026).** Phase 2 is built, in the `pymetrix-macro` plugin: `templates.mvf(variant="quarterly")`
> (Benes et al. 2010: capacity utilisation, hysteresis, the steady-state prior) and its model file
> (`pymetrix_macro/data/mvf_quarterly.model`, `templates.model_file("mvf_quarterly")`); the annual template's consensus
> equations 10-11 (`consensus=`) and the quarterly one's long-term expectations (`expectations=True`), both from series
> the user supplies; `Posterior.smoothed`, bands with parameter uncertainty; `MeasurementMap(..., constants=)`; the
> Template model dialog's `mvf_quarterly`; the help topic; and `packages/pymetrix-macro/tests/test_mvf_quarterly.py`.
> Check 3 is run in kind, on data simulated at the paper's US posterior modes, and on the paper's own public US series
> (`tests/fixtures/benes_us_2010.csv`): Table 4's revision statistic is 0.366 against HP's 1.219 (paper: 0.365 against
> 1.242; section 15, item 9). What phase 2 decided is in section 15; the owner decided items 2, 6 and 9 as recommended.
>
> **Status (6 December 2026, later).** The generic part of phase 3 is built in core: `real_time` and
> `RealTimeEstimates` (`pymetrix.real_time_study`), the `real_time` registry with the core's filters and
> unobserved-components models and the model layer's templates, fitted models and state-space systems
> (`pymetrix.models._real_time`), the dialog **Data → Statistics → Real-time output gaps…**, the help topic
> *Real-time output gaps and their revisions* and `tests/test_real_time_study.py`. What it decided is in section 14.
> Still to come in phase 3: check 5 on ALFRED and a second country's vintages, the QPM forecast-round how-to and the
> lab.
>
> **Status (6 December 2026).** Phase 1 is built: `templates.mvf(variant="annual")` (Blagrave et al. 2015), its model
> file in IRIS's syntax (`src/pymetrix/models/data/mvf_annual.model`, `templates.model_file("mvf_annual")`), the
> priors, the Template model dialog's option, `StateSpaceSystem.filter(..., se=True)`, validation checks 1 and 2
> (`tests/test_mvf.py`) and the help topic *Potential output with a multivariate filter*. The owner decided the open
> questions of section 12 as recommended (6 December 2026); the decisions phase 1 took are in section 13. Phases 2
> and 3 are not built.
>
> **Status (3 December 2026).** A proposal for the owner; nothing built. The multivariate filter and a QPM template
> belong with the macro-modelling stack, which is planned to become the `pymetrix-macro` plugin after the 0.1.0a24
> release ([plugin-split.md](plugin-split.md), group B). Until that split they sit with the model layer
> (`pymetrix.models`); the design below uses only interfaces that move with it, and section 8 lists the core
> interfaces it needs. The papers' equations, priors and results were checked against the papers on 3 December 2026
> (sections 1 and 4). Open: the questions in section 12.

**Decisions (owner, 3 December 2026).**

1. **Order:** the debt sustainability toolkit's phase 1 ([debt-sustainability.md](debt-sustainability.md)) is built
   first; the multivariate filter follows.
2. **Consensus forecasts are user-supplied only.** Consensus Economics' forecasts (growth, inflation and long-term
   inflation expectations) are proprietary: the template accepts them as the user's own data series, and nothing
   bundles, downloads or caches them — no example dataset, test fixture, help page or lab contains them. Examples and
   tests use public substitutes (the IMF's WEO projections, or the long-term expectations left unobserved).
3. The frameworks rule of the DSA note (reimplementation from published sources only, results labelled as PyMetrix's)
   applies here too: the templates follow the published papers, not any IMF course or IRIS model file.

Design note, 3 December 2026 · a scoping note: the methods central banks and the IMF use, how they map onto
pymetrix's model layer, and a staged plan · builds on the linear model layer (`pymetrix.models.linear`,
`measurement`, `estimation`, `bayes`, `bayes_nuts`), the IRIS reader (`pymetrix.models.iris`), calibration
(`pymetrix.models.calibrate`), the filters (`pymetrix.filters`, `pymetrix.statespace.UnobservedComponents`) and
real-time data (`pymetrix.vintages`). Its output feeds [debt-sustainability.md](debt-sustainability.md).

## The question

Every central bank with an inflation-targeting or forecasting framework, and every finance ministry that reports a
structural balance, needs an estimate of potential output and the output gap. Univariate filters (HP, Hamilton,
band-pass) are easy and widely criticised: their estimates at the end of the sample, the ones policy uses, are
revised heavily (Orphanides and van Norden 2002; Hamilton 2018). The IMF and many central banks instead use a
**multivariate filter** (MVF): a small semi-structural model in which the gap must also explain inflation,
unemployment and, where available, capacity utilisation, estimated with the Kalman filter. How should pymetrix
offer one, and how much of it is already there?

## Short answer

- **A ready template, not a new estimator.** The MVF is a linear state-space model with unit roots; pymetrix's model
  layer already estimates such models by maximum likelihood or posterior mode, samples their posteriors
  (Metropolis-Hastings, SMC, NUTS), reads them from IRIS files, filters them with judgement ("tunes"), decomposes the
  smoothed gap into the contributions of each observed series, and forecasts from them. So: an MVF model file in
  IRIS syntax with its priors, a `templates.mvf(...)` builder in the style of `templates.gap_model`, and a help page,
  in two published variants: the quarterly model of Benes et al. (2010; GDP, core inflation, unemployment, capacity
  utilisation, long-term inflation expectations) and the annual model of Blagrave et al. (2015; GDP, CPI inflation,
  unemployment, optionally consensus forecasts as user-supplied data). The annual one suits countries with annual
  data only, which is much of the target audience.
- **Two additions to the model layer, both generic:** standard errors of the smoothed (and filtered) model variables,
  with bands that add parameter uncertainty from posterior draws; and a **real-time study** verb: the end-point
  estimate at each date from the data available then (vintages or a truncated sample), with or without
  re-estimation, and the revision statistics of Orphanides and van Norden. Both apply to HP, Hamilton and
  unobserved-components trends too, so an MVF can be compared with them on equal terms.
- **Where it lives:** with the macro-modelling stack, so in `pymetrix.models` now and in `pymetrix-macro` after the
  split; the real-time study's generic part (any trend–cycle method on vintages) is a core interface the plugin calls.
- **Validation:** an exact check that the annual template with its inflation and unemployment blocks removed and a
  fixed variance ratio reproduces the HP filter; Benes et al.'s published US results (sample 1967Q1–2010Q2, their
  Table 3's prior and posterior modes, and Table 4's end-point revision test: mean absolute error 0.365 for the MVF
  against 1.242 for HP); a real-time revision comparison against HP on US and one other country's vintages.
- **Size:** about 23–32 developer days in three phases (section 10), phase 1 about 8–10; it starts after the DSA's
  phase 1 (decision 1).

## Conventions in this note

Facts about the two IMF papers cite their printed page, equation or table, as read on 3 December 2026 ("Benes" is
Benes et al. 2010, "Blagrave" is Blagrave et al. 2015). Other papers in section 1 are summarised from their
abstracts and catalogue records, not read in full; *(unconfirmed)* marks what was not checked against a primary
source. **Gap** marks something not provided.

## 1. The methods in use

| Method | What it is | Who uses it |
| --- | --- | --- |
| **HP filter** | trend minimising squared deviations plus λ times squared second differences; the smoothed trend of a local linear trend model with no level shock and a white-noise cycle, λ the variance ratio | everywhere, as a benchmark; the EC and OECD use it for parts of their production functions |
| **Hamilton (2018)** | the residual from regressing y(t+h) on four lags up to t | a recommended alternative to HP; disputed (Moura 2022) |
| **Unobserved components** | trend plus AR cycle plus irregular, by maximum likelihood (Clark 1987 is the classic bivariate version) | research; the cycle is model-dependent |
| **Laxton–Tetlow MVF (1992)** | an HP-type filter whose objective adds the residuals of a Phillips curve (and other relations), so the gap must also fit inflation | the Bank of Canada's original approach (Technical Report 59) |
| **Benes et al. (2010), IMF WP 10/285** | quarterly: potential with level shocks, a slowly reverting growth rate and the NAIRU's effect through a labour share; an output gap driven by its own lag and by inflation's deviation from long-term expectations; a Phillips curve in year-on-year core inflation with a unit coefficient on its lag; dynamic Okun's law; a NAIRU with hysteresis; capacity utilisation; estimated by regularised maximum likelihood (the posterior mode with truncated normal priors); the US, the euro area and ten other countries (section 4) | the IMF's MVF; central banks running IRIS-based forecasting systems |
| **Blagrave et al. (2015), IMF WP 15/79** | annual and simpler: GDP, CPI inflation and unemployment; a forward- and backward-looking Phillips curve; consensus forecasts of growth (five years) and inflation (one year) as observations of the model's future values, with estimated errors; 16 countries (section 4) | IMF desks |
| **Alichi et al. (2017, 2019)** | the US version with capacity utilisation; then labour-market hysteresis | IMF |
| **Production function (EC, OECD)** | Cobb–Douglas: potential from trend total factor productivity, the capital stock and potential labour (trend participation, hours and population, and the NAWRU/NAIRU from a Phillips curve by the Kalman filter) (Havik et al. 2014; Chalaux and Guillemette 2019) | the European Commission's fiscal surveillance (structural balances); the OECD |

Read in the papers: Benes's and Blagrave's equations, estimation methods, priors and results (section 4). From
abstracts and catalogue records only: Alichi et al. 2017's capacity utilisation and 2019's hysteresis; Orphanides and
van Norden's finding that end-of-sample trend estimates are the main problem and that multivariate methods using
inflation were not more reliable in their sample; the EC's and OECD's production-function methods.

The MVF's identifying idea is the same in all versions: a gap that does not move inflation (or unemployment) in the
way the model says is less believable, so the data on inflation and the labour market pull the gap toward values
consistent with them. Orphanides and van Norden's result is the reason to build the real-time study into the plan
rather than assume the MVF does better.

## 2. What pymetrix has (read from the code, 3 December 2026)

| Need | Where | Status |
| --- | --- | --- |
| HP (two-sided and one-sided "real-time"), Hamilton, Baxter–King, Christiano–Fitzgerald, moving average | `pymetrix.filters` (`HP(one_sided=True)`, `Hamilton`, ...) | exists |
| Unobserved components (local level, random walk with drift, local linear trend, smooth trend; AR cycle; irregular), smoothed and filtered states with `_se` | `pymetrix.statespace.UnobservedComponents`, `StateSpace` | exists |
| Linear models with unit roots (trends kept as in IRIS), diffuse initial states, deterministic trends | `models/linear.py` (unit roots counted as stable), `StateSpaceSystem`, `!dtrends` | exists |
| Balanced-growth steady states (levels as logs times 100) | `models/growth.py` (`steady_state(growth=True)`) | exists |
| Estimation: ML or posterior mode through the Kalman filter, analytic gradient, `diffuse_terms` | `Model.estimate`, `Template.estimate`, `FittedModel` | exists |
| Posterior sampling | `FittedModel.mcmc`, `.smc`, NUTS (`models/bayes.py`, `bayes_nuts.py`); `Posterior.forecast` (states drawn under each parameter draw) | exists |
| IRIS and QPM-toolkit model files: transition and measurement equations, `std_` shock sizes, `!log_variables`, `!dtrends`, `!reporting_equations`, `!parameter-values` | `read_iris` (`models/iris.py`) | exists |
| Judgement in the filter: exact or soft tunes on any model variable | `StateSpaceSystem.filter(data, tunes=, tune_sd=)` | exists |
| What moved the gap: data contributions to smoothed variables and forecasts | `FittedModel.contributions(horizon=, data=)`; shock decompositions `FittedModel.decompose()` | exists |
| Calibration of the steady state to targets (FINEX's first stage) | `Model.calibrate` (`models/calibrate.py`) | exists |
| A small QPM-style gap model | `templates.gap_model` (Berg, Karam and Laxton 2006: gap, inflation, policy rate, real rate; the gap unobserved; potential not modelled) | exists |
| The open-economy QPM | `templates.qpm` (Berg, Karam and Laxton 2006, small open economy, with trends and levels on a balanced growth path; its trend block is `l_gdp_bar`, `g_bar`, `rr_bar`, `z_bar`, `dz_bar` and `pi_tar`, the names the MVF's output block should use; `open=False` for the closed economy) | exists (December 2026) |
| Vintages: ALFRED, SDMX and World Bank vintages; `VintageTable.as_of`, `first_release`, `triangle`; `revision_analysis`; `backtest(vintages=)` | `pymetrix.vintages`, `pymetrix.forecasting` | exists |
| Standard errors of a linearised model's smoothed variables | `StateSpaceSystem.filter(..., se=True)` adds `<variable>_se` | exists (phase 1, December 2026) |
| Bands on smoothed states from posterior draws (parameter uncertainty) | not found in `models/bayes.py` | **gap** |
| End-point estimates over successive sample ends (real-time or quasi-real-time), with revision statistics, for any trend method | `real_time`, `RealTimeEstimates` (`pymetrix.real_time_study`) | exists (phase 3, December 2026) |

## 3. Template or dedicated estimator

**Option A, a template on the model layer.** The MVF is written as model equations (or an IRIS file), with priors on
`Param`s; `Model.estimate` gives the posterior mode, `mcmc` the posterior, `system().filter` the smoothed gap with
tunes, `contributions` the data's contributions, `Posterior.forecast` the forecast. Everything the IMF's MVF users do
in IRIS maps onto an existing verb; the model is visible and editable as equations; nothing new to validate except
the template.

**Option B, a dedicated `MVF` estimator** with its own arguments (`inflation=`, `unemployment=`, `capacity=`) and
results. Easier to discover; but it duplicates the model layer's estimation, filtering and sampling, hides the
equations users want to change (adding hysteresis, or a country's specific relation), and needs its own validation.

**Recommendation: A**, with a thin builder so it is easy to find: `templates.mvf(variant="annual" | "quarterly",
capacity=False, expectations=None, consensus=None, **params)` returns a `Template` (model, measurement map, shock
sizes, priors, steady-state guess); `variant="annual"` is Blagrave's model and `"quarterly"` Benes's. The same models
ship as `mvf_annual.model` and `mvf_quarterly.model` in IRIS syntax, read by `read_iris`, so IRIS users see the files
they know; both are written from the papers' equations. A dialog, **Model ▸ Template model ▸ Multivariate filter**, exists already as the Template model
dialog; it gets the new template and its options.

## 4. The templates

### Annual: Blagrave et al. (2015)

Blagrave's model (section III, equations 1–11, pp. 6–9), in logs times 100, annual:

```text
y      = Y - Y_bar                                         (1)  output gap
Y_bar  = Y_bar[-1] + G + e_ybar                            (2)  potential: level shocks
G      = theta*G_ss + (1 - theta)*G[-1] + e_g              (3)  potential growth, reverting to G_ss
y      = phi*y[-1] + e_y                                   (4)  the gap: demand shocks
pi     = lambda*pi[+1] + (1 - lambda)*pi[-1] + beta*y + e_pi    (5)  Phillips curve
U_bar  = tau4*U_ss + (1 - tau4)*U_bar[-1] + gU + e_ubar    (6)  NAIRU
gU     = (1 - tau3)*gU[-1] + e_gu                          (7)  NAIRU trend
u      = tau2*u[-1] + tau1*y + e_u                         (8)  Okun's law
u      = U_bar - U                                         (9)  unemployment gap
pi_c(t+j)     = pi(t+j) + e_pic,      j = 0, 1             (10) consensus inflation (optional)
growth_c(t+j) = growth(t+j) + e_growthc,  j = 0, ..., 5    (11) consensus growth (optional)
```

Observed: real GDP growth, CPI inflation and the unemployment rate (p. 6). Equations 10–11 add consensus forecasts
for the years after the sample's end as observations of the model's future values, with error variances estimated,
so they "influence, but not completely override" the model's expectations at the end of the sample (pp. 8–9). In
pymetrix they are extra observables present only in the forecast years, with measurement errors whose standard
deviations are estimated parameters — a measurement map does this now; soft filter tunes (fixed standard
deviations) are the alternative when the errors are not estimated. Under decision 2 the series are the user's own;
the template's examples use none, or WEO projections as a public stand-in. Estimation is regularised maximum
likelihood (footnote 7, p. 6), with priors and posteriors for Brazil and Canada in Appendix Table B1; their prior for
advanced economies is that about a third of output shocks are to potential and two-thirds to the gap (footnote 9,
p. 9).

### Quarterly: Benes et al. (2010)

Benes's model (section II, equations 1–15, pp. 6–12), quarterly, with gaps defined as y = 100 log(Y/Y_bar), u = U_bar
− U and c = C − C_bar (equations 1–3):

```text
pi4    = pi4[-1] + beta*y + omega*(y - y[-1]) + e_pi4                        (4)  year-on-year core inflation
u      = phi1*u[-1] + phi2*y + e_u                                           (5)  dynamic Okun's law
c      = kappa1*c[-1] + kappa2*y + e_c                                       (6)  capacity utilisation gap
U_bar  = U_bar[-1] + GU - (omega_u/100)*y[-1] - (lambda/100)*(U_bar[-1] - U_ss) + e_ubar   (7)  NAIRU, with hysteresis
GU     = (1 - alpha)*GU[-1] + e_gu                                           (8)
Y_bar  = Y_bar[-1] - theta*(U_bar - U_bar[-1]) - (1 - theta)*(U_bar[-1] - U_bar[-20])/19 + GY/4 + e_ybar   (9)
GY     = tau*GY_ss + (1 - tau)*GY[-1] + e_gy                                 (10) potential growth
C_bar  = C_bar[-1] + GC + e_cbar;   GC = (1 - delta)*GC[-1] + e_gc           (11), (12)
pi4_LTE = pi4_LTE[-1] + e_lte                                                (13) long-term inflation expectations
y      = rho1*y[-1] - (rho2/100)*(pi4[-1] - pi4_LTE[-1]) + e_y               (14) the output gap
4*(Y_bar - Y_bar[-1]) = GY_ss + e_ss                                         (15) "steady-state prior"
```

(The paper's symbol for the NAIRU's response to the gap in (7) is ω, the same letter as the speed-limit term in (4);
the template names them `omega_u` and `omega`.) θ in (9) is the labour share (0.70 for the US), so a permanent rise
in the NAIRU lowers potential by θ per cent at once and by 1 per cent in the long run (p. 9). Equation 15 is a
measurement equation whose error's standard deviation is set to the standard deviation of actual GDP growth divided
by 3 (p. 12). Observed for the US (Table 2, p. 24): real GDP, manufacturing capacity utilisation, year-on-year core
CPI inflation, the unemployment rate, and long-term inflation expectations from Consensus Economics — the last
proprietary, so under decision 2 a user-supplied series; without it, π4_LTE is left unobserved (a random walk the
filter estimates). Estimation is regularised maximum likelihood (Ljung 1999): the log likelihood less a quadratic
penalty, which is the posterior mode with normal priors truncated to bounds, the dispersions read as the priors'
standard deviations (p. 11 and the appendix, pp. 19–20). Table 1 (p. 23) gives steady-state priors by country (the US:
labour share 0.70, G_ss 2.14, U_ss 5.80); Table 3 (p. 25) the US priors and posterior modes for every parameter and
shock. The US sample is 1967Q1–2010Q2 (p. 12).

### Both

In pymetrix each template is a `Model` with `Param`s carrying normal priors and bounds, so `Model.estimate` gives
exactly the papers' regularised maximum likelihood estimate (the posterior mode), and `mcmc`, `smc` or NUTS go
further than the papers did. The steady-state values can be set from data averages with `Model.calibrate`.

Results are the model layer's: `FittedModel` (posterior mode, with provenance), `Posterior`, the smoothed gap and
potential (from `system().filter`), `contributions` ("what moved the gap this quarter": GDP, inflation,
unemployment, the tunes) and the forecast. A `summary()` of the template's fit adds the latest gap with its band,
potential growth and the NAIRU.

## 5. Uncertainty

Two sources, both needed for an honest gap band:

- **Filter uncertainty at given parameters:** the smoother's state variances, mapped to model variables (the
  generic `StateSpace` already reports `_se` columns; the linearised model's `filter` should too). A model-layer
  change: `filter(..., se=True)` adds `<variable>_se`.
- **Parameter uncertainty:** smoothed paths under posterior draws (or a simulation smoother's draws of the states
  under each parameter draw, which gives both sources together; Durbin and Koopman 2002). A `Posterior.smoothed(
  draws=, coverage=, seed=, workers=)` returning bands by period, using the conventions' names, and a fan chart of the
  gap's history and forecast through `figures.Fan`.

## 6. Real-time evaluation

The MVF's claim is smaller end-point revisions, so the evaluation that matters is the revision of the latest gap as
data arrive. A generic verb, `real_time(method, data, ends, vintages=None, reestimate=False)`, for any trend–cycle
method (an `HP`, a `Hamilton`, an `UnobservedComponents`, a fitted model), gives a `RealTimeEstimates` result:

- for each end date: the data as of then (`VintageTable.as_of` when `vintages` are given: **real time**; the latest
  data cut at the end date otherwise: **quasi-real time**), the method run (re-estimated if `reestimate`; else the
  parameters held, which isolates the filter's own end-point revisions), and the gap at the end date kept;
- the final estimate (the method on the full latest data), and the revision statistics Orphanides and van Norden
  report: the mean and standard deviation of final less real-time, the correlation between them, the noise-to-signal
  ratio, and the share of quarters where the sign differs;
- views: the real-time against final gaps, the revisions, and a table comparing methods side by side
  (`compare(...)`).

Its generic part (methods from core's filters, vintages) is core; the model branch is called through an interface
the model layer implements (`FittedModel.refilter(data)` or `refit(data)`), so after the split the plugin
registers it (section 8). `workers` runs the end dates in processes.

Benes's own revision test (section III.C.2, p. 13, and Table 4, p. 26) is the quasi-real-time kind: the model is run
recursively on the 2010 vintage cut at each end date, ignoring revisions to earlier data (footnote 12), and the
end-point gaps are compared with the full-sample ones. `real_time(..., vintages=None)` reproduces that design;
with vintages it adds the data revisions Orphanides and van Norden showed matter.

## 7. How it feeds the DSA and a QPM workflow

- **Cyclically adjusted balances** (in `pymetrix-fiscal`, the DSA's plugin): CAPB = pb − ε · gap, with ε the budget's
  semi-elasticity to the output gap (as the EC's and OECD's methods and Escolano 2010 set out). The MVF gives the gap
  and its band; the fiscal plugin takes any gap series, so it does not depend on the macro plugin.
- **Growth paths for the DSA:** potential growth and the projected closing of the gap give the DSA's real growth
  assumption; posterior draws of potential growth can be the growth shocks of a stochastic DSA (shocks given as a
  `Solution` with draws, [debt-sustainability.md](debt-sustainability.md) section 5).
- **A QPM-style forecasting round:** the MVF's smoothed gap and potential growth are the starting point of a gap
  model's forecast (Berg, Karam and Laxton 2006). A **QPM template** — the MVF's output block with the gap model's
  Phillips curve, policy rule, exchange-rate (UIP) block and foreign variables, written as one IRIS-style file —
  filtered with tunes, forecast with `Scenario`s, and kept as a `ForecastRound` in a `ForecastStore`, is the natural
  next template; it is the same machinery and belongs in the same plugin. A how-to page joins the two: filter,
  read the contributions, forecast, publish the round.
  *Since landed:* `templates.qpm` and the how-to page *Build a QPM forecast for a small open economy*; its trends
  (potential output `l_gdp_bar` and growth `g_bar`, the equilibrium real rate `rr_bar`) are the block the MVF will
  supply, and the MVF's quarterly variant should keep those names and units (100*log, percent a year).

## 8. Where it lives and the interfaces it needs

Until the split, the templates, model files and the uncertainty methods are in `pymetrix.models` (`templates.py`,
`models/data/mvf_annual.model` and `mvf_quarterly.model`, `bayes.py`); after it, in `pymetrix-macro`, which will hold the model layer. They use
only the model layer's own objects, so they move with it. The core interfaces they rely on, which the split must keep
or expose through `pymetrix.extension`:

1. the filters (`pymetrix.filters`), vintages (`pymetrix.vintages`: `VintageTable`, `as_of`) and `backtest`, which
   stay in core (stable modules or extension exports);
2. `pymetrix.statespace` (already in `extension.STABLE`): the Kalman filter and smoother the model layer uses;
3. the **real-time study**: core holds `real_time` and `RealTimeEstimates`, with a registry so a plugin can say how
   its results re-run on other data (`register("real_time", FittedModel, refilter)`), as views are registered now;
4. `figures.Fan`, `Report`, provenance and `run_draws` (the last via `extension`, as the DSA note also asks).

## 9. Validation

1. **HP as a special case (formula, exact).** Blagrave's equations 1–4 with θ = 0, no level shock in potential and
   φ = 0 are the HP filter's state-space form, λ the ratio of the gap's variance to that of the growth shock; with
   λ = 1600 the smoothed potential must equal `HP(1600)`'s trend to 1e-8 on `sample_macro` (with the exact diffuse
   initialisation).
2. **Recovery.** Data simulated from the template at known parameters: the posterior mode recovers them within
   their posterior bands over 100 replications; the smoothed gap's coverage at 90% is close to 90%.
3. **Published: Benes et al. (2010) on US data.** The sample 1967Q1–2010Q2 (p. 12) with the series of their
   Table 2 from ALFRED as of their paper (December 2010): GDP, capacity utilisation, core CPI and unemployment are
   public; their long-term expectations are Consensus Economics' and so, under decision 2, are left out of the
   published test (π4_LTE unobserved) and run only by a user who holds them. With their posterior modes (Table 3,
   p. 25) held fixed, the smoothed gap compared with their figures at stated dates, with a stated tolerance; then
   estimation with their priors (Table 3) against their posterior modes; then their Table 4 revision test (end-point
   mean absolute error 0.365 for the MVF, 1.242 for HP with λ = 1600), reproduced in kind rather than to the digit,
   since the expectations series differs. Blagrave's model is checked on a country whose data are public, without
   the consensus equations (their Figure 2 shows the gap with each block added, so the GDP-and-inflation variant can
   be compared), with the consensus equations tested on synthetic data.
4. **Other package.** No MVF model file with published output was found from the IMF or the IRIS project; the
   templates are written from the papers (decision 3). IRIS was described as BSD-licensed in its 2013 manual; its
   current licence was not checked *(unconfirmed)*, and it is not needed.
5. **Real-time comparison.** `real_time` for HP, Hamilton, UC and the MVF on US GDP vintages from ALFRED (1990s
   onward) and on one other country's vintages (OECD or national, via SDMX): the revision statistics reported side by
   side as a documented example, not as a pass/fail test, since the ranking is an empirical question.

## 10. Phases and size

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 1 | `templates.mvf(variant="annual")` (Blagrave) and its model file; priors; the Template model dialog's option; `filter(..., se=True)`; checks 1 and 2; help page | 700 | 8–10 |
| 2 | `variant="quarterly"` (Benes, with capacity utilisation, hysteresis and the steady-state prior); `Posterior.smoothed` bands; user-supplied consensus and expectations series; check 3 | 700 | 7–10 |
| 3 | `real_time` and `RealTimeEstimates` with the registry; check 5; the QPM template and the forecast-round how-to; the lab | 900 | 8–12 |
| **Total** | | **about 2,300** | **about 23–32** |

Decided: the multivariate filter starts after DSA phase 1 (decision 1).

A production-function template (EC/OECD style: Cobb–Douglas, trend TFP, NAWRU from a Kalman-filtered Phillips
curve) would be a fourth phase of about 8–12 days; the EC's own software was not found to be open and its
licence is not known, so a reimplementation from Havik et al. (2014) would be checked against published EC output
gaps only approximately.

## 11. How-to page and teaching lab

- **How-to (`estimate-potential-output.md`):** load annual (or quarterly) GDP, inflation and unemployment from public
  sources; make the MVF template;
  estimate; read the gap with its band and the contributions; add a tune for the latest quarter; compare with HP and
  Hamilton; run the real-time study.
- **Lab:** (1) HP's end-point problem, by re-running HP on truncated samples; (2) the MVF with output alone equals HP
  (check 1) — what each added observable changes; (3) the role of the variance-ratio prior; (4) real-time revisions
  of HP against the MVF; (5) the gap's effect on a cyclically adjusted balance (with the fiscal plugin).

## 12. Open questions for the owner

*Decided (3 December 2026):* the filter follows DSA phase 1; consensus forecasts are user-supplied only, nothing
bundled or downloaded (the Decisions block at the top). *Decided (6 December 2026), each as recommended:* 1. a
template (A) with a builder and a model file; 2. phase 1 before the `pymetrix-macro` split, in `pymetrix.models`; 3.
the real-time study in core (phase 3); 4. the euro area through ECB data as the second country (later phases); 5.
the annual variant first (phase 1); 6. no production-function template. The questions as they were put:

1. **Template (A) or dedicated estimator (B)?** *Recommendation:* A, with the builder and the IRIS file.
2. **Build before or after the `pymetrix-macro` split?** *Recommendation:* phase 1 before (it is small and lives in
   `models/` like the other templates), phases 2 and 3 after, so their interfaces are designed for the plugin.
3. **The real-time study in core?** *Recommendation:* yes: it serves HP, Hamilton and UC in core, and the model
   layer registers into it.
4. **Which second country** for validation and the lab, with public vintages? *Recommendation:* one the users work
   on, if the owner knows one with vintages in an SDMX service; otherwise the euro area through ECB data.
5. **The annual variant first?** *Recommendation:* yes (phase 1): annual data are what most of the target countries
   have, and Blagrave's model is smaller; the quarterly variant follows in phase 2.
6. **A production-function template** (phase 4): wanted for the fiscal side (structural balances, EC-style) or left
   until a user asks? *Recommendation:* until a user asks.

## 13. Phase 1 as built (6 December 2026)

What phase 1 decided that the note left open, or did differently. The owner accepted all of it (6 December 2026):
the new start stays the default for every linearised model with unit roots, not an option for the multivariate
filter only, and the priors' dispersions and the Phillips curve's shock size below stand.

1. **Values from the paper's appendix.** Blagrave's Table B1 (p. 24) gives the priors' centres only, the same for
   every country: beta 0.25, lambda 0.25, phi 0.6, theta 0.1, tau1 and tau2 "0.1-0.3" (0.2 taken); Table B2 (p. 25)
   calibrates tau3 = tau4 = 0.1 and the shock sizes (advanced economies as ranges, of which the template takes the
   middle; emerging markets as single values, `emerging=True`). The priors' dispersions are pymetrix's (normal,
   truncated to the bounds: 0.05 for theta, 0.1 for the rest), as is the Phillips curve's shock size, which neither
   table gives (1.0, estimated, with an inverse-gamma prior). `estimate()` frees what Table B1 estimates plus that
   shock size, and keeps Table B2's calibration, through a new `Template.estimated`.
2. **lambda below 1/2.** With lambda at or above 1/2 the Phillips curve's solution is not unique (its roots are 1 and
   (1 - lambda)/lambda); every posterior in Table B1 is below 0.45. The bound is (0, 0.5).
3. **GDP observed as its level** (100*log), where the paper says growth: the same information plus the first year's
   level, which potential output's level needs; `dl_gdp` reports growth.
4. **The exact diffuse start had to change** for check 1 to hold. The model layer started every state diffuse when a
   model had a unit root, in the first period: the gap's first value was then unknown rather than drawn from its
   distribution, and `l_gdp = l_gdp_bar + y_gap` made GDP a diffuse state of its own, so the first year was lost and
   the smoothed potential differed from HP's trend by about 0.1 at the start. Now the states a unit root reaches start
   diffuse, the others from their stationary distribution, in the period before the data. This applies to every
   linearised model with unit roots (the QPM's likelihood on its example data moves from -581.02 to -586.42; the
   change is in the changelog's Changed results). With it the smoothed potential equals `hp_trend` to about 1e-10.
5. **Two bugs found on the way**, both in the growth path machinery and fixed: the steady-state solver's last step
   could carry an undetermined level (inflation) to 1e16 when rounding left its coefficients summing to 1e-17 (the
   likelihood then jumped and no standard errors came out); and a variable named like another plus a suffix
   (`L_GDP_GAP` beside `L_GDP`) was taken for its lag and given its trend.
6. **The model file** ships in `src/pymetrix/models/data/` (the existing templates ship none; the QPM's IRIS file is a
   test fixture), with Table B2's shock names, and `templates.model_file(name)` gives its path. The test reads it back
   and compares it with the template.
7. **Check 2 as run:** filter uncertainty at the true parameters over 100 samples of 40 years (every run; coverage
   90-91%), and the posterior mode over 100 samples of 60 years (marked slow, about five minutes): interval coverage
   93-100% (the priors are centred at the truth, so above nominal), the gap's band at the estimates 89%.
8. **Not in phase 1:** the consensus equations 10-11 (phase 2, with user-supplied series), `Posterior.smoothed`
   bands from parameter draws (phase 2), the quarterly variant (phase 2).

## 14. Phase 3's real-time study as built (6 December 2026)

What the generic part of phase 3 decided that sections 6 and 8 left open, or did differently.

1. **Where:** `pymetrix.real_time_study` (`real_time`, `RealTimeEstimates`, exported from `pymetrix`); the module is
   not named `real_time`, so that the function and the module do not share a name. The signature is section 6's plus
   `variable=` (the series a filter decomposes), `gap=` (the model variable or state that is the gap; `y_gap` and
   `cycle` by default) and `label=`.
2. **The registry** is a new group, `real_time`, in `plugins.GROUPS`. `plugins.register` takes one object per entry,
   so a registration is a `RealTimeMethod(cls, refilter, hold=None, describe=None, held=..., reestimates=True)`,
   made by `register_real_time(cls, refilter, hold=None, ...)`; section 8's `register("real_time", FittedModel,
   refilter)` reads `register_real_time(FittedModel, refilter)`. `refilter(method, data, run)` returns the gap by
   period (`run` a `RealTimeRun`: variable, gap, reestimate); `hold(method, data, run)`, when given, fixes the
   parameters on the full latest data first. The most specific class registered wins, and among registrations of one
   class the latest (a plugin's over the core's). These names are not yet in `pymetrix.extension`: exposing them,
   with the minor version that goes with it, belongs to the `pymetrix-macro` split, when a plugin first needs them.
3. **The model layer registers from its own module,** `pymetrix/models/_real_time.py`, imported by
   `pymetrix/models/__init__.py`, so the split moves it with the layer: a `Template` runs at its own values or is
   estimated again at each end (`reestimate=True`); a `FittedModel` runs its state-space form at its estimates from
   the first period it was estimated on; a `StateSpaceSystem` runs as it is. **TODO (split):** re-estimating a
   `FittedModel` is refused (`NotSupportedError`, pointing to its template): a fit does not keep every option it was
   estimated with (growth trends, regimes, the filter's start, priors' bounds), so there is no clean `refit(data)`
   yet; a `FittedModel.refit(data)` that does would register as `reestimates=True`.
4. **"Held" parameters:** an `UnobservedComponents` specification is estimated once, on the full latest data, and
   held; a fitted state-space model or model keeps its estimates; a template its own values. The filters have none to
   hold and run in full at each end, Hamilton's regression included (holding its coefficients at the full-sample
   values would make its quasi-real-time revisions zero by construction). Each result's provenance says which.
5. **The day of each real-time estimate:** the day the end period's figures first came out (the latest first-release
   date of that period across the vintaged series), each vintaged series as it stood that day, then cut at the end
   period; series derived from them are recomputed from the vintage, and every derived series from the cut data. An
   end not yet published in the vintages has no real-time estimate and is left out of the statistics.
6. **The statistics,** from Orphanides and van Norden (2002) as section 1 summarises them, not checked against the
   paper's tables: the mean, standard deviation (n - 1), root mean square, smallest and largest revision; the
   correlation of the real-time and final estimates; the noise-to-signal ratio in two forms, the standard deviation
   of the revisions and their root mean square, each over the standard deviation of the final estimates (which of the
   two the paper tabulates is to be confirmed); the share of ends with opposite signs (a zero is not opposite).
7. **Band-pass:** Christiano-Fitzgerald works at the end of the sample; Baxter-King and a centred moving average lose
   their last periods, so they give no real-time estimate and are refused with that reason.
8. **Validation as run** (`tests/test_real_time_study.py`): quasi-real-time HP on `sample_macro` equals HP on the data
   cut at 2015Q1 and 2020Q2 (1e-10); the statistics by hand on four pairs; with four synthetic vintages of GDP, each
   end sees only the vintage published on its first-release day and no later period, and HP on it by hand; check 1
   in real time (the MVF reduced to HP gives HP's real-time and final gaps, 1e-8); held and re-estimated parameters
   for the MVF and UC; `workers=2` the same estimates; the dialog's call and a recorded script replayed. Check 5 (US
   vintages from ALFRED and a second country's) is not run: it needs a FRED key and the network, and is a documented
   example rather than a test.

## 15. Phase 2 as built (8 December 2026)

What phase 2 decided that sections 4, 5 and 9 left open, or did differently. *Decided (owner, 8 December 2026):* items 2, 6 and 9 as recommended: a measurement error for each consensus horizon, `ss_prior_sd=1.0` by default, and the public US series shipped as a test fixture so check 3 runs in CI (item 9 says what it gives).

1. **The consensus equations observe the model's expectations.** Blagrave's equations 10-11 (pp. 8-9) relate the
   consensus forecasts to "the model-consistent forward expectation" of growth and inflation, made at any given time,
   so the forecast made in year t of year t + j is an observation in year t of E_t x(t+j), not (as section 4 put it) an
   observation in year t + j of x(t+j). The template defines the expectations as variables with leads
   (`growth_e1 = growth[+1]`, `growth_e2 = growth_e1[+1]`, ...), which the rational-expectations solution makes exact
   expectations, and observes them: `obs_growth_c0` to `obs_growth_c5` and `obs_pi_c0`, `obs_pi_c1`, the user's columns,
   blank where there is no forecast (with only the latest round, every year but the last). A test checks that the
   response of `growth_e<j>` in quarter h is that of growth in h + j; on synthetic data, forecasts that are the true
   expectations plus noise of 0.3 cut the last year's gap error (root mean square over 50 samples) from 0.83 to 0.28,
   and errors made huge give the filter without them, to 1e-6.
2. **One error size per horizon (owner).** The paper has one error for each variable (`e_pic` for inflation,
   `e_growthc` for growth). pymetrix's measurement errors are one per observed series and cannot yet be tied, so each
   horizon has its own, all estimated (eight for both variables), with pymetrix's priors (the paper gives none):
   normal, truncated at zero, mode 1.0 and dispersion 0.5 for growth, 0.5 and 0.25 for inflation. With a single round
   of forecasts the data say little about them and the priors decide. *Recommendation:* keep this, or add tied
   measurement errors to the model layer (a small generic change) so the paper's two sizes can be estimated.
3. **The quarterly template.** Equations 1-15 as section 4 has them, with one correction: the paper writes the speed
   limit in (4) as capital Omega and the hysteresis in (7) as small omega (p. 7, p. 8 and Table 3), not the same
   letter; the template's `omega` and `omega_u` are those two. Defaults: Table 3's prior modes and Table 1's US steady
   states and labour share; every parameter and shock size of Table 3 is estimated, with normal priors whose standard
   deviations are Table 3's dispersions (the appendix's p = 1), truncated to bounds that are pymetrix's (the paper
   gives none): (0, 1) for the persistence and speed parameters, (0, 100) for `lambda_` (so the NAIRU's coefficient on
   its lag, 1 - lambda_/100, stays in (0, 1)), (0, 100) for `u_ss`, non-negative for the rest and for the shock sizes.
   Variable names follow the QPM's (`l_gdp`, `l_gdp_bar`, `y_gap`, `g_bar` in percent a year), as section 7 asks;
   `pi4`, `pi4_lte`, `u`, `u_bar`, `c`, `c_bar` and their gaps are the paper's others. `capacity=False`,
   `inflation=False` and `unemployment=False` leave blocks out.
4. **The steady-state prior** (eq. 15) is an observed series known to be 0 in every quarter, `prior_g_bar`, observing
   `dl_gdp_bar_dev = 4*(l_gdp_bar - l_gdp_bar[-1]) - g_ss`, so the data need not hold it and `g_ss` can be estimated
   with it (Table 3 estimates it). That needed a generic addition to the measurement map, `constants=`: observed
   series whose value is known in every period. In the model file it is IRIS's usual form, a measurement equation whose
   data the user fills with `SS_G`, with a measurement shock.
5. **API.** `mvf()` keeps its call ID and its positional order; the parameters the variants share by name (`theta`,
   `beta`, `lambda_`, `g_ss`, `u_ss`) mean different things in the two papers, so their defaults are now None, the
   variant's own; a parameter of the other variant is refused with the list of the variant's. New keywords after
   `shock_sd`: `capacity`, `expectations`, `consensus`, `ss_prior_sd`, and the quarterly parameters. The dialog keeps its
   ID and gains the choice `mvf_quarterly` (the same call with `variant="quarterly"`); switches typed as 0 or 1 are
   recorded as booleans, and `consensus=1` as `consensus="both"`.
6. **`ss_prior_sd` defaults to 1.0 (owner).** The paper sets the prior's error to the standard deviation of GDP growth
   (percent a year) over 3, which depends on the data; a template is built before them. 1.0 is roughly the US value
   (quarterly growth at an annual rate has a standard deviation of about 3 to 3.5 over 1967-2010; from memory, not
   checked against the data). *Recommendation:* keep the
   number and say in the docstring how to set it (done); the alternative, working it out at `estimate(data)`, would make
   the template's model depend on the data it is fitted to.
7. **`Posterior.smoothed(draws=, coverage=, data=, span=, variables=, filter_uncertainty=, workers=)`** returns a
   `Dataset` with each variable's median and `{variable}_lo<pct>`/`_hi<pct>` bands (30, 60 and 90 per cent by default),
   the names `Solution.bands` and fan charts use (`figures.Fan.from_frame`). At each posterior draw (spread over the
   chains, as `irf` takes them) the model is solved and smoothed with `se=True`; the bands are quantiles of the mixture
   of the draws' normal distributions, worked out exactly (bisection on the mixture's distribution function) rather
   than by drawing states with a simulation smoother: in each period the two have the same distribution, and the
   mixture needs no random numbers, so section 5's `seed=` is not needed and was left out. `filter_uncertainty=False`
   keeps the spread of the smoothed means alone. `workers` splits the draws over processes through the extension's
   `run_in_processes` (the same numbers in any number of processes). Refused for fits with regimes, OccBin or the
   particle filter. No new core interface was needed: the extension API stays at 1.16.
8. **Check 3 in kind, on simulated data** (`test_mvf_quarterly.py`), at Table 3's posterior modes over 174 quarters
   (1967Q1-2010Q2): the 90% filter bands cover the true gap, potential output, NAIRU and equilibrium capacity
   utilisation 89.2%, 89.2%, 90.0% and 89.3% of the time (40 samples, without the steady-state prior, which is a belief
   added to the data rather than part of the process that made them); the posterior mode from Table 3's priors is at
   least as high as at the truth, and its smoothed gap correlates 0.72 with the true one (one sample; marked slow);
   Table 4's quasi-real-time revision test (ends 1980Q1-2010Q2, parameters held) gives a mean absolute end-point
   revision of 0.71, 0.85 and 0.83 for the MVF against 1.09, 1.96 and 1.93 for HP(1600) in three samples (the paper:
   0.365 against 1.242 on US data). The paper's statement that a permanent one-point rise in the NAIRU lowers potential
   by theta at once and by one per cent after 19 more quarters (p. 9) holds to 1e-10.
9. **Check 3 on the paper's US data has not been run (owner).** The public series (GDPC1, CPILFESL, UNRATE and CUMFNS
   from ALFRED, as of December 2010) could not be fetched from the session that built phase 2: its network policy
   refused ALFRED. The test is written and skips unless `PYMETRIX_BENES_US` names a CSV of the observed series (its
   docstring says how to make it): at Table 3's posterior modes, with the long-term expectations unobserved, it compares
   the gap's troughs with the paper's text (about -1.5 in 2001 and -5 in 2009, pp. 14-15, within 1 and 1.5 points), the
   NAIRU's 2001 trough (about 5, p. 16, within 0.75) and Table 4's revision test (the MVF below HP). Its tolerances are
   untried on real data. Estimation against Table 3's posterior modes on the real data, and Blagrave's Figure 2
   comparison on a country with public data, are not written. *Recommendation:* ship the four public US series as a test
   fixture (they are US government data, public domain), fetched once by a script, as the phase-3 work ships its
   vintages, so check 3 runs in CI; the expectations series stays out (decision 2).

   *Done (8 December 2026):* `scripts/make_benes_us.py` fetched GDPC1, CPILFESL and UNRATE as of 6 December 2010 and
   CUMFNS as of 15 May 2014 (the earliest vintage ALFRED keeps of it) from ALFRED's public download, and wrote
   `tests/fixtures/benes_us_2010.csv` (1967Q1-2010Q2); `test_check_3_on_the_papers_us_data` now reads it by default.
   At Table 3's posterior modes, with the expectations unobserved and `ss_prior_sd` at the data's sd(growth)/3 (1.14,
   which bears out item 6's default of 1.0): the gap's 2001 trough is -1.42 (paper: about -1.5), its 2009 trough
   -5.21 (about -5), the NAIRU's 2000-02 trough 5.09 (about 5), and Table 4's mean absolute end-point revision from
   1980Q1 is 0.366 for the MVF against 1.219 for HP(1600) (paper: 0.365 against 1.242). Estimation on these data, and
   Blagrave's Figure 2 comparison, are still not written.

## 16. Phase 3 completed (8 December 2026)

What the rest of phase 3 built and decided that sections 6, 7, 9 and 11 left open. Phase 2 (the quarterly variant,
`Posterior.smoothed` bands, consensus series) was built separately and is not described here.

1. **Check 5's design.** The real-time study on real GDP's vintages, ends 1995 onward, in real time (the vintages) and
   in quasi-real time (the latest data cut at each end), their difference being what data revisions add to each
   method's own end-point revisions. Quarterly, on 100*log GDP: HP (lambda 1600), Hamilton (h = 8, p = 4), a
   smooth trend with an AR(2) cycle (estimated once on the latest data, then held) and, since 8 December 2026 (owner),
   the quarterly multivariate filter (section 15) on GDP, headline CPI inflation year on year and unemployment, without
   capacity utilisation (no euro-area series in the fixtures) and with the long-term expectations unobserved, held at
   Table 3's prior modes with `g_ss` and `u_ss` the latest data's averages and `ss_prior_sd` sd(growth)/3, as the
   paper sets it. Annual (years averaged from complete quarters, a year first out with its fourth quarter): HP
   (lambda 100), Hamilton (h = 2, p = 2) and the annual multivariate filter on GDP, CPI inflation and unemployment,
   held at its priors' modes with `g_ss` and `u_ss` the latest data's averages. Only GDP is vintaged; the CPI and
   unemployment are the latest data. The study's code is `packages/pymetrix-macro/tests/_check5.py`.
2. **The fixtures.** `packages/pymetrix-macro/scripts/make_real_time_fixtures.py` writes, for each country, GDP's
   vintage table thinned to what the study reads (for each quarter the first vintage that has it, and the latest),
   the latest quarterly CPI and unemployment, and a `meta.json` entry (source, series, when retrieved, the first end),
   into `packages/pymetrix-macro/tests/fixtures/real_time`; the tests read only these files. The owner approved
   committing the excerpts (8 December 2026); each is about 200 KB. Neither source needs a key:
   - **The United States:** ALFRED's public graph download (`alfredgraph.csv?id=GDPC1&vintage_date=...`, as
     `scripts/make_benes_us.py` uses), every GDPC1 vintage from 1995, twelve vintages a request (the most it returns)
     with a pause between requests, the dates from ALFRED's download page; CPIAUCSL and UNRATE as of their latest
     vintage. `us --fred-key` uses `read_vintages` with `FRED_API_KEY` from the environment instead (never written).
     The October 2025 CPI and unemployment rate were never published (the federal government was shut down), so
     2025Q4 is the average of November and December.
   - **The euro area:** the ECB's data API, real GDP's vintages from the ECB's **Real-Time Database**
     (`RTD.Q.S0.S.G_GDPM_TO_C.E`: chain-linked volumes, seasonally adjusted, the euro area's changing composition),
     every version of it with `includeHistory=true`, three years of periods a request; the HICP
     (`HICP.M.U2.N.000000.4D0.INX`, 2025 = 100) and the unemployment rate (`LFSI.M.U2.S.UNEHRT.TOTAL0.15_74.T`, from
     1995) latest. The keys first written were not usable: the main national accounts' dataflow (`MNA`) answered 503
     to every request made on 8 December 2026, the `ICP` dataflow's HICP (2015 = 100) stops in December 2025, and the
     fixed-composition unemployment rate starts in 2000. The data API's history of a series is that of its versions,
     which for the RTD's GDP go back to its first vintage, 3 January 2001 (data from 1995Q1), so **the euro area's
     ends start with 2000Q4, the first quarter published after it, not 1995Q1** (annual ends with 2003, so that each
     has eight years of data, the HICP starting in 1996). The script does not look for earlier euro-area vintages elsewhere.
     The service answers 503 now and then, so the script tries each request up to five times.
3. **Check 5 on real data (8 December 2026).** The fixtures are the real vintages (`meta.json`: `"synthetic": false`,
   the source, the series and the retrieval time); the synthetic stand-ins first committed are gone (`synthetic`
   still makes them, for trying the study offline). The test checks the mechanics: each real-time estimate is HP run
   by hand on the vintage published the day its end first came out (1e-10), both multivariate filters' real-time
   gaps are the template on that vintage (1e-8), the annual vintages are the quarterly ones averaged, real and
   quasi-real time share the final estimates and differ at the ends, and every statistic is finite. The stand-ins'
   check that real-time revisions exceed quasi-real-time ones is dropped: it held by their construction, and the
   real data do not bear it out. `make_real_time_fixtures.py report` prints the tables (gaps in percent of potential
   output; a revision is the final estimate less the real-time one):

   **United States** (ALFRED, GDPC1, 128 vintages, ends 1995Q1-2026Q3 and 1995-2025):

   Quarterly, real time:

   | statistic | HP (1600) | Hamilton (8, 4) | UC (smooth trend, AR(2)) | MVF (quarterly) |
   | --- | --- | --- | --- | --- |
   | ends | 127 | 127 | 127 | 127 |
   | mean revision | -0.08 | 0.17 | 0.61 | 0.20 |
   | standard deviation of revisions | 1.04 | 0.91 | 2.08 | 0.44 |
   | RMS revision | 1.04 | 0.92 | 2.16 | 0.49 |
   | correlation | 0.68 | 0.94 | 0.80 | 0.94 |
   | noise to signal | 0.81 | 0.34 | 0.88 | 0.42 |
   | noise to signal (RMS) | 0.81 | 0.35 | 0.91 | 0.46 |
   | opposite signs | 0.39 | 0.13 | 0.33 | 0.18 |

   Annual, real time:

   | statistic | HP (100) | Hamilton (2, 2) | MVF (annual) |
   | --- | --- | --- | --- |
   | ends | 31 | 31 | 31 |
   | mean revision | 0.09 | 0.22 | 0.11 |
   | standard deviation of revisions | 1.32 | 0.68 | 0.79 |
   | RMS revision | 1.30 | 0.71 | 0.79 |
   | correlation | 0.62 | 0.96 | 0.81 |
   | noise to signal | 0.85 | 0.27 | 0.59 |
   | noise to signal (RMS) | 0.83 | 0.28 | 0.59 |
   | opposite signs | 0.19 | 0.10 | 0.19 |

   Quarterly, quasi-real time:

   | statistic | HP (1600) | Hamilton (8, 4) | UC (smooth trend, AR(2)) | MVF (quarterly) |
   | --- | --- | --- | --- | --- |
   | ends | 127 | 127 | 127 | 127 |
   | mean revision | 0.00 | 0.27 | 0.55 | 0.15 |
   | standard deviation of revisions | 1.13 | 0.76 | 2.12 | 0.47 |
   | RMS revision | 1.12 | 0.80 | 2.18 | 0.49 |
   | correlation | 0.63 | 0.96 | 0.69 | 0.93 |
   | noise to signal | 0.87 | 0.28 | 0.90 | 0.44 |
   | noise to signal (RMS) | 0.87 | 0.30 | 0.92 | 0.46 |
   | opposite signs | 0.40 | 0.10 | 0.28 | 0.20 |

   Annual, quasi-real time:

   | statistic | HP (100) | Hamilton (2, 2) | MVF (annual) |
   | --- | --- | --- | --- |
   | ends | 31 | 31 | 31 |
   | mean revision | 0.12 | 0.29 | 0.08 |
   | standard deviation of revisions | 1.59 | 0.72 | 0.91 |
   | RMS revision | 1.57 | 0.77 | 0.90 |
   | correlation | 0.48 | 0.96 | 0.74 |
   | noise to signal | 1.02 | 0.29 | 0.68 |
   | noise to signal (RMS) | 1.01 | 0.31 | 0.67 |
   | opposite signs | 0.32 | 0.03 | 0.26 |

   **Euro area** (the ECB's RTD, 105 vintages, ends 2000Q4-2026Q2 and 2003-2025):

   Quarterly, real time:

   | statistic | HP (1600) | Hamilton (8, 4) | UC (smooth trend, AR(2)) | MVF (quarterly) |
   | --- | --- | --- | --- | --- |
   | ends | 103 | 103 | 103 | 103 |
   | mean revision | 0.28 | -0.61 | 0.59 | 0.15 |
   | standard deviation of revisions | 1.19 | 1.69 | 1.44 | 0.54 |
   | RMS revision | 1.22 | 1.79 | 1.55 | 0.56 |
   | correlation | 0.80 | 0.86 | 0.77 | 0.91 |
   | noise to signal | 0.62 | 0.51 | 0.65 | 0.41 |
   | noise to signal (RMS) | 0.63 | 0.54 | 0.70 | 0.42 |
   | opposite signs | 0.33 | 0.20 | 0.21 | 0.16 |

   Annual, real time:

   | statistic | HP (100) | Hamilton (2, 2) | MVF (annual) |
   | --- | --- | --- | --- |
   | ends | 23 | 23 | 23 |
   | mean revision | 0.58 | -0.93 | 0.21 |
   | standard deviation of revisions | 1.41 | 1.24 | 1.02 |
   | RMS revision | 1.50 | 1.53 | 1.02 |
   | correlation | 0.73 | 0.94 | 0.83 |
   | noise to signal | 0.70 | 0.39 | 0.58 |
   | noise to signal (RMS) | 0.74 | 0.48 | 0.58 |
   | opposite signs | 0.30 | 0.17 | 0.13 |

   Quarterly, quasi-real time:

   | statistic | HP (1600) | Hamilton (8, 4) | UC (smooth trend, AR(2)) | MVF (quarterly) |
   | --- | --- | --- | --- | --- |
   | ends | 103 | 103 | 103 | 103 |
   | mean revision | 0.15 | -0.86 | 0.43 | 0.07 |
   | standard deviation of revisions | 1.32 | 1.71 | 1.52 | 0.58 |
   | RMS revision | 1.32 | 1.91 | 1.57 | 0.58 |
   | correlation | 0.75 | 0.86 | 0.73 | 0.90 |
   | noise to signal | 0.69 | 0.52 | 0.69 | 0.44 |
   | noise to signal (RMS) | 0.69 | 0.58 | 0.71 | 0.44 |
   | opposite signs | 0.32 | 0.23 | 0.23 | 0.21 |

   Annual, quasi-real time:

   | statistic | HP (100) | Hamilton (2, 2) | MVF (annual) |
   | --- | --- | --- | --- |
   | ends | 23 | 23 | 23 |
   | mean revision | 0.39 | -1.16 | 0.09 |
   | standard deviation of revisions | 1.54 | 1.16 | 1.07 |
   | RMS revision | 1.55 | 1.62 | 1.05 |
   | correlation | 0.69 | 0.94 | 0.81 |
   | noise to signal | 0.76 | 0.37 | 0.60 |
   | noise to signal (RMS) | 0.77 | 0.51 | 0.59 |
   | opposite signs | 0.26 | 0.30 | 0.13 |

   What they show, and no more: on both economies both multivariate filters, held at their priors' modes, revise
   less than HP of the same frequency (quarterly root mean square 0.49 against 1.04 in the United States and 0.56
   against 1.22 in the euro area; annual 0.79 against 1.30 and 1.02 against 1.50), with a lower noise-to-signal ratio
   and fewer sign changes (the same share for the US annual). Hamilton's regression revises least in the United States (noise to signal 0.34
   quarterly, 0.27 annual) but not in the euro area, where its revisions are the largest and biased (a mean of -0.6
   quarterly). The smooth-trend UC model revises most in the United States. Real-time revisions are not larger than
   quasi-real-time ones here (HP: 1.04 against 1.12 and 1.22 against 1.32): over these samples data revisions add
   little to the end-point problem, and for several methods partly offset it, which is Orphanides and van Norden's
   finding that the end-point problem dominates, not a check of it. Caveats: one sample per economy, with 2020
   weighing heavily; the filters are held at their priors' modes, not estimated; the CPI and unemployment are the
   latest data, not vintaged, which favours the filters; the euro area's ends start in 2000Q4 (quarterly) and 2003
   (annual), so its tables cover a shorter, different period than the United States'.
4. **The QPM template** (section 7's "the MVF's output block with the gap model's ... blocks"): `templates.qpm`
   already had the trend block the filter supplies (potential output with level shocks, growth reverting to `g_ss`,
   the names `l_gdp_bar` and `g_bar`); what the filter adds is the labour block. `qpm(unemployment=True)` adds Okun's
   law, `u_gap = tau2*u_gap[-1] + tau1*y_gap + e_u_gap`, a NAIRU drifting back to `u_ss` with a trend of its own, and
   `u = u_bar - u_gap`, Blagrave's equations 6-9 a quarter at a time, with the unemployment rate observed (`obs_u`).
   The values are pymetrix's, a quarterly translation of Blagrave's annual ones: tau1 0.10 and tau2 0.75 (a long-run
   Okun coefficient of 0.4), tau3 = tau4 = 0.025 (their annual 0.1), shock sizes 0.2, 0.1 and 0.04, `u_ss` 5. The rest
   of the model is unchanged (the domestic responses equal `qpm()`'s to 1e-10). Both QPMs ship in IRIS's syntax,
   `model_file("qpm")` and `model_file("qpm_unemployment")`, written by `export_model` with a header, and read back as
   the templates (1e-10).
5. **The forecast-round how-to** joins the two filters across frequencies: the annual filter's potential growth, with
   its standard error, goes into the QPM's Kalman filter as soft tunes on `g_bar` in each year's fourth quarter (one
   tune a year, so the annual estimate is not counted four times); then the data contributions, the forecast from the
   filtered state, and the round in a store. Two of its steps were typed in View → Immediate: the Kalman filter dialog
   had no tunes field, and Data contributions took only an estimated model. Since then (8 December 2026) the Kalman
   filter dialog takes an estimated model too, with Tunes, Tune standard deviations, Standard errors and Smoothed
   shocks (`fit.filter` and `system.filter` as recorded calls), and Data contributions takes a state-space form or a
   template with the data, and the same tunes (`StateSpaceSystem.contributions` became a recorded call); the how-to
   types the tunes in the dialogs, each year's potential growth and standard error to two decimals. One line is
   still typed, the forecast from the filtered state (`sol.solve(filtered, span)`), which no dialog makes, as in the
   QPM forecast how-to.
6. **`FittedModel.filter(data=None, tunes=None, tune_sd=None, shocks=False, se=False)`** (in the plugin): the fit's
   state-space form filtered at its estimates. Typed code that reaches a session object's attribute,
   `fit.system.filter(...)`, records the attribute's value, and the state-space system's value is written with NumPy's
   `array(...)`, which the recorded script cannot replay; a method on the fit records a call instead. The recorder's
   behaviour is not changed here.
7. **The lab is an exercise pack in the plugin** (`pymetrix_macro/exercises/mvf-lab`, entry-point group
   `pymetrix.exercises`, Help → Exercises…), as the DSA note planned for its lab: the course notebooks in
   `examples/course` run in the core's tests without the plugin, and a guide case study needs `pymetrix-guide` and
   steps that are all dialogs. Its five exercises follow section 11: (1) HP's end-point problem in quasi-real time on
   `sample_macro`; (2) the filter reduced to HP, then with inflation and unemployment; (3) the gap shock's size (the
   variance ratio) after estimating the filter; (4) real-time revisions of HP against the filter; (5) the gap in a
   cyclically adjusted balance, computed by hand with a semi-elasticity of 0.5 so that the pack does not depend on
   `pymetrix-fiscal` (whose dialog it names). Its data are a fictional country's, simulated from `templates.mvf`
   (`scripts/make_mvf_lab_data.py`), so the filter is the true model there and does better than HP by construction;
   exercise 4 says so. 20 checks; `tests/test_mvf_lab.py` runs every exercise as `pymetrix-exercises check` does and
   checks that the dialogs and fields its steps name are the app's.
8. **No new core interface.** Everything phase 3 used is in extension API 1.16 (`register_real_time`, `RealTimeRun`)
   or the core's existing exercise-pack entry point, so there is no API version change. Section 14, item 2's "not yet
   in `pymetrix.extension`" was overtaken by the split, which exposed them in 1.16.

**Decided (owner, 8 December 2026).**

- **Check 5 runs on real data** (item 3), from ALFRED's public download (no key) and the ECB's Real-Time Database;
  the euro area's ends start in 2000Q4, the RTD's first vintage being January 2001 and the data API's main national
  accounts unavailable (item 2).
- **The data excerpts are committed as fixtures:** 199 KB for the United States, 98 KB for the euro area, with the
  source and terms in `meta.json` (US government statistics; the ECB's reuse terms, the source acknowledged).
- **The quarterly MVF is in check 5's quarterly table** (items 1 and 3).
- **The QPM's labour-block calibration stays as it is** (item 4): tau2 0.75, tau1 0.10, tau3 = tau4 = 0.025, shock
  sizes 0.2, 0.1 and 0.04, `u_ss` 5; pymetrix's quarterly translation of Blagrave's annual values, not a published
  quarterly calibration, and documented as such.

## References

- Alichi, A., O. Bizimana, D. Laxton, K. Tanyeri, H. Wang, J. Yao and F. Zhang (2017), "Multivariate Filter
  Estimation of Potential Output for the United States", IMF Working Paper 17/106.
  <https://www.imf.org/en/publications/wp/issues/2017/05/04/multivariate-filter-estimation-of-potential-output-for-the-united-states-44882>
- Alichi, A., H. Avetisyan, D. Laxton et al. (2019), "Multivariate Filter Estimation of Potential Output for the
  United States: An Extension with Labor Market Hysteresis", IMF Working Paper 19/35.
  <https://www.imf.org/en/publications/wp/issues/2019/02/19/multivariate-filter-estimation-of-potential-output-for-the-united-states-an-extension-with-46586>
- Benes, J., K. Clinton, R. Garcia-Saltos, M. Johnson, D. Laxton, P. Manchev and T. Matheson (2010), "Estimating
  Potential Output with a Multivariate Filter", IMF Working Paper 10/285 (read: sections II–III, Tables 1–4, the
  appendix). <https://www.imf.org/external/pubs/ft/wp/2010/wp10285.pdf>
- Berg, A., P. Karam and D. Laxton (2006), "A Practical Model-Based Approach to Monetary Policy Analysis — Overview",
  IMF Working Paper 06/80.
- Blagrave, P., R. Garcia-Saltos, D. Laxton and F. Zhang (2015), "A Simple Multivariate Filter for Estimating
  Potential Output", IMF Working Paper 15/79 (read: section III, equations 1–11, and section IV).
  <https://www.imf.org/external/pubs/ft/wp/2015/wp1579.pdf>
- Chalaux, T. and Y. Guillemette (2019), "The OECD potential output estimation methodology", OECD Economics
  Department Working Paper 1563. <https://ideas.repec.org/p/oec/ecoaaa/1563-en.html>
- Clark, P. K. (1987), "The cyclical component of U.S. economic activity", *Quarterly Journal of Economics* 102(4),
  797–814.
- Durbin, J. and S. J. Koopman (2002), "A simple and efficient simulation smoother for state space time series
  analysis", *Biometrika* 89(3), 603–616.
- Escolano, J. (2010), "A Practical Guide to Public Debt Dynamics, Fiscal Sustainability, and Cyclical Adjustment of
  Budgetary Aggregates", IMF Technical Notes and Manuals 2010/002.
- Hamilton, J. D. (2018), "Why you should never use the Hodrick-Prescott filter", *Review of Economics and
  Statistics* 100(5), 831–843. <https://www.nber.org/papers/w23429>
- Havik, K., K. Mc Morrow, F. Orlandi, C. Planas, R. Raciborski, W. Roeger, A. Rossi, A. Thum-Thysen and V.
  Vandermeulen (2014), "The Production Function Methodology for Calculating Potential Growth Rates & Output Gaps",
  European Economy Economic Papers 535. <https://ideas.repec.org/p/euf/ecopap/0535.html>
- Laxton, D. and R. Tetlow (1992), "A Simple Multivariate Filter for the Measurement of Potential Output", Bank of
  Canada Technical Report 59. <https://www.bankofcanada.ca/?p=2735>
- Moura, A. (2022), "Why you should never use the Hodrick-Prescott filter: comment", Banque centrale du Luxembourg
  Working Paper 162. <https://www.bcl.lu/en/publications/Working-papers/162/BCLWP162.pdf>
- Orphanides, A. and S. van Norden (2002), "The unreliability of output-gap estimates in real time", *Review of
  Economics and Statistics* 84(4), 569–583.
- IRIS Toolbox (the Iris Solutions Team), reference documentation. <https://iris-solutions-team.github.io/iris-reference/index.html>

- Ljung, L. (1999), *System Identification: Theory for the User*, 2nd edition, Prentice Hall (the source Benes et al.
  give for regularised maximum likelihood; cited from their paper).

Read for this note (3 December 2026): Benes et al. (2010) and Blagrave et al. (2015). Not read, cited from abstracts
or catalogue records: Alichi et al. (2017, 2019), Chalaux and Guillemette (2019), Havik et al. (2014), Laxton and
Tetlow (1992), Moura (2022), Orphanides and van Norden (2002). Cited from memory: Berg, Karam and Laxton (2006; the
source `templates.gap_model` already names), Clark (1987), Durbin and Koopman (2002). Still unconfirmed: Blagrave's
Appendix Table B1 values (not transcribed here), the current IRIS licence, and whether any MVF model file with
published output is openly available. DOIs are left out until
`scripts/check_references.py` confirms them.
