# Potential output with a multivariate filter

> **Status (3 December 2026).** A proposal for the owner; nothing built. The multivariate filter and a QPM template
> belong with the macro-modelling stack, which is planned to become the `pymetrix-macro` plugin after the 0.1.0a24
> release ([plugin-split.md](plugin-split.md), group B). Until that split they sit with the model layer
> (`pymetrix.models`); the design below uses only interfaces that move with it, and section 8 lists the core
> interfaces it needs. Open: the questions in section 12.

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
  following Benes et al. (2010) and its extension with consensus forecasts (Blagrave et al. 2015).
- **Two additions to the model layer, both generic:** standard errors of the smoothed (and filtered) model variables,
  with bands that add parameter uncertainty from posterior draws; and a **real-time study** verb: the end-point
  estimate at each date from the data available then (vintages or a truncated sample), with or without
  re-estimation, and the revision statistics of Orphanides and van Norden. Both apply to HP, Hamilton and
  unobserved-components trends too, so an MVF can be compared with them on equal terms.
- **Where it lives:** with the macro-modelling stack, so in `pymetrix.models` now and in `pymetrix-macro` after the
  split; the real-time study's generic part (any trend–cycle method on vintages) is a core interface the plugin calls.
- **Validation:** an exact check that the MVF template with its inflation and unemployment blocks removed and a fixed
  variance ratio reproduces the HP filter; a check against the gap and parameter estimates Benes et al. publish for
  the United States, using ALFRED data as of their sample's end; a real-time revision comparison against HP on US and
  one other country's vintages.
- **Size:** about 20–30 developer days in three phases (section 10), phase 1 about 8–10.

## Conventions in this note

*(verify)* marks a fact about a paper or program from a secondary source or from memory, to be checked against the
primary document before it is coded or tested. The IMF's site could not be fetched from the session that wrote this
note; what is marked *verified* was confirmed from search results quoting the papers. **Gap** marks something not
provided.

## 1. The methods in use

| Method | What it is | Who uses it |
| --- | --- | --- |
| **HP filter** | trend minimising squared deviations plus λ times squared second differences; the smoothed trend of a local linear trend model with no level shock and a white-noise cycle, λ the variance ratio | everywhere, as a benchmark; the EC and OECD use it for parts of their production functions |
| **Hamilton (2018)** | the residual from regressing y(t+h) on four lags up to t | a recommended alternative to HP; disputed (Moura 2022) |
| **Unobserved components** | trend plus AR cycle plus irregular, by maximum likelihood (Clark 1987 is the classic bivariate version) | research; the cycle is model-dependent |
| **Laxton–Tetlow MVF (1992)** | an HP-type filter whose objective adds the residuals of a Phillips curve (and other relations), so the gap must also fit inflation | the Bank of Canada's original approach (Technical Report 59) |
| **Benes et al. (2010), IMF WP 10/285** | a small model: output as potential plus gap; potential a random walk whose drift (potential growth) moves slowly around a steady state; the gap an AR(1); a Phillips curve with the gap; Okun's law linking the unemployment gap to the output gap, with a time-varying NAIRU; capacity utilisation in some versions; estimated by Bayesian methods; applied to the United States, the euro area and ten other countries | the IMF's MVF; central banks running IRIS-based forecasting systems |
| **Blagrave et al. (2015), IMF WP 15/79** | the same, with consensus forecasts of growth and inflation as extra information at the end of the sample, which reduces end-point revisions; 16 countries | IMF desks |
| **Alichi et al. (2017, 2019)** | the US version with capacity utilisation; then labour-market hysteresis | IMF |
| **Production function (EC, OECD)** | Cobb–Douglas: potential from trend total factor productivity, the capital stock and potential labour (trend participation, hours and population, and the NAWRU/NAIRU from a Phillips curve by the Kalman filter) (Havik et al. 2014; Chalaux and Guillemette 2019) | the European Commission's fiscal surveillance (structural balances); the OECD |

*Verified* from the search results: the papers, their dates and numbers, Benes et al.'s data (inflation,
unemployment and capacity utilisation), countries (ten besides the US and euro area) and finding (substantial
uncertainty; the crisis lowered potential); Blagrave et al.'s use of consensus forecasts and its 16 countries and
finding (more robust real-time estimates than naive filters, still uncertain); Alichi et al. 2017's capacity
utilisation and 2019's hysteresis; Orphanides and van Norden's finding that end-of-sample trend estimates are the
main problem and that multivariate methods using inflation were not more reliable in their sample. *(Verify)* the
exact equations, the priors and whether inflation expectations or long-term expectations enter Benes et al.'s
Phillips curve, before the template is written.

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
| Vintages: ALFRED, SDMX and World Bank vintages; `VintageTable.as_of`, `first_release`, `triangle`; `revision_analysis`; `backtest(vintages=)` | `pymetrix.vintages`, `pymetrix.forecasting` | exists |
| Standard errors of a linearised model's smoothed variables | `StateSpaceSystem.filter` returns the smoothed variables and fitted observables, without `_se` columns | **gap** |
| Bands on smoothed states from posterior draws (parameter uncertainty) | not found in `models/bayes.py` | **gap** |
| End-point estimates over successive sample ends (real-time or quasi-real-time), with revision statistics, for any trend method | the pieces exist (`as_of`, one-sided HP, `filtered`), no verb ties them together | **gap** |

## 3. Template or dedicated estimator

**Option A, a template on the model layer.** The MVF is written as model equations (or an IRIS file), with priors on
`Param`s; `Model.estimate` gives the posterior mode, `mcmc` the posterior, `system().filter` the smoothed gap with
tunes, `contributions` the data's contributions, `Posterior.forecast` the forecast. Everything the IMF's MVF users do
in IRIS maps onto an existing verb; the model is visible and editable as equations; nothing new to validate except
the template.

**Option B, a dedicated `MVF` estimator** with its own arguments (`inflation=`, `unemployment=`, `capacity=`) and
results. Easier to discover; but it duplicates the model layer's estimation, filtering and sampling, hides the
equations users want to change (adding hysteresis, or a country's specific relation), and needs its own validation.

**Recommendation: A**, with a thin builder so it is easy to find: `templates.mvf(observables=("y", "pi", "u"),
capacity=False, consensus=False, **params)` returns a `Template` (model, measurement map, shock sizes, priors,
steady-state guess), and the same model ships as `mvf.model` in IRIS syntax, read by `read_iris`, so IRIS users see
the file they know. A dialog, **Model ▸ Template model ▸ Multivariate filter**, exists already as the Template model
dialog; it gets the new template and its options.

## 4. The template

The equations follow Benes et al. (2010) *(verify each against the paper)*, quarterly, logs times 100:

```text
y      = y_bar + y_gap                                        (output)
y_bar  = y_bar[-1] + g/4 + e_ybar                             (potential: level shocks)
g      = theta*g_ss + (1 - theta)*g[-1] + e_g                 (potential growth, annualised, reverting to g_ss)
y_gap  = phi*y_gap[-1] + e_ygap                               (the gap)
pi     = lambda*pi[+1] + (1 - lambda)*pi[-1] + beta*y_gap + e_pi   (Phillips curve; or with expectations as data)
u      = u_bar - u_gap                                        (unemployment)
u_gap  = tau1*u_gap[-1] + tau2*y_gap + e_ugap                 (Okun's law)
u_bar  = tau4*u_ss + (1 - tau4)*u_bar[-1] + gu + e_ubar        (NAIRU)
gu     = (1 - tau3)*gu[-1] + e_gu                              (NAIRU drift)
c      = c_ss + kappa*y_gap + e_c                              (capacity utilisation, optional)
```

with measurement equations for real GDP, CPI inflation (or core), unemployment and, optionally, capacity
utilisation; priors on the persistence and slope parameters and on the shock sizes (the ratio of trend to gap
variances is what the data identify least, so its prior matters most and is shown on the template's summary).
With `consensus=True`, consensus forecasts of growth and inflation for the next years enter as observations of the
model's expected values at those horizons (Blagrave et al. 2015), which pymetrix can do now with soft tunes on future
periods or as extra measurement equations on leads *(verify how Blagrave et al. specify them, and which form gives
their results)*. The steady-state growth and NAIRU are calibrated to data averages with `Model.calibrate` or set by
the user.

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

## 8. Where it lives and the interfaces it needs

Until the split, the template, model file and the uncertainty methods are in `pymetrix.models` (`templates.py`, a
`models/data/mvf.model` file, `bayes.py`); after it, in `pymetrix-macro`, which will hold the model layer. They use
only the model layer's own objects, so they move with it. The core interfaces they rely on, which the split must keep
or expose through `pymetrix.extension`:

1. the filters (`pymetrix.filters`), vintages (`pymetrix.vintages`: `VintageTable`, `as_of`) and `backtest`, which
   stay in core (stable modules or extension exports);
2. `pymetrix.statespace` (already in `extension.STABLE`): the Kalman filter and smoother the model layer uses;
3. the **real-time study**: core holds `real_time` and `RealTimeEstimates`, with a registry so a plugin can say how
   its results re-run on other data (`register("real_time", FittedModel, refilter)`), as views are registered now;
4. `figures.Fan`, `Report`, provenance and `run_draws` (the last via `extension`, as the DSA note also asks).

## 9. Validation

1. **HP as a special case (formula, exact).** The template with only output observed, no level shock in potential,
   a white-noise gap and the variance ratio fixed at 1600 is the HP filter's state-space form; its smoothed potential
   must equal `HP(1600)`'s trend to 1e-8 on `sample_macro` (with the exact diffuse initialisation).
2. **Recovery.** Data simulated from the template at known parameters: the posterior mode recovers them within
   their posterior bands over 100 replications; the smoothed gap's coverage at 90% is close to 90%.
3. **Published: Benes et al. (2010) on US data.** With their posterior-mode parameters (their table) held fixed,
   the smoothed gap on ALFRED data as of their sample's end; compared with their published chart's values read
   at stated dates, with a stated tolerance (their data vintage and transformations may differ). Then estimation:
   the posterior mode against their table. A second check with Blagrave et al. (2015) for one of its 16 countries
   where data and consensus forecasts are obtainable *(verify the data are public: consensus forecasts usually are
   not)*.
4. **Other package.** If IMF course materials or the IRIS project publish an MVF model file and its output, the same
   file through `read_iris` and the numbers compared *(not found by search; IRIS itself is BSD-licensed per its 2013
   manual, verify the current licence)*.
5. **Real-time comparison.** `real_time` for HP, Hamilton, UC and the MVF on US GDP vintages from ALFRED (1990s
   onward) and on one other country's vintages (OECD or national, via SDMX): the revision statistics reported side by
   side as a documented example, not as a pass/fail test, since the ranking is an empirical question.

## 10. Phases and size

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 1 | `templates.mvf` and `mvf.model`; priors; the Template model dialog's option; `filter(..., se=True)`; checks 1 and 2; help page | 700 | 8–10 |
| 2 | `Posterior.smoothed` bands; consensus forecasts; capacity utilisation; check 3 | 600 | 6–9 |
| 3 | `real_time` and `RealTimeEstimates` with the registry; check 5; the QPM template and the forecast-round how-to; the lab | 900 | 8–12 |
| **Total** | | **about 2,200** | **about 20–30** |

A production-function template (EC/OECD style: Cobb–Douglas, trend TFP, NAWRU from a Kalman-filtered Phillips
curve) would be a fourth phase of about 8–12 days; the EC's own software was not found to be open and its
licence is not known, so a reimplementation from Havik et al. (2014) would be checked against published EC output
gaps only approximately.

## 11. How-to page and teaching lab

- **How-to (`estimate-potential-output.md`):** load quarterly GDP, inflation and unemployment; make the MVF template;
  estimate; read the gap with its band and the contributions; add a tune for the latest quarter; compare with HP and
  Hamilton; run the real-time study.
- **Lab:** (1) HP's end-point problem, by re-running HP on truncated samples; (2) the MVF with output alone equals HP
  (check 1) — what each added observable changes; (3) the role of the variance-ratio prior; (4) real-time revisions
  of HP against the MVF; (5) the gap's effect on a cyclically adjusted balance (with the fiscal plugin).

## 12. Open questions for the owner

1. **Template (A) or dedicated estimator (B)?** *Recommendation:* A, with the builder and the IRIS file.
2. **Build before or after the `pymetrix-macro` split?** *Recommendation:* phase 1 before (it is small and lives in
   `models/` like the other templates), phases 2 and 3 after, so their interfaces are designed for the plugin.
3. **The real-time study in core?** *Recommendation:* yes: it serves HP, Hamilton and UC in core, and the model
   layer registers into it.
4. **Which second country** for validation and the lab, with public vintages? *Recommendation:* one the users work
   on, if the owner knows one with vintages in an SDMX service; otherwise the euro area through ECB data.
5. **Consensus forecasts** are proprietary (Consensus Economics). Support them as user-supplied data only, and use
   the IMF's WEO forecasts as the public example? *Recommendation:* yes.
6. **A production-function template** (phase 4): wanted for the fiscal side (structural balances, EC-style) or left
   until a user asks? *Recommendation:* until a user asks.

## References

- Alichi, A., O. Bizimana, D. Laxton, K. Tanyeri, H. Wang, J. Yao and F. Zhang (2017), "Multivariate Filter
  Estimation of Potential Output for the United States", IMF Working Paper 17/106.
  <https://www.imf.org/en/publications/wp/issues/2017/05/04/multivariate-filter-estimation-of-potential-output-for-the-united-states-44882>
- Alichi, A., H. Avetisyan, D. Laxton et al. (2019), "Multivariate Filter Estimation of Potential Output for the
  United States: An Extension with Labor Market Hysteresis", IMF Working Paper 19/35.
  <https://www.imf.org/en/publications/wp/issues/2019/02/19/multivariate-filter-estimation-of-potential-output-for-the-united-states-an-extension-with-46586>
- Benes, J., K. Clinton, R. Garcia-Saltos, M. Johnson, D. Laxton, P. Manchev and T. Matheson (2010), "Estimating
  Potential Output with a Multivariate Filter", IMF Working Paper 10/285. <https://econpapers.repec.org/RePEc:imf:imfwpa:10/285>
  *(the author list is from memory: the search results confirmed the paper, not its authors)*
- Berg, A., P. Karam and D. Laxton (2006), "A Practical Model-Based Approach to Monetary Policy Analysis — Overview",
  IMF Working Paper 06/80.
- Blagrave, P., R. Garcia-Saltos, D. Laxton and F. Zhang (2015), "A Simple Multivariate Filter for Estimating
  Potential Output", IMF Working Paper 15/79. <https://ideas.repec.org/p/imf/imfwpa/2015-079.html>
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

Not confirmed and so not cited as fact: the exact equations and priors of Benes et al. and Blagrave et al.; how the
latter enter consensus forecasts; the current IRIS licence; whether any MVF model file with published output is
openly available. Berg, Karam and Laxton (2006), Clark (1987) and Durbin and Koopman (2002) are cited from memory
(the first is the source `templates.gap_model` already names). DOIs are left out until
`scripts/check_references.py` confirms them.
