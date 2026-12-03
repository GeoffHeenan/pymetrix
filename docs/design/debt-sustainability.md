# Debt sustainability analysis: the `pymetrix-fiscal` plugin

> **Status (3 December 2026).** A proposal for the owner; nothing built. The owner has decided that new domain
> toolkits start as plugins, so the toolkit is a first-party plugin, `pymetrix-fiscal` (`packages/pymetrix-fiscal`),
> which will later also hold cyclically adjusted balances, other fiscal analysis and financial programming. Open:
> the questions in section 13.

Design note, 3 December 2026 · a scoping note: what a debt sustainability toolkit must reproduce, what pymetrix
already has for it, and a staged plan · builds on the bootstrap engine ([bootstrap.md](bootstrap.md),
`pymetrix.bootstrap`), stochastic simulation of models (`pymetrix.models.stochastic`), scenarios
(`pymetrix.models.scenario`, `pymetrix.sweeps.ScenarioSet`), forecast rounds (`pymetrix.forecasting`), the
extension API ([plugins.md](plugins.md), `pymetrix.plugins.API` 1.12), the object model
([../concepts.md](../concepts.md)) and the API conventions ([../notes/api-conventions.md](../notes/api-conventions.md)).
The output gap that feeds it is the subject of [multivariate-filter.md](multivariate-filter.md).

## The question

Finance ministries, central banks and debt offices, especially in lower-income countries, produce debt
sustainability analyses (DSAs) every year: for the budget, for the medium-term debt strategy, and with the IMF and
the World Bank in programme and Article IV work. The arithmetic is simple; the work around it is not. Assumptions
change round by round, stress tests must be the standard ones, and the IMF's and World Bank's frameworks attach
signals and ratings to the numbers. Most of it is done in Excel templates whose cells are hard to audit, whose
assumptions are hard to record, and whose stochastic parts are hard to reproduce. The owner asked: "scope debt
sustainability — maybe with Monte Carlo capacity". What should pymetrix offer, what must it reproduce, and how much
of it is already there?

## Short answer

- **A plugin, `pymetrix-fiscal`**, by the owner's decision (new domain toolkits start as plugins). It has no
  dependency beyond core's stack. It follows `pymetrix-finance` and `pymetrix-ha`: its own `pyproject.toml`, a
  `PluginInfo`, entry points for plugins, commands and views, `pymetrix.extension` and the stable modules as its only
  imports from core, help topics, dialogs registered by the plugin and tests in the plugin. It is the home for
  fiscal work generally: cyclically adjusted balances and financial programming come later, in the same package.
- **Phase 1, deterministic DSA:** a `DebtProfile` (the debt stock and its composition), a `DSA` specification
  (the profile, the assumptions and the horizon), the debt-dynamics identity with local- and foreign-currency debt,
  projections, the decomposition of debt changes (interest, growth, inflation, exchange rate, primary balance,
  stock-flow adjustment and residual), gross financing needs, the debt-stabilising primary balance, and the standard
  stress tests. Every number is a named field of a result with provenance.
- **Phase 2, stochastic DSA:** fan charts from joint shocks to the debt drivers, drawn by joint normal draws from
  historical moments (Celasun, Debrun and Ostry 2006; Berti 2013), a block bootstrap of historical shocks (the
  method the IMF's 2021 review adopted for the SRDSF fan chart), VAR or Bayesian VAR draws, or a model's own
  stochastic simulation; with an optional fiscal reaction function (Bohn 1998; Ghosh et al. 2013). The draws come
  from core's `run_draws`, so seeds, workers, failure accounting and the `BootstrapReport` are the bootstrap's.
- **Phase 3, framework modules:** the indicators of the IMF's Sovereign Risk and Debt Sustainability Framework for
  Market Access Countries (MAC SRDSF; fan chart width, probability of debt not stabilising, terminal debt, gross
  financing needs) and of the IMF–World Bank Low-Income Countries Debt Sustainability Framework (LIC DSF; the five
  debt-burden indicators against thresholds by debt-carrying capacity, and the mechanical risk signals), each from
  the published guidance notes, labelled as reimplementations and not as the institutions' tools.
- **Validation:** textbook identities by hand (Escolano 2010); the IMF's public Debt Dynamics Tool (Acosta-Ormaechea
  and Martinez 2021) for projections and fan charts; published country DSAs for decompositions, stress tests and
  signals; and the R package debtkit (MIT) as an independent implementation.
- **Size:** about 40–60 developer days for phases 1 to 3 (section 11), phase 1 alone about 15–20.

## Conventions in this note

- *(verify)* marks a fact about a framework, template or paper that comes from a secondary source or from memory and
  must be checked against the primary document before it is coded or tested. The IMF and World Bank web sites could
  not be fetched from the session that wrote this note (their hosts were outside its network allowance); what is
  marked *verified* was confirmed from search results that quote the documents, which is weaker than reading them.
- **Gap** marks something this plan does not provide; each becomes a `docs/known-gaps.md` item when built.
- Numbers from the frameworks (thresholds, weights) are written down only where two independent sources agreed.

## 1. What practitioners compute

### The debt-dynamics identity

With d the debt-to-GDP ratio, α the local-currency share of debt at the end of the previous year, i_d and i_f the
effective nominal interest rates on local- and foreign-currency debt, ε the depreciation of the local currency
against the foreign one (local per foreign), g real GDP growth, π the GDP deflator's inflation, pb the primary
balance (a surplus positive) and sfa the stock-flow adjustment, all as ratios of GDP or rates:

```text
d(t) = [α(t-1) (1 + i_d(t)) + (1 - α(t-1)) (1 + i_f(t)) (1 + ε(t))] / [(1 + g(t)) (1 + π(t))] · d(t-1) - pb(t) + sfa(t)
```

The change d(t) − d(t−1) splits exactly into the contributions practitioners chart: the effective interest rate,
real growth, inflation (or, combined, the interest–growth differential r − g), the exchange rate on foreign-currency
debt, the primary balance, and the stock-flow adjustment, with a residual where the data do not satisfy the identity
(historical years: the residual is what the data's debt change leaves unexplained). The IMF's MAC DSA template of
2013 writes the automatic debt dynamics as (r − π(1+g) − g + αε(1+r)) / (1 + g + π + gπ) · d(t−1), split into the
r − g differential and the exchange-rate term *(verify against the 2013 guidance note: its α is the foreign-currency
share, and its r the effective nominal rate)*. The debt-stabilising primary balance, at constant d, follows from the
same identity: in one currency, pb* = (i − g − π − gπ) / ((1 + g)(1 + π)) · d(t−1). Escolano (2010) gives these
formulas, with variants (end-of-period versus average exchange rates, debt in real terms); the plugin documents
which it uses and offers the others as options only where a framework needs them.

**Gross financing needs** (GFN) are the year's borrowing requirement: the primary deficit, interest, and
amortisation of medium- and long-term debt and of short-term debt at its original maturity, plus other flows the
user lists. They need an amortisation schedule (from the debt office's records or the template's input), not only
the stock. **Present values** of external debt (the LIC DSF's debt-burden indicators) need loan-level or
creditor-level terms and a discount rate (5 per cent in the LIC DSF *(verify)*).

### Baselines, stress tests and alternative scenarios

A baseline is the authorities' or the staff's macro-fiscal projection: paths for g, π, interest rates, the exchange
rate, the primary balance and financing. Alternative scenarios are named changes to it: historical averages,
constant primary balance, a reform package. Stress tests are mechanical: a driver shocked by a multiple of its
historical standard deviation for one or two years, then returning to the baseline, alone or combined; contingent
liabilities realised (a share of GDP added to debt); a depreciation of a stated size; a commodity-price or natural
disaster shock *(verify the exact list, sizes and durations in each framework: the 2013 MAC DSA used growth, primary
balance, interest rate, exchange rate, combined and contingent-liability shocks; the LIC DSF has standardised tests
on growth, the primary balance, exports, other flows, depreciation and a combination, plus tailored tests for
contingent liabilities, natural disasters, commodity prices and market financing)*.

### The MAC SRDSF (2021 review, 2022 guidance note)

The IMF reviewed its market-access framework in 2021 and published the staff guidance note for the Sovereign Risk
and Debt Sustainability Framework in August 2022 (Policy Paper 2022/039); a new public template was rolled out in
2022 and became operational in 2023 (*verified* from the World Bank's working paper 10831 and the IMF's pages, as
quoted by search). It assesses risk at three horizons:

- **Near term:** a probability of sovereign stress from a statistical model estimated by IMF staff on cross-country
  data, read as a signal *(verify the model's form and where its coefficients are published)*.
- **Medium term:** two modules combined into a medium-term index. The **debt fanchart module** simulates many debt
  paths and scores three metrics: the fan chart's width (the 5th to 95th percentile of debt in the last projection
  year), the probability that debt does not stabilise (the share of draws in which the baseline primary balance
  falls short of the debt-stabilising one at t+5), and the terminal debt level adjusted for institutional quality.
  The **GFN financeability module** scores gross financing needs against the country's financing capacity under
  a stress scenario. *Verified* from search results quoting IMF country reports, the IMF Independent Evaluation
  Office and secondary papers, not from the guidance note itself. The weights and normalising constants that turn
  the metrics into indices and the cut-offs that turn indices into signals are in the guidance note and template;
  the figures found by search disagreed across sources, so this note gives none.
- **Long term:** extended projections and modules for demographics, climate and natural resources, read with
  judgement.

The stochastic fan chart: the IMF's 2021 review moved from the 2013 template's joint normal draws (historical means
and covariance, Celasun et al. 2006) to drawing from the joint empirical distribution of the debt drivers by a block
bootstrap of two consecutive years, which keeps their dependence over time and allows asymmetric fans (*verified*
from the review as quoted by search and by Bruegel's 2025 working paper; *verify* the block length, the drivers
included and how the baseline is centred).

The output is a risk of sovereign stress (low, moderate, high) and a sustainability assessment (sustainable;
sustainable but not with high probability; unsustainable), the last a staff judgement.

### The LIC DSF (2017 review, 2018 guidance note)

Joint IMF and World Bank; the guidance note dated February 2018 (Policy Paper of 26 December 2017), supplemented
in 2024; a 2026 review is under way with a public consultation (*verified* from search). It:

- classifies the country's **debt-carrying capacity** (weak, medium, strong) by a composite indicator of the World
  Bank's CPIA, real growth, reserve coverage, remittances and world growth (*verified* that these are its
  components; *verify* the weights and cut-offs);
- compares five **debt-burden indicators** under the baseline and the stress tests with thresholds that depend on
  that capacity. Two independent secondary sources (a World Bank review table and a UNDP paper) agree on the
  current thresholds: PV of external debt to GDP 30/40/55, to exports 140/180/240, external debt service to exports
  10/15/21 and to revenue 14/18/23, and a benchmark for the PV of total public debt to GDP of 35/55/70 (weak, medium,
  strong) — to be checked against the guidance note before use;
- rates the risk of external and of overall debt distress as low, moderate, high or in debt distress, mechanically
  from the breaches (a baseline breach signals high; a breach only under stress, moderate) and then with judgement;
  for moderate risk, a "granularity" tool shows the space left before a breach *(verify the exact rules and the
  market-financing pressure benchmarks)*.

### What is public, and what is judgement

| Part | Public and documented | Reproducible by pymetrix |
| --- | --- | --- |
| The identity, decomposition, GFN, debt-stabilising balance | Escolano (2010); the 2013 MAC guidance note; the DDT manual (Acosta-Ormaechea and Martinez 2021) | exactly |
| Stress-test definitions | the guidance notes | exactly, once the definitions are transcribed |
| SRDSF fan chart method | the 2021 review and 2022 guidance note | the method yes; the numbers only with the same historical data, blocks and draws |
| SRDSF index weights, normalisations, cut-offs, near-term model | the guidance note and the public template *(verify which are published as numbers)* | if published; otherwise a gap |
| LIC DSF thresholds, composite indicator | the 2018 guidance note | yes, with the CPIA and the other inputs supplied by the user |
| Baseline assumptions, tailored stress tests, the final ratings | country DSAs print them | the assumptions are inputs; the final ratings are judgement and are never produced as a verdict |

The templates themselves are Excel files. The SRDSF page says a public template can be downloaded; the LIC DSF
template is linked from the IMF's and World Bank's DSF pages (*verified* only from search results; not downloaded).
Their licence terms were not found. pymetrix reimplements the published methods and checks against the published
numbers; it copies no template code or worksheets (question 3).

## 2. Monte Carlo approaches

1. **Historical moments, joint normal** (Celasun, Debrun and Ostry 2006; the EC's approach in Berti 2013; the 2013
   MAC DSA fan chart): the shocks to g, i, ε and pb are drawn from a normal with the drivers' historical covariance,
   added to the baseline, and the debt identity is run on each draw. Celasun et al. combine economic shocks with an
   estimated fiscal reaction function and fiscal policy shocks *(verify whether their economic shocks come from a VAR,
   as later summaries say)*. Symmetric fans; simple; small samples make the covariance noisy.
2. **Bootstrap of historical shocks**: years (or blocks of consecutive years) of historical deviations drawn with
   replacement, keeping their joint and short-run dependence and their asymmetry; the SRDSF method since 2021.
3. **VAR or Bayesian VAR draws**: a VAR in the drivers (often with a foreign variable) estimated on the history;
   the debt identity run on each simulated path. Parameter uncertainty enters through the bootstrap of the VAR or its
   posterior draws. The ECB's and the Banque de France's analyses use VAR-based approaches *(verify the ECB's,
   Bouabdallah et al. 2017)*.
4. **Fiscal reaction functions**: the primary balance responds to lagged debt and the output gap, pb(t) = c + ρ d(t−1)
   + γ gap(t) + u(t) (Bohn 1998: ρ > 0 is sufficient for solvency), with "fiscal fatigue" as a cubic in debt (Ghosh,
   Kim, Mendoza, Ostry and Qureshi 2013). Used inside any of 1 to 3, so that the primary balance is endogenous in each
   draw.
5. **A macro model's own stochastic simulation**: a semi-structural or backward-looking model solved with drawn
   shocks (`Model.solve(draws=...)`), the debt identity one of its equations.

The plugin offers 1 to 5 behind one argument, `shocks=`, with a reaction function as an option (section 4).

## 3. What pymetrix has today (read from the code, 3 December 2026)

| Piece | Where | What it gives the DSA |
| --- | --- | --- |
| The bootstrap engine | `pymetrix.bootstrap`: `Bootstrap` (kinds `residual`, `wild`, `block`, `parametric`, `pairs`; `draws`, `block_length`, `block_type` moving or stationary, `seed`, `workers`), `run_draws`, `block_indices`, `resample_errors`, `BootstrapReport` | block draws of historical shocks; the draws made first in one stream, so results do not depend on `workers`; failure accounting; a report for provenance |
| Stochastic simulation of models | `Model.solve(data, span, draws=, seed=0, errors="normal" \| "bootstrap" \| DataFrame, shock_sd=, coefficients=, workers=)` (`pymetrix.models.stochastic`) | joint normal draws with the residuals' covariance, or historical residuals resampled a whole period at a time (FRB/US's `stochsim` method), `error_scale`; `Solution.quantiles`, `bands`, `fan` |
| Fan charts | `pymetrix.figures.Fan` (bands at several coverages, `from_frame`, `normal`), `forecasting.fan_figure`, `Solution.fan` | the fan chart view as is |
| Scenarios | `Scenario` (`set`, `shift`, `fix`, `adjust`, `hold`/`free`), `ScenarioSet` (`pymetrix.sweeps`: deviations from a baseline, `impact`, the `policy_brief` report template) | alternative scenarios and stress tests as named scenarios |
| Forecast rounds | `ForecastRound` (paths, judgement with reasons, conditions, notes), `ForecastStore` (rounds over time, `revisions`, `compare`, `accuracy`) | a DSA round's assumptions kept, compared with the last round's, and scored later |
| VARs | `FittedVAR` (`conditional_forecast(..., bootstrap=)` gives summaries only); `FittedBVAR.predictive_draws(data, span, draws, seed)` (joint paths) | VAR-based shocks: a Bayesian VAR's paths are available now; a least-squares VAR's simulated paths are not (a **gap** for phase 2) |
| Heat maps | `surveillance_heatmap`, `figures.Heatmap` | the stress-test heat map's drawing |
| Reports and provenance | `Report`, `Report.from_template`, `Provenance`, the validation register (`@pytest.mark.reference`, `docs/reference/validation-register.md`) | the DSA's report and its appendix; the checks of section 9 registered |
| Data | `sdmx://IMF/...` through `https://api.imf.org/external/sdmx/2.1` and `worldbank://` (`pymetrix.ext.connectors`); `pymetrix-psets` for national databases; vintages (`read_vintages`) | WEO and GFS series if the IMF's SDMX service carries them as dataflows *(verify: not checked, the hosts were not reachable)*; the World Bank's International Debt Statistics through its API *(verify)* |

What is missing in core for the stochastic phase: `Model.solve(errors=...)` resamples single periods, not blocks; and
`run_draws` is not in `pymetrix.extension` (plugins import core only through it and the stable modules,
`extension.STABLE`). Section 8 lists the core changes.

## 4. The design

### Objects (`pymetrix_fiscal`)

Specifications, settings, data and results are separate (concepts.md, principle 2):

- **`DebtProfile`** (data): the debt stock and its composition by year — total, local- and foreign-currency shares
  (by currency where needed), effective interest rates or interest paid, amortisation by year, short-term debt,
  the exchange rate (end of period and average), nominal and real GDP, revenue, exports. Built from a `Dataset` by
  naming its series (`DebtProfile.from_data(data, debt="ggxwdg", gdp="ngdp", ...)`), so the recorded call keeps the
  mapping and the data's provenance. Optional loan-level terms for present values (phase 3).
- **`Assumptions`** (specification): projected paths for g, π, i_d, i_f (or the terms of new borrowing, from which
  effective rates follow), ε, pb, sfa and the financing mix; each with its source and a note, as a `ForecastRound`
  records judgement. `Assumptions.from_round(round)` takes them from a forecast round.
- **`DSA`** (specification): a profile, assumptions, a horizon (`span`) and the conventions (`exchange="end"` or
  `"average"`; `timing`). Frozen, so a step replays it.
- **`StressTests`** (settings): which tests, their sizes in standard deviations or in units, durations, and the
  historical window for the standard deviations; presets `StressTests.mac2013()`, `StressTests.lic_dsf()` (phase 3)
  and the user's own.

Results, each with `provenance`, `summary()` and views:

- **`DebtPath`**: the projected (and historical) debt ratio and its drivers, the decomposition of each year's
  change (fields `contributions`, a DataFrame by year and component that sums to the change), GFN and its parts,
  the debt-stabilising primary balance, and the history's residual.
- **`StressTestResult`**: a `ScenarioSet` of `DebtPath`s (baseline first), a table of each indicator by test and
  year, and the largest deviation per indicator.
- **`StochasticDSA`**: draws of debt (and GFN) by draw and year, the baseline, percentiles at given coverages, the
  fan chart width, the probability of debt not stabilising, the probability debt exceeds a level, the
  `BootstrapReport` (or the sampler's report) and the seed.
- **`FrameworkAssessment`** (phase 3): the framework's indicators, thresholds, breaches and mechanical signals, with
  the guidance note's version named; never a final rating.

### Verbs

```python
from pymetrix import Dataset, Bootstrap
from pymetrix_fiscal import DebtProfile, Assumptions, DSA, StressTests

profile = DebtProfile.from_data(data, debt="debt", gdp="ngdp", real_gdp="rgdp", fx_share="fx_share",
                                interest="interest", exchange_rate="lcu_per_usd", primary_balance="pb")
dsa = DSA(profile, Assumptions.from_round(store.load("2026-10")), span=("2026", "2031"))
path = dsa.project()                              # DebtPath: debt, contributions, GFN, debt-stabilising balance
history = dsa.decompose(("2010", "2025"))         # the identity applied to the data, with the residual
tests = dsa.stress(StressTests.mac2013())         # StressTestResult
fan = dsa.simulate(draws=10000, seed=0, workers=4, coverage=(0.5, 0.9),
                   shocks="bootstrap", bootstrap=Bootstrap("block", block_length=2),
                   window=("2000", "2025"), reaction=None)     # StochasticDSA
fan.width(); fan.p_not_stabilising(horizon=5); fan.plot()
```

Argument names follow the conventions: `draws`, `seed` (0 by default), `workers`, `coverage` for bands, `span` for
the horizon, `bootstrap=` taking a `Bootstrap` or its kind. `shocks=` chooses the method: `"normal"` (historical
moments), `"bootstrap"` (historical deviations, blocks by `bootstrap=`), a fitted VAR or Bayesian VAR, or a
`Solution` with draws (a model's own simulation); `reaction=` a fitted equation or a `FiscalRule` (coefficients on
lagged debt, the gap and optionally a cubic in debt) for an endogenous primary balance.

**One evaluator, two forms.** The identity is evaluated by one vectorised function over draws and years (10,000
draws of ten years are a small array), used by `project`, `stress` and `simulate`. `DSA.to_model()` writes the same
identity as model equations (`Equation`s and identities in a `Model`), so a user can put debt inside a macro model,
solve it with `Scenario`s and simulate it with `Model.solve(draws=...)`; a test checks that both give the same
paths to 1e-12.

### Views and dialogs

Views (`register_view` through `pymetrix.extension`): **Debt path** (history and projection, with the debt-stabilising
balance against the primary balance), **Decomposition** (stacked bars of the contributions with the change as a line),
**Gross financing needs**, **Stress tests** (a chart of the paths and a table), **Heat map** (indicators by test,
coloured against thresholds the user gives or a framework's), **Fan chart** (`figures.Fan`), **Assumptions**,
**Summary**, **Provenance** and, for stochastic results, **Bootstrap**.

Dialogs, registered by the plugin in a **Fiscal** menu (a `MenuLayout`) and a workspace: *Debt profile…* (series
mapping, with a check that the identity holds on history within a tolerance, listing the years where it does not),
*Debt sustainability…* (assumptions as an editable grid, prefilled from a forecast round or historical averages),
*Stress tests…*, *Stochastic DSA…* (method, draws, seed, block length, window, coverage, workers) and, in phase 3,
*MAC SRDSF indicators…* and *LIC DSF assessment…*. Each writes a recorded call.

### Where it sits

`packages/pymetrix-fiscal`, distribution `pymetrix-fiscal`, import `pymetrix_fiscal`, offered as `pymetrix[fiscal]`.
The rationale in short: the owner's rule for new domain toolkits; a distinct audience (fiscal and debt analysts)
that will also want cyclically adjusted balances and financial programming; framework parameters (thresholds,
weights) that change on the IMF's and World Bank's timetable, not pymetrix's, so the plugin can release on its own;
and no extra dependencies, so `[all]` can include it. Its imports from core are `pymetrix.extension` and the stable
modules (`pymetrix`, `pymetrix.data`, `pymetrix.figures`, `pymetrix.output`, `pymetrix.metadata`, `pymetrix.errors`,
`pymetrix.commands`, `pymetrix.estimation`); `tests` checks that as `new_plugin`'s do.

## 5. How it uses the stochastic machinery

- **Historical shocks.** From the profile's history: deviations of each driver from its mean (or from a smoother
  trend), a frame of years by driver. `shocks="normal"` draws from their covariance; `shocks="bootstrap"` draws
  blocks of years with `block_indices` (moving or stationary blocks), through `run_draws` so the draws are made in one
  stream from `seed` before any evaluation and the `BootstrapReport` records the kind, block length, draws and seed.
- **Correlated drivers by construction.** Drawing whole years keeps the contemporaneous correlation of growth,
  interest rates, the exchange rate and the primary balance; blocks keep their short-run dependence.
- **VAR shocks.** A `FittedBVAR`'s `predictive_draws` gives joint paths now. A least-squares VAR needs a public method
  returning simulated paths (with `bootstrap=` for parameter uncertainty): a small core addition (section 8).
- **Model shocks.** A `Solution` with `simulation` (from `Model.solve(draws=...)`) supplies paths of the drivers; the
  identity is applied to each draw.
- **Draws that fail** (a negative GDP level, a reaction function that explodes) are counted and reported, as the
  bootstrap's failed fits are.

## 6. Data inputs

- **History:** WEO (debt, primary balance, GDP, deflator), GFS (interest, composition), IFS (exchange rates)
  through `sdmx://IMF/...` if the IMF's SDMX 2.1 service carries those dataflows *(verify; the connector's endpoint is
  `api.imf.org/external/sdmx/2.1`)*; the World Bank's International Debt Statistics through `worldbank://`
  *(verify)*; national data by file or `psets://`.
- **Composition and amortisation:** from the debt office's recording system exports (the Commonwealth Secretariat's
  Meridian, UNCTAD's DMFAS) as CSV or Excel; a documented column layout and an example file (phase 1), readers for
  their export formats later if users ask.
- **Assumptions:** a `ForecastRound` or the user's grid.
- **Framework inputs** (phase 3): CPIA and the composite indicator's other inputs, supplied by the user with sources.
- An example dataset for a fictional country ships with the plugin (`ExampleDataset`), so help pages and the lab run
  without network access.

## 7. In the app

A Fiscal workspace: data, Debt profile…, Debt sustainability…, Stress tests…, Stochastic DSA…; each result window
with the views above; Next steps from a `DebtPath` to stress tests, simulation and a report; a `dsa_brief` report
template (debt path, decomposition, stress-test table, fan chart, assumptions and provenance appendix).

## 8. Core changes needed

All additive:

1. **`pymetrix.extension` exports `run_draws`, `block_indices` and `resample_errors`** (API 1.13), so the plugin uses
   the bootstrap engine without importing `pymetrix.bootstrap` directly. `Bootstrap` and `BootstrapReport` are already
   in `pymetrix`'s namespace.
2. **A public path-draws method on `FittedVAR`** (as `FittedBVAR.predictive_draws`), with `bootstrap=` for
   parameter uncertainty; useful beyond the DSA.
3. **Block resampling in `Model.solve(errors=...)`** (an optional `block_length`), so a model-based stochastic DSA
   can draw blocks as the SRDSF does. Phase 2; optional if phase 2 uses the plugin's own evaluator only.

## 9. Validation

Each check is a test with `@pytest.mark.reference(...)` in the plugin's tests, so it appears in the validation
register.

1. **Formulas by hand.** The identity, the decomposition (contributions summing to the change, to 1e-12), the
   debt-stabilising balance and GFN on small examples worked by hand, and the special cases (zero foreign-currency
   debt; zero growth and inflation; a pure depreciation) against Escolano's (2010) formulas.
2. **The IMF's Debt Dynamics Tool** (Acosta-Ormaechea and Martinez 2021; an Excel tool with a 32-page manual; it
   projects the debt ratio with local- and foreign-currency debt and simulates 1,000 shocked paths over a 12-year
   horizon from normal shocks, *verified* from search): its worked example's deterministic paths to the printed
   digits; its stochastic percentiles within Monte Carlo error, or exactly if the tool's draws can be exported and
   fed in as given shocks.
3. **Published country DSAs.** An SRDSF country report (for example IMF Country Report 26/25, which prints the
   fanchart metrics) and a joint LIC DSA: baseline paths and decomposition tables from the report's own printed
   assumptions, to the printed decimals; stress-test paths where the report prints their definitions; the fan-chart
   metrics only approximately (the history window and blocks are not printed), with the tolerance stated; the LIC
   DSF's mechanical signals exactly, given the report's PV ratios and the thresholds.
4. **An independent implementation.** debtkit (R, MIT licence, on CRAN; decomposition, debt-stabilising balance,
   stress tests, Monte Carlo fan charts and heat maps, *verified* from its CRAN listing): the same inputs through both,
   deterministic outputs to 1e-10, fan-chart percentiles from the same normal draws. Others found:
   `eu-debt-sustainability-analysis` (Python; a replication of the European Commission's DSA by Darvas, Welslau and
   Zettelmeyer's Bruegel work, deterministic and stochastic classes; its licence was not confirmed) and a Python port
   of the IMF's teaching "Tiny DSA" workbook (`py-tiny-dsa`; licence not checked). No open-source code from the IMF,
   the World Bank or the ESM was found.
5. **Recovery.** Stochastic DSA on shocks from a known distribution: the simulated percentiles converge to the
   analytic ones (a one-currency identity with normal shocks and no reaction function has a computable distribution
   one year ahead).

## 10. A how-to page and a teaching lab

- **How-to (`assess-debt-sustainability.md`, in the plugin's help topics):** load the example country; map the
  profile; check the identity on history; project from a forecast round; read the decomposition; run the standard
  stress tests; simulate a fan chart; make the brief. Both "In the app" and "In code" sections, as the existing
  how-to pages.
- **Lab (an exercise pack in the plugin):** (1) compute one year's debt change by hand and check it against
  `decompose`; (2) find the debt-stabilising balance and explain why r − g matters; (3) a 30 per cent depreciation
  with 60 per cent foreign-currency debt; (4) estimate a Bohn reaction function and test ρ > 0; (5) compare fans from
  normal and bootstrapped shocks and explain the asymmetry; (6) read the result against the LIC DSF thresholds and
  discuss what the mechanical signal leaves to judgement.

## 11. Phases and size

Rough figures for one developer who knows the codebase; tests about as much again.

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 1 | The plugin's skeleton; `DebtProfile`, `Assumptions`, `DSA`; the identity and decomposition; GFN; debt-stabilising balance; stress tests (generic and the 2013 MAC set); views, dialogs, help, example data; checks 1, 2 (deterministic) and 4 | 1,800 | 15–20 |
| 2 | `simulate`: normal, bootstrap (blocks), BVAR/VAR, model draws; reaction functions; `StochasticDSA` and its metrics; the core additions of section 8; checks 2 (stochastic) and 5 | 1,200 | 12–18 |
| 3 | Framework modules: SRDSF medium-term metrics and GFN financeability; LIC DSF indicators (PVs from loan terms), thresholds, signals and granularity; presets of their stress tests; check 3 | 1,500 | 15–22 |
| **Total** | | **about 4,500** | **about 40–60** |

Phase 1 alone is useful: a recorded, auditable deterministic DSA with its decomposition and stress tests.

## 12. Left out, and risks

- **Left out:** the final risk ratings and sustainability assessments (judgement); the SRDSF near-term probability
  model unless its coefficients are published; debt management strategy (cost–risk analysis of borrowing
  strategies, the MTDS tool's domain); sub-national debt; contingent-liability models beyond a stated shock; the
  long-term modules (demographics, climate). Each a **gap** when the plugin is built.
- **Risks:** framework revisions (the LIC DSF review of 2026) make phase 3 a moving target: version the presets by
  guidance note; mistaking a reimplementation for the official tool: every framework result says which guidance note
  it follows and that it is not an IMF or World Bank product; data definitions (debt coverage, gross or net) that
  differ between sources: the profile records coverage and the identity check flags mismatches.

## 13. Open questions for the owner

1. **Which framework first in phase 3, the LIC DSF or the MAC SRDSF?** *Recommendation:* the LIC DSF: it matches the
   primary audience, its thresholds and signals are mechanical and published, and the 2026 review will publish a new
   guidance note that can be added as a second preset.
2. **Phase 3 at all, or the generic toolkit only?** *Recommendation:* build phases 1 and 2 first and decide after a
   user (a ministry or a central bank) has tried them.
3. **Reimplementing institutional frameworks.** *Recommendation:* reimplement only from published guidance notes and
   papers, copy no template content, name each result "computed following [note]", and ask the IMF's and World
   Bank's DSA teams informally whether they object or would review the checks.
4. **Loan-level data and present values.** Phase 3's PVs need creditor or loan terms. Accept a documented CSV layout
   only, or readers for Meridian and DMFAS exports? *Recommendation:* the layout only, until a user asks.
5. **Annual only?** *Recommendation:* yes; quarterly fiscal data are rarely complete enough in the target countries.
6. **Priority against the multivariate filter** ([multivariate-filter.md](multivariate-filter.md))? The DSA uses the
   output gap only for cyclically adjusted balances and reaction functions, so the two can proceed independently.
   *Recommendation:* DSA phase 1 first; it stands alone.

## References

- Acosta-Ormaechea, S. and L. Martinez (2021), "A Guide and Tool for Projecting Public Debt and Fiscal Adjustment
  Paths with Local- and Foreign-Currency Debt", IMF Technical Notes and Manuals 2021/005.
  <https://www.imf.org/en/Publications/TNM/Issues/2021/05/28/A-Guide-and-Tool-for-Projecting-Public-Debt-and-Fiscal-Adjustment-Paths-with-Local-and-460153>
- Berti, K. (2013), "Stochastic public debt projections using the historical variance-covariance matrix approach
  for EU countries", European Economy Economic Papers 480. <https://ideas.repec.org/p/euf/ecopap/0480.html>
- Bohn, H. (1998), "The behavior of U.S. public debt and deficits", *Quarterly Journal of Economics* 113(3),
  949–963.
- Bouabdallah, O., C. Checherita-Westphal, T. Warmedinger, R. de Stefani, F. Drudi, R. Setzer and A. Westphal
  (2017), "Debt sustainability analysis for euro area sovereigns: a methodological framework", ECB Occasional Paper
  185 (the search found it as an Occasional Paper, not a Working Paper; the English file's address not confirmed).
- Celasun, O., X. Debrun and J. D. Ostry (2006), "Primary surplus behavior and risks to fiscal sustainability in
  emerging market countries: a 'fan-chart' approach", *IMF Staff Papers* 53(3); IMF Working Paper 06/67.
  <https://www.imf.org/en/publications/wp/issues/2016/12/31/primary-surplus-behavior-and-risks-to-fiscal-sustainability-in-emerging-market-countries-a-18930>
- Coverdale, C. (2026), debtkit: Debt Sustainability Analysis and Fiscal Risk Assessment, R package (MIT).
  <https://cran.r-project.org/web/packages/debtkit/index.html>
- Escolano, J. (2010), "A Practical Guide to Public Debt Dynamics, Fiscal Sustainability, and Cyclical Adjustment of
  Budgetary Aggregates", IMF Technical Notes and Manuals 2010/002.
  <https://www.imf.org/en/publications/tnm/issues/2016/12/31/a-practical-guide-to-public-debt-dynamics-fiscal-sustainability-and-cyclical-adjustment-of-23498>
- European Stability Mechanism (2023), "The stochastic debt fanchart in the IMF's Sovereign Risk and Debt
  Sustainability Framework", conference slides, 30 November 2023.
  <https://www.esm.europa.eu/system/files/document/2024-01/ESM-20231130%20%28IMF%2C%20Stochastic%20DSAs%29%20v2.pdf>
- Ghosh, A. R., J. I. Kim, E. G. Mendoza, J. D. Ostry and M. S. Qureshi (2013), "Fiscal fatigue, fiscal space and debt
  sustainability in advanced economies", *Economic Journal* 123, F4–F30. <https://ideas.repec.org/a/ecj/econjl/vy2013ipf4-f30.html>
- Gill, I. and B. Pinto (2024), "Making the Market Access Countries' Debt Sustainability Framework Relevant for
  Emerging Markets", World Bank Policy Research Working Paper 10831. <https://ideas.repec.org/p/wbk/wbrwps/10831.html>
- IMF (2013), "Staff Guidance Note for Public Debt Sustainability Analysis in Market-Access Countries".
  <https://www.imf.org/external/np/pp/eng/2013/050913.pdf>
- IMF (2021), "Review of the Debt Sustainability Framework for Market Access Countries", Policy Paper 2021/003.
  <https://www.elibrary.imf.org/view/journals/007/2021/003/article-A001-en.xml>
- IMF (2022), "Staff Guidance Note on the Sovereign Risk and Debt Sustainability Framework for Market Access
  Countries", Policy Paper 2022/039.
  <https://www.imf.org/en/publications/policy-papers/issues/2022/08/08/staff-guidance-note-on-the-sovereign-risk-and-debt-sustainability-framework-for-market-521884>
- IMF, "Sovereign Risk and Debt Sustainability Analysis for Market Access Countries" (the framework's page, with the
  public template). <https://www.imf.org/en/publications/dsa/sovereign-risk-and-debt-sustainability-analysis-for-market-access-countries>
- IMF (2026), Republic of Poland: Article IV consultation, Country Report 26/25 (an SRDSF application with fanchart
  metrics). <https://www.imf.org/-/media/files/publications/cr/2026/english/1polea2026001-source-pdf.pdf>
- IMF and World Bank (2018), "Guidance Note on the Bank-Fund Debt Sustainability Framework for Low Income Countries"
  (dated 26 December 2017; published February 2018).
  <https://www.imf.org/-/media/files/publications/pp/2017/pp122617guidance-note-on-lic-dsf.pdf>
- IMF and World Bank (2026), "2026 Review of the LIC DSF", background note for public consultation.
  <https://www.imf.org/-/media/files/about/partners/cso/2026-lic-dsf-review-background-note-for-public-consultation.pdf>
- Welslau, L. et al., eu-debt-sustainability-analysis (Python replication of the European Commission's DSA, with the
  Bruegel work of Darvas, Welslau and Zettelmeyer 2024). <https://github.com/lennardwelslau/eu-debt-sustainability-analysis>

Not yet confirmed and so not cited as fact: the SRDSF's index weights, normalisations and cut-offs; the near-term
model; the LIC DSF composite indicator's weights and cut-offs and its 5 per cent discount rate; the licences of the
IMF and World Bank templates and of the EU DSA replication. DOIs are left out until `scripts/check_references.py`
confirms them.
