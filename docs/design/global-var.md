# Global VARs: a GVAR toolkit for `pymetrix-macro`

> **Status (3 December 2026).** A scoping note for the owner; nothing built. The owner has decided that the macro
> stack becomes the `pymetrix-macro` plugin after the 0.1.0a24 release ([plugin-split.md](plugin-split.md), on
> `design/plugin-split-2`), so the global VAR is proposed for that plugin, built after it exists. Section 4 says what
> the core must add first; most of it is small and useful on its own. The facts about R packages were checked on
> CRAN on 3 December 2026; the papers, the GVAR Toolbox's site and the Mohaddes–Raissi dataset's site could not be
> reached from this environment, and what depends on them is marked *(unconfirmed)*.

Design note, 3 December 2026 · pymetrix 0.1.0a23 at `main` e5d38d7 · extension API 1.12 · a proposal · builds on
VECMs (`pymetrix.vecm`), VARs and generalised impulse responses (`pymetrix.var`), the bootstrap engine
([bootstrap.md](bootstrap.md), `pymetrix.bootstrap`), multi-country links in models (`pymetrix.models.links`),
scenarios (`pymetrix.models.scenario`, `pymetrix.sweeps.ScenarioSet`), the plugin split, the concepts
([../concepts.md](../concepts.md)) and the naming conventions ([../notes/api-conventions.md](../notes/api-conventions.md)).
The generalised variance decomposition and connectedness it shares are in [network-analysis.md](network-analysis.md).

## Decisions

The owner decided, on 3 December 2026:

1. **Timing** (question 1): phase 0, the core prerequisites, starts after the 0.1.0a24 release, queued behind the
   macro split's stage 1; phase 1 starts only in `packages/pymetrix-macro`, after the split.
2. **Contacting the authors** (question 5): only once GVAR work begins (phase 1 under way), not before.

Questions 2, 3, 4 and 6 in section 11 are still open.

## The question

How does a shock in one economy (a US monetary tightening, a fall in China's growth, an oil supply shock) reach the
others? The global VAR (GVAR) of Pesaran, Schuermann and Weiner (2004) and Dees, di Mauro, Pesaran and Smith (2007)
answers it with a model small enough to estimate: one VAR per country in its own variables and in trade-weighted
"foreign" averages of the others' (a VARX*), each estimated on its own, with the foreign variables treated as weakly
exogenous, and then stacked and solved together through the trade weights as one global model. It is the workhorse
of international spillover analysis in central banks and the IMF, mostly through a MATLAB toolbox. What would
`pymetrix-macro` need to estimate, test, solve and simulate a GVAR with every step recorded, how much of it already
exists, and what must the core add first?

## Short answer

- **A GVAR in `pymetrix-macro`**, after the split (owner's decision), as a `GVAR` specification and a `FittedGVAR`
  result: country VECX* models with weakly exogenous foreign variables (fixed or time-varying trade weights for
  building them, fixed weights for solving), global variables (oil) and a dominant unit, cointegration rank by
  country, weak-exogeneity tests, the stacked and solved global model, generalised impulse responses (GIRFs) and
  generalised variance decompositions (GFEVDs), structural shocks within one country, persistence profiles,
  scenarios and conditional forecasts, and sieve-bootstrap bands.
- **Much of it exists.** Country models are `VECM(variables, exog=..., exog_coint=...)` (`pymetrix.vecm`): it already
  takes exogenous series inside and outside the cointegrating relations through statsmodels. Generalised responses
  are `FittedVAR.girf`'s arithmetic; the bootstrap engine's `run_draws` gives the draws, seeds, workers and report;
  `models.links.Link` already solves models per entity linked by trade weights; `ScenarioSet` compares scenarios.
- **What the core lacks** (section 4): the Johansen rank tests ignore exogenous series (`johansen` is called without
  them), so ranks with weakly exogenous I(1) variables need the Pesaran, Shin and Smith (2000) statistics and their
  critical values (simulated, as core already does for ADF and Engle–Granger); a `FittedVECM` cannot yet give its
  levels form with the exogenous variables' coefficients; and there is no VAR *process* object (coefficients and a
  covariance, without estimation data) to give the stacked model irf, girf, fevd, forecasts and connectedness. About
  1,100 lines and 10–14 days, all useful outside the GVAR.
- **Data.** The Mohaddes–Raissi GVAR database (quarterly, 1979Q2–2019Q4 in its latest version, as BGVAR's manual
  describes it) is what users will have. Its terms of use could not be read *(unconfirmed)*, so pymetrix ships a
  reader for the user's downloaded file and a small synthetic example, not the data.
- **No code from the GVAR Toolbox** (Smith and Galesi; MATLAB). Its licence could not be read *(unconfirmed)*;
  everything is reimplemented from the papers. Its published examples are a validation target if they can be
  obtained.
- **Validation** (section 8): identities of the stacked model to 1e-12; country estimates against statsmodels and a
  hand reduced-rank regression; R's BGVAR (2.7.0, GPL-3, verified on CRAN) for the stacking, GIRFs and its
  Lanne–Nyberg GFEVD given the same coefficients, and for the Bayesian variant; R's GVARX (GPL ≥ 2, archived on CRAN
  in August 2026, verified) as a second classical implementation; the published tables of Dees et al. (2007) where
  their data can be obtained; recovery from a simulated GVAR.
- **Bayesian GVARs** (Crespo Cuaresma, Feldkircher and Huber 2016; Feldkircher and Huber 2016; BGVAR) come later,
  on the core's Bayesian VAR priors.
- **Size** (section 10): core prerequisites 10–14 days; the plugin's classical GVAR 30–44 days (phases 1–3); the
  Bayesian GVAR another 15–22.

## Conventions in this note

- **Verified** means checked on 3 December 2026 against the source named: CRAN's package page or reference manual, an
  archived package's DESCRIPTION file on CRAN, or pymetrix's code on `main` e5d38d7.
- *(unconfirmed)* marks a fact not checked against its primary source, with the reason. Publishers' sites, the GVAR
  Toolbox's site and mohaddes.org were unreachable (connection refused by this environment's network); each such
  fact must be checked before a test or a help topic relies on it.
- **Inferred** marks a judgement of this note.
- No DOI is given; they are added with the help topics, once `scripts/check_references.py` confirms them.
- Names follow the API conventions: `periods`, `coverage`, `draws`, `seed=0`, `workers`, `bootstrap=`, `span`;
  `shock` and `response` for responses; `weights` for trade weights, as `Link` already names them.

## 1. The model

*(The model as the GVAR literature states it, written from the papers' well-known form; the papers themselves were
not reachable, so equation numbers and the papers' exact notation are unconfirmed.)*

- **Country models.** For country i = 0, …, N with k_i domestic variables x_it (output, inflation, interest rates,
  real exchange rate, equity prices), foreign variables x*_it = Σ_j w_ij x_jt (w_ii = 0, Σ_j w_ij = 1, usually trade
  shares) and global variables ω_t (oil prices), a VARX*(p_i, q_i):

  ```text
  x_it = a_i0 + a_i1 t + Σ_{l=1..p_i} Φ_il x_i,t-l + Λ_i0 x*_it + Σ_{l=1..q_i} Λ_il x*_i,t-l + (ω terms) + u_it
  ```

  estimated in error-correction form, x*_it weakly exogenous, by reduced-rank regression with the foreign variables
  in the cointegrating space (Pesaran, Shin and Smith 2000; their case IV, an unrestricted intercept and a trend
  restricted to the relations, is the usual choice in GVARs *(unconfirmed)*).
- **Weak exogeneity tests.** For each foreign and global variable, a regression of its difference on the country's
  estimated error-correction terms and lagged differences; an F test that the error-correction coefficients are zero
  (Johansen 1992; Harbo, Johansen, Nielsen and Rahbek 1998, as Dees et al. 2007 apply it *(unconfirmed)*).
- **The dominant unit.** The US model usually omits some foreign variables (foreign interest rates, sometimes the
  foreign real exchange rate) and includes the oil price as endogenous; other countries take oil as weakly
  exogenous (Dees et al. 2007 *(unconfirmed in detail)*); Chudik and Pesaran (2013) formalise dominant units.
- **Stacking and solving.** With z_it = (x_it', x*_it')' = W_i x_t (W_i the link matrix of country i's weights), each
  model reads A_i0 z_it = a_i0 + a_i1 t + Σ_l A_il z_i,t-l + u_it; stacking gives G x_t = a_0 + a_1 t + Σ_l H_l x_t-l
  + u_t and, when G is invertible, the global VAR x_t = G^{-1}(…) + G^{-1} u_t. The global residual covariance Σ_u is
  estimated from all countries' residuals together (not block-diagonal: cross-country correlation is allowed).
- **Stability.** The global model's eigenvalues: with cointegration some lie on the unit circle (as many as the
  number of stochastic trends); the others must be inside.
- **Analysis.** GIRFs (Pesaran and Shin 1998) of the global model: ψ_j(n) = F_n G^{-1} Σ_u e_j / √(e_j'Σ_u e_j),
  F_n the global moving-average weights; structural GIRFs with one country's shocks identified (a recursive order
  within the US model, say) and the rest generalised (Dees et al. 2007 *(unconfirmed)*); GFEVDs, which do not add up
  to one, optionally normalised (Lanne and Nyberg 2016, as BGVAR's `gfevd` does: verified in its manual); persistence
  profiles of the cointegrating relations (Pesaran and Shin 1996); forecasts and conditional forecasts; scenario
  simulation.
- **Bands** by a sieve bootstrap of the global model: residuals of the stacked model resampled, data rebuilt
  recursively with the solved GVAR, every country model re-estimated (ranks held fixed), re-stacked and re-solved,
  unstable draws discarded and counted (Dees et al. 2007 *(unconfirmed in detail)*).
- **Weights.** Fixed weights (an average of trade flows over a few years) to build the foreign variables and to solve;
  or time-varying weights (each year's flows, or moving averages) to build the foreign variables for estimation, with
  the model solved at the weights of a chosen year. Financial weights for financial variables are a variant.

## 2. Who it is for

International and research departments of central banks and ministries, and IMF and regional surveillance teams:
spillovers from the US, the euro area and China; commodity shocks; scenario analysis for outlooks. Lower-income
countries are often the "rest of the world" in published GVARs; a GVAR they can run themselves with their own
country's model in detail is the use case pymetrix's audience adds *(inferred)*.

## 3. What pymetrix has today (read from the code, 3 December 2026)

| Piece | Where | What the GVAR gets from it |
| --- | --- | --- |
| VECM with exogenous series | `vecm.VECM(variables, lags, rank, deterministic, exog=(), exog_coint=(), seasons, ...)`: `exog` "unrestricted exogenous expressions", `exog_coint` "exogenous expressions inside the cointegrating relations"; estimated by statsmodels' `VECM` (`exog=X, exog_coint=XC`); `FittedVECM` with `alpha`, `beta`, `relations()`, `irf` (with a residual bootstrap), `fevd`, `historical_decomposition`, `forecast`, `recursive_eigenvalues`, `fluctuation_test` | the country VECX*: x*_{t-1} in `exog_coint`, Δx*_t and its lags as `exog` expressions (`d(ys)`, `d(ys[-1])`); the estimator is the reduced-rank regression with the foreign variables in the relations *(inferred from statsmodels' handling of `exog_coint`, which `FittedVECM.relations()` reads at t − 1; to be confirmed by test against a hand reduced-rank regression)* |
| Johansen tests | `vecm.johansen(data, variables, lags, det_order, signif, span)` on statsmodels' `coint_johansen`, which takes no exogenous series; `VECM.fit(rank="trace")` calls it **without** `exog` or `exog_coint` | **a gap**: the rank chosen for a VECX* is that of a closed system; the PSS (2000) statistics and critical values are needed |
| Levels form | `FittedVECM.coefs` (the levels VAR of the endogenous variables), `_deterministic()` | **a gap**: the exogenous variables' coefficients in levels (Λ_i0, Λ_il) are not given |
| VARX in levels | `VAR(variables, lags, exog=("ys", "ys[-1]"))`: exogenous expressions with lags; `FittedBVAR` through `VAR.fit(method=...)` | country VARX* in levels for a GVAR in levels (and the Bayesian variant) |
| Generalised IRFs | `FittedVAR.girf` and `_generalised(A, sigma, periods, cumulative)` with bootstrap bands; `girf.generalised_irf` for nonlinear models | the GIRF arithmetic, once the global model is a VAR process |
| Generalised FEVD | `quantile_var.generalised_fevd_shares` (to move to `var_decompositions`, [network-analysis.md](network-analysis.md)) | the GFEVD, and with it the GVAR's connectedness table |
| Conditional forecasts | `FittedVAR.conditional_forecast` (`var._conditional_moments`, `_condition_list`) | conditional forecasts of the global model (an oil price path) |
| The bootstrap engine | `bootstrap.run_draws`, `resample_errors`, `block_indices`, `BootstrapReport`, `provenance_with` | the sieve bootstrap's draws in one stream, workers, failure accounting, the report |
| Multi-country links | `models.links.Link(name, variable, weights)` in `Model(..., over="country", links=[...])`: foreign variables as trade-weighted averages (a matrix or `{entity: {partner: weight}}`), the entities solved jointly by fixed-point iteration with Anderson acceleration, stochastic simulation with links; fixed weights | the GVAR written as a `Model` for scenarios and simulation; moves to `pymetrix-macro` with group B |
| Scenarios | `Scenario` (`set`, `shift`, `fix`, `hold`/`free`), `sweeps.ScenarioSet` (deviations from a baseline, `impact`, the `policy_brief` template); `ScenarioSet` stays in the core (plugin-split stage 1, item 6) | scenario comparisons of GVAR simulations |
| Tests | `stats.CUSUM`, `CUSUMSQ`, `QuandtAndrews`, `Portmanteau`, `VARNormality`; `ADF`, `KPSS` and the simulated null distributions in `stats.adf_arrays` | the country diagnostics (unit roots, breaks, residual serial correlation); the pattern for simulating PSS critical values |
| Panels | `Dataset` with an entity axis; `data.entity(key, by=)` | country data in one panel; foreign variables computed per country |

Nothing in pymetrix builds foreign-variable series from a panel and weights outside a `Model`, tests weak
exogeneity, stacks country models, or reads the GVAR database.

## 4. What core needs

All additive; each useful outside the GVAR, so built in the core before or alongside the macro split.

1. **Johansen tests with weakly exogenous I(1) variables** (Pesaran, Shin and Smith 2000): `johansen(...,
   exog_coint=, exog=)` and `VECM.fit(rank="trace")` using them. The trace and maximum-eigenvalue statistics come
   from the same reduced-rank regression; the critical values depend on the number of exogenous I(1) variables and
   the deterministic case. PSS tabulated them *(unconfirmed which cases and sizes)*; the GVAR Toolbox is said to use
   MacKinnon, Haug and Michelis (1999)-style response surfaces *(unconfirmed)*. Proposed: critical values simulated
   once by the method of `stats.adf_arrays` (random walks of the sample's dimensions, many replications) and stored as
   a table, with a test that reproduces a printed PSS value. About 400 lines, 4–6 days.
2. **`FittedVECM.levels_form()`**: the VARX* in levels, A_0 (the contemporaneous foreign coefficients), the lag
   matrices for domestic and foreign variables, and the deterministic terms, from statsmodels' estimates (α, β
   including the `exog_coint` rows, Γ, the `exog` coefficients); a test that it reproduces the fitted values. About
   150 lines, 1–2 days.
3. **`VARProcess`**: a VAR given by coefficients, deterministic terms and a covariance, with names: `irf`, `girf`,
   `fevd(generalised=)`, `connectedness`, `forecast`, `conditional_forecast`, `simulate(draws, seed)`, `eigenvalues`,
   `is_stable`. Built by factoring today's `FittedVAR` methods so both share the code (`FittedVAR.process()` returns
   one). The GVAR's global model is one; so is a DSGE-VAR's, and the DSA note's VAR path draws would use its
   `simulate` *(inferred)*. About 450 lines, 4–5 days.
4. **Foreign variables from a panel**: `foreign_variables(panel, variables, weights, by="country")` returning the
   x*_it series (fixed weights, or a weights panel by year), so country models can be fitted before any `Model`
   exists; `Link` (moving to the plugin) and this share the weights' parsing, which stays in the core. About 100 lines,
   1 day.
5. **`pymetrix.extension`**: `run_draws`, `resample_errors` (as the fiscal note also asks, API 1.13), and whatever of
   the above is not exported by `pymetrix` itself.

Total about 1,100 lines and 10–14 days.

## 5. The design (`pymetrix_macro.gvar`)

### Objects

- **`TradeWeights`** (data): an N × N matrix by year (or one matrix), from bilateral flows (`from_flows(flows,
  years=(2014, 2016))` averages and normalises rows), with `matrix(year)`, the source and the years recorded;
  financial weights the same way.
- **`CountrySpec`** (specification): a country's domestic variables, foreign variables (default: the same names
  starred), global variables (weakly exogenous or endogenous), lags (p, q), deterministic case, rank (a number or
  `"trace"`/`"maxeig"`), and `model="vecm" | "var"` (levels VARX*, for stationary data or the Bayesian variant).
- **`GVAR`** (specification): the country specs (a mapping, or one template with per-country overrides), the
  weights for estimation (`weights`) and for solving (`solve_weights`, default the same, or a year), the dominant
  unit and its global variables, the global variables' own model (a small VARX for oil in the dominant unit's
  feedback, as the literature does *(unconfirmed in detail)*). Frozen; a step replays it.
- **`FittedGVAR`** (result): the fitted country models (`FittedVECM` or `FittedVAR`), their ranks and Johansen
  tables, weak-exogeneity tests, the link matrices, G and the H_l, the global `VARProcess`, Σ_u, the eigenvalues,
  provenance (data, weights with their years, every country's specification and rank, the solver), and the
  diagnostics. Verbs below.
- **Results of analysis:** `IRF` (the existing type) for GIRFs and structural GIRFs, with a country and variable
  index; `FEVD` for GFEVDs (normalised or not, labelled); `PersistenceProfiles`; forecasts as `Dataset`s, as VARs
  give them; `ScenarioSet` for scenarios; `Connectedness` of the global model ([network-analysis.md](network-analysis.md)),
  which with a `Network` view shows the spillover network between countries.

### Verbs

```python
from pymetrix import Dataset, Bootstrap
from pymetrix_macro import GVAR, CountrySpec, TradeWeights, read_gvar_database

panel, flows = read_gvar_database("GVAR_Database_2019Q4.xlsx")           # the user's download (section 6)
weights = TradeWeights.from_flows(flows, years=(2014, 2016))
spec = GVAR({c: CountrySpec(["y", "dp", "r", "eq", "ep"], lags=(2, 1), rank="trace") for c in countries},
            weights=weights, dominant="US", globals={"poil": "US"})
gvar = spec.fit(panel, span=("1979Q2", "2019Q4"))
gvar.ranks; gvar.weak_exogeneity().table(); gvar.eigenvalues(); gvar.summary()
irf = gvar.girf(periods=40, shock=("US", "r"), sign=+1, bootstrap=Bootstrap("residual", draws=1000), coverage=0.9)
gvar.structural_irf(periods=40, country="US", order=["poil", "y", "dp", "r", "eq"])
gvar.gfevd(periods=40, normalise="lanne-nyberg"); gvar.connectedness(periods=10).network()
gvar.persistence_profiles(periods=40)
gvar.forecast(panel, ("2020Q1", "2021Q4")); gvar.conditional_forecast(panel, span, {("US", "poil"): path})
gvar.scenarios({"baseline": None, "oil +50%": {("US", "poil"): shift}}, span)   # a ScenarioSet
gvar.to_model()                                                                 # country equations with Links
```

`gvar.to_model()` writes the solved country models as `Model` equations over `country` with `Link`s, so the whole
scenario toolkit (`Scenario`, `Model.solve(draws=)`, `ScenarioSet`, reports) applies; a test checks that its
deterministic solution equals the `VARProcess`'s to 1e-10.

### Views and dialogs

Views: **Countries** (each country's rank, lags, weak-exogeneity verdicts, residual tests), **Trade weights** (heat
map and the `Network` graph), **Eigenvalues**, **GIRF** (a grid of countries by variable for one shock, with bands),
**GFEVD**, **Persistence profiles**, **Spillover network**, **Provenance**, **Bootstrap**. Dialogs in a Global VAR
workspace of the Model menu: *Trade weights…*, *Global VAR…* (countries and variables as a grid, lags, ranks or tests,
dominant unit), *Weak exogeneity tests*, *Global impulse responses…*, *Global scenarios…*. Each writes a recorded
call, as every dialog does.

## 6. Data

- **The Mohaddes–Raissi GVAR database.** BGVAR's manual (verified) describes the version it ships as `pesaranData`:
  quarterly 1979Q2–2019Q4, 28 countries in that version, real GDP, inflation, short and long rates, equity prices and
  real exchange rates, oil, metals and agricultural prices as global variables, and annual bilateral trade flows
  1980–2016 with weights averaged over them; "It can be downloaded from https://www.mohaddes.org/gvar"; its reference
  is Mohaddes and Raissi's (2018) compilation note for the 1979Q2–2016Q4 vintage. The 2019Q4 vintage's own
  documentation, the number of countries in the full database (33 in the versions commonly cited *(unconfirmed)*),
  its file layout and **its terms of use could not be read** (mohaddes.org was unreachable). Until they are:
  - pymetrix does not ship or download it; `read_gvar_database(path)` reads the user's copy, and its layout is pinned
    by a test on a file the owner supplies;
  - the plugin ships a **synthetic example** (a small GVAR of six fictional economies simulated from a known model,
    with weights), for help pages, the lab and recovery tests;
  - BGVAR redistributes a version under its GPL-3 package licence, but the data's own terms may differ; it is not a
    source for pymetrix's example *(inferred)*.
- **Other sources.** IMF Direction of Trade Statistics for weights and IFS, WEO for the series, through the core's
  `sdmx://IMF/...` connector *(unconfirmed that the IMF's SDMX 2.1 service carries these dataflows, as the DSA note
  also found)*; national data by file.

## 7. In the app

A Global VAR workspace: the panel and flows, *Trade weights…*, *Global VAR…*, then results with the views above;
Next steps from a `FittedGVAR` to GIRFs, scenarios and a report template (`gvar_brief`: weights, ranks, GIRFs of a
chosen shock, GFEVD, spillover network, provenance appendix).

## 8. Validation

Each a test with `@pytest.mark.reference(...)` in the plugin.

1. **Identities.** Stacking: each country's equations are recovered from G and H_l; G x_t reproduces every country's
   fitted values; with N = 1 and no foreign variables the GVAR is the country's VECM; GIRFs of the global
   `VARProcess` against a hand computation; the `to_model()` solution against the process. To 1e-12 (1e-10 for the
   iterative model solution).
2. **Country estimates.** The VECX* against a hand reduced-rank regression (concentrate out Δx*_t, the lags and
   deterministic terms; eigenvalues of the moment matrices), and against statsmodels' `VECM` called directly, to
   1e-10. The PSS rank tests: one printed critical value per case from PSS (2000) *(unconfirmed which tables)* and the
   simulated table's Monte Carlo error.
3. **BGVAR** (R; Boeck, Feldkircher and Huber; 2.7.0, published 10 October 2026, GPL-3, verified on CRAN): its
   `bgvar` estimates country VARX* models in levels with shrinkage priors (MN, SSVS, NG, HS) and optional stochastic
   volatility, and it has `irf`, `fevd`, `gfevd` (Lanne–Nyberg), `hd`, `predict` and `avg.pair.cc` (all verified in
   its manual). For the classical GVAR it is an oracle of the stacking, the GIRFs and the GFEVD given the same
   country coefficients (its posterior means fed to pymetrix's stacking, outputs recorded); for the Bayesian phase,
   an oracle of the estimates within Monte Carlo error on its `pesaranData`. Recorded output only; no code copied.
4. **GVARX** (R; Ho Tsung-wu; 1.4, GPL (≥ 2); archived on CRAN on 21 August 2026 "as requires archived package
   'tsDyn'", verified; tsDyn itself is on CRAN again, 11.0.6, verified): a second classical implementation (its
   DESCRIPTION cites Pesaran, Schuermann and Weiner 2004 and Dees et al. 2007), runnable from the archive for
   recorded output on its bundled data (`PriceVol`, `tradeweight1`, `tradeweightx`: file names verified, contents not
   read). Only its outputs are used.
5. **The GVAR Toolbox's published examples** (Smith and Galesi; MATLAB; version 2.0 is the one commonly cited
   *(unconfirmed)*). Its user guide reportedly prints the estimation output for its default dataset (ranks, weak
   exogeneity statistics, GIRFs); if obtainable, those numbers are the closest thing to a reference. The site was
   unreachable, so whether they are printed, and the toolbox's licence, are *unconfirmed*. Nothing is taken from its
   code; the numbers alone are compared.
6. **Published tables.** Dees et al. (2007): the ranks, weak-exogeneity F statistics and GIRFs on their data (1979Q1–2003Q4 *(unconfirmed)*), if the data are in the journal's data archive *(unconfirmed: not reachable)*; to the printed decimals for
   statistics, by eye with stated tolerance for figures.
7. **Recovery.** Data simulated from a known GVAR (the synthetic example): ranks found, coefficients, GIRFs and
   GFEVDs recovered as T grows; bootstrap bands' coverage in a small Monte Carlo.

## 9. Bayesian GVARs (later)

Country VARX* models in levels with shrinkage priors and stochastic volatility (Crespo Cuaresma, Feldkircher and Huber
2016; Feldkircher and Huber 2016; the BGVAR package and its 2022 companion paper by Boeck, Feldkircher and Huber, as
cited on CRAN, verified). The core's `FittedBVAR` (Minnesota, normal-Wishart, GLP; posterior draws) and `BVARSV`
supply the country estimation for the Minnesota case; the stacking runs per posterior draw, and the bands are
posterior bands. SSVS and Normal-Gamma priors are new to pymetrix (about 500 lines in the core's Bayesian VAR, useful
alone). Phase 4, 15–22 days.

## 10. Phases and size

Rough figures for one developer who knows the codebase; tests about as much again. Inferences from comparable
modules (`vecm`, 865 lines; `models.links`, 285; `bvar`, 759), not measurements.

| Phase | Where | What | Lines | Days |
| --- | --- | --- | --- | --- |
| 0 | core | Section 4: PSS Johansen tests with simulated critical values, `levels_form`, `VARProcess`, `foreign_variables`, extension exports | 1,100 | 10–14 |
| 1 | plugin | `TradeWeights`, `CountrySpec`, `GVAR`, `FittedGVAR`: country estimation, ranks, weak-exogeneity tests, dominant unit and global variables, stacking, solving, eigenvalues; GIRFs, structural GIRFs, GFEVDs, persistence profiles; views, dialogs, help, synthetic example; checks 1, 2, 3 (stacking), 7 (point) | 2,000 | 16–22 |
| 2 | plugin | Sieve bootstrap with `run_draws`; forecasts and conditional forecasts; scenarios and `to_model()`; time-varying weights for estimation; checks 4, 5, 6, 7 (bands) | 1,200 | 10–15 |
| 3 | plugin | `read_gvar_database` for the user's file; the `gvar_brief` report; a how-to page and a lab | 500 | 4–7 |
| 4 | core + plugin | Bayesian GVAR: SSVS and Normal-Gamma priors in the core BVAR; per-draw stacking; check 3 (Bayesian) | 1,400 | 15–22 |
| **Total** | | | **about 6,200** | **about 55–80**; to phase 3, about 40–58 |

**Dependency on the macro split.** Phases 1–3 need `pymetrix-macro` to exist (plugin-split stages 1–4, 14–19 days,
after 0.1.0a24) and `models.links` to be in it; phase 0 does not, and can start now. If the owner prefers not to wait,
phases 1–3 could start as a module inside `models` and move with the rest of group B; the split's stage 0 fence would
need to allow it (question 1).

## 11. Open questions for the owner

1. **Wait for the split, or start inside `models`?** *Recommendation:* build phase 0 in the core now; start phase 1
   only in `packages/pymetrix-macro`, after the split's stage 2, so nothing is moved twice. **Decided:** phase 0 after 0.1.0a24, behind the macro split's stage 1.
2. **Classical first, Bayesian later?** *Recommendation:* yes. The classical VECX* GVAR is the one the literature and
   the Toolbox's users know, and its pieces (PSS rank tests, `VARProcess`) are core gains; the Bayesian variant is a
   priors project on the core BVAR.
3. **The dataset.** Ship nothing but a reader and a synthetic example until the Mohaddes–Raissi database's terms are
   read; then, if they allow redistribution with attribution, offer a fetcher (`gvar://`), not a bundled copy.
   *Recommendation:* as stated; and ask the authors (question 5).
4. **Critical values.** Simulate the PSS critical values for every case and store them (reproducible, one script), or
   type PSS's printed tables? *Recommendation:* simulate, and check a few printed values.
5. **Contacting the authors.** Ask Mohaddes and Raissi about the data's terms, and Smith and Galesi whether the
   Toolbox's example outputs may be used as a test reference? *Recommendation:* yes for both, once phase 1 is under
   way; not a condition for phase 0. **Decided:** once GVAR work begins.
6. **Time-varying weights in the solution.** *Recommendation:* weights of one chosen year in the solution, time-varying
   only for building the foreign variables in estimation (the literature's common practice *(unconfirmed)*); a solution
   with time-varying weights is a time-varying model and is out.

## 12. Left out, and risks

- **Left out:** GVARs with threshold or regime-switching country models; mixed-frequency GVARs; panel-of-countries
  estimation with common factors (CCE-based GVARs; core has `cce` for panels); infinite-dimensional VAR theory beyond
  the dominant unit; global DSGE models. Each a **gap** when the plugin is built.
- **Risks:** the PSS rank tests are the delicate part (small samples, many exogenous variables): ranks are reported
  with the tests and can be set by hand, as the literature often does; an unstable global model after stacking
  (eigenvalues outside the unit circle) is reported with the offending country, never silently "fixed"; the
  dataset's terms block an example on real data, mitigated by the synthetic example; the Toolbox's outputs may not be
  usable as a reference, mitigated by BGVAR, GVARX and recovery tests.

## References

- Boeck, M., M. Feldkircher and F. Huber (2022), "BGVAR: Bayesian Global Vector Autoregressions with shrinkage priors
  in R", *Journal of Statistical Software* 104(9), 1–28 (as cited on BGVAR's CRAN page).
- Chudik, A. and M. H. Pesaran (2013), "Econometric analysis of high dimensional VARs featuring a dominant unit",
  *Econometric Reviews* 32(5–6). *(Not read: unreachable.)*
- Crespo Cuaresma, J., M. Feldkircher and F. Huber (2016), "Forecasting with global vector autoregressive models: a
  Bayesian approach", *Journal of Applied Econometrics* 31(7), 1371–1391 (as cited on BGVAR's CRAN page).
- Dees, S., F. di Mauro, M. H. Pesaran and L. V. Smith (2007), "Exploring the international linkages of the euro
  area: a global VAR analysis", *Journal of Applied Econometrics* 22(1) (as cited in GVARX's DESCRIPTION; volume and
  issue *unconfirmed*).
- Feldkircher, M. and F. Huber (2016), "The international transmission of US shocks: evidence from Bayesian global
  vector autoregressions", *European Economic Review* 81. *(Not read.)*
- Harbo, I., S. Johansen, B. Nielsen and A. Rahbek (1998), "Asymptotic inference on cointegrating rank in partial
  systems", *Journal of Business and Economic Statistics* 16(4). *(Not read.)*
- Johansen, S. (1992), "Cointegration in partial systems and the efficiency of single-equation analysis", *Journal of
  Econometrics* 52(3). *(Not read.)*
- Lanne, M. and H. Nyberg (2016), "Generalized forecast error variance decomposition for linear and nonlinear
  multivariate models", *Oxford Bulletin of Economics and Statistics* 78(4) *(unconfirmed: BGVAR's manual names the
  authors and year only)*.
- MacKinnon, J. G., A. A. Haug and L. Michelis (1999), "Numerical distribution functions of likelihood ratio tests
  for cointegration", *Journal of Applied Econometrics* 14(5). *(Not read.)*
- Mohaddes, K. and M. Raissi (2018), "Compilation, revision and updating of the global VAR (GVAR) database,
  1979Q2–2016Q4", University of Cambridge, Faculty of Economics (mimeo) (as cited in BGVAR's manual); the 2019Q4
  vintage's note *(not read)*.
- Pesaran, H. H. and Y. Shin (1998), "Generalized impulse response analysis in linear multivariate models",
  *Economics Letters* 58(1). *(Not read.)*
- Pesaran, M. H. and Y. Shin (1996), "Cointegration and speed of convergence to equilibrium", *Journal of
  Econometrics* 71(1–2). *(Not read.)*
- Pesaran, M. H., Y. Shin and R. J. Smith (2000), "Structural analysis of vector error correction models with
  exogenous I(1) variables", *Journal of Econometrics* 97(2). *(Not read.)*
- Pesaran, M. H., T. Schuermann and S. M. Weiner (2004), "Modeling regional interdependencies using a global
  error-correcting macroeconometric model", *Journal of Business and Economic Statistics* 22(2) (as cited in GVARX's
  DESCRIPTION; volume and issue *unconfirmed*).
- Smith, L. V. and A. Galesi (2014), *GVAR Toolbox 2.0* (MATLAB), with a user guide *(not read: the site was
  unreachable; version, date and licence unconfirmed)*.

Packages (CRAN pages and files read 3 December 2026): BGVAR 2.7.0 (GPL-3) and its reference manual; GVARX 1.4
(GPL (≥ 2), archived 21 August 2026; DESCRIPTION read from the CRAN archive, code not read); tsDyn 11.0.6 (GPL-2 |
GPL-3). Not reachable: mohaddes.org, the GVAR Toolbox's site, the journals.
