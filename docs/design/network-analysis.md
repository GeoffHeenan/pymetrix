# Network analysis: connectedness, network views and spatial extensions

> **Status (3 December 2026).** A scoping note for the owner; nothing built. It proposes three additions to the
> core: connectedness (spillover) measures for every fitted VAR, a `Network` result for any matrix of linkages, and
> an extension of the existing spatial models. It also points to where input-output and systemic-risk networks
> would go (`pymetrix-official-stats`, `pymetrix-macro`, `pymetrix-finance`), and says what is deliberately left to
> general graph libraries. Facts about R and Python packages were checked on 3 December 2026 against CRAN's and
> PyPI's pages; the papers themselves could not be reached from this environment (publishers' sites are blocked), so
> formulas are stated as the packages' reference manuals and pymetrix's own code state them, and what still needs a
> check against the papers is marked *(unconfirmed)*.

Design note, 3 December 2026 · pymetrix 0.1.0a23 at `main` e5d38d7 · extension API 1.12 · a proposal · builds on the
VAR family (`pymetrix.var`, `bvar`, `vecm`, `panelvar`, `tvpvar`, `bvar_sv`, `quantile_var`), the shared
decomposition arithmetic (`pymetrix.var_decompositions`), the bootstrap engine ([bootstrap.md](bootstrap.md),
`pymetrix.bootstrap`), spatial models (`pymetrix.spatial`), figures (`pymetrix.figures`), the owner's rule on
plugins ([plugin-split.md](plugin-split.md), on `design/plugin-split-2`), the concepts
([../concepts.md](../concepts.md)) and the naming conventions ([../notes/api-conventions.md](../notes/api-conventions.md)).
The global VAR, which uses the connectedness arithmetic for its variance decompositions, is the subject of
[global-var.md](global-var.md).

## Decisions

The owner decided, on 3 December 2026:

1. **Core, not a plugin** (question 1): connectedness, the `Network` result and the spatial
   extensions go in the core; input-output and systemic-risk work go to plugins (section 6).
2. **Defaults** (question 2): generalised decomposition, rows normalised, `periods=10`, not corrected.
3. **The forgetting-factor TVP-VAR** (question 3): added, as `TVPVAR(method="forgetting")`.
4. **networkx** (question 4): an optional extra, `[network]`, in `[all]` and `[dev]`.

5. **Input-output tables** (question 6): the Leontief inverse and linkages are added to `pymetrix-official-stats`
   phase 3 as an optional step after balancing.

Questions 5 and 7 in section 11 are still open.

## The question

Central banks and finance ministries increasingly read their data as networks: which markets, sectors or countries
transmit shocks and which receive them, how tightly a system is connected and whether that is rising. The most used
tool is Diebold and Yilmaz's connectedness table, a variance decomposition read as a weighted, directed graph; its
time-varying and frequency versions followed. Exposure, trade and input-output matrices are networks too, and so is
a spatial weights matrix. pymetrix already estimates the VARs these measures come from, and one of them, the
quantile VAR, already computes a generalised variance decomposition. What should the core add so that any fitted VAR
gives its connectedness table with bands, any linkage matrix can be viewed and measured as a network, and the spatial
models cover what applied work uses? And what belongs in plugins, or outside pymetrix altogether?

## Short answer

- **Connectedness for every VAR, in the core** (section 3). One function on the arithmetic that already exists:
  the generalised (Pesaran–Shin) forecast-error variance decomposition, rows normalised, becomes the Diebold–Yilmaz
  table (total, directional to and from, net and pairwise net). It is a method, `connectedness(periods=10)`, on
  `FittedVAR` and its subclasses (`FittedBVAR`), `FittedVECM`, `FittedPanelVAR`, `FittedQuantileVAR`,
  `FittedBVARSV` and `FittedTVPVAR`, returning a `Connectedness` result. The quantile VAR's
  `generalised_fevd_shares` (`pymetrix.quantile_var`) moves to `pymetrix.var_decompositions` beside `fevd_shares`
  and is reused; nothing is duplicated. `FittedVAR.fevd` gains the `generalised=True` that `FittedQuantileVAR.fevd`
  already has.
- **Bands from what each model already has**: the bootstrap engine's draws for least-squares VARs and VECMs
  (`bootstrap=`, as `fevd` takes it today), posterior draws for Bayesian VARs, BVAR-SV and TVP-VAR, entity
  resampling for the panel VAR.
- **Dynamic connectedness** two ways: rolling windows (a new rolling fit of a VAR specification), and every period of
  a time-varying VAR, the approach of Antonakakis, Chatziantoniou and Gabauer (2020). Their TVP-VAR is Koop and
  Korobilis's (2014) forgetting-factor Kalman filter, not pymetrix's Primiceri sampler, so matching their numbers
  needs that estimator too (a small one; question 3).
- **Frequency connectedness** (Baruník and Křehlík 2018): the same table split into frequency bands, from the
  Fourier transform of the moving-average weights.
- **A `Network` result in the core** (section 4): a weighted directed graph built from a connectedness table,
  Granger-causality p-values, a correlation matrix (as a minimum spanning tree, or a threshold graph), or any
  user matrix (exposures, trade, input-output). Strengths in, out and net; eigenvector centrality, PageRank,
  betweenness, density and clustering; a graph view drawn with matplotlib from layouts computed in NumPy; export to
  GraphML natively and to networkx when it is installed. No new required dependency: SciPy's `csgraph` gives
  spanning trees and shortest paths; networkx (BSD-3-Clause, verified) is an optional extra and a test oracle, and is
  needed only for the planar maximally filtered graph.
- **Spatial extensions in `pymetrix.spatial`** (section 5): a `SpatialWeights` object (distance, inverse-distance,
  distance-band, contiguity from neighbour lists, trade), the spatial Durbin model and its relatives (SLX, SDEM),
  LeSage–Pace direct, indirect and total impacts with simulated inference, and fixed-effects spatial panels
  (Elhorst). Scope and size only; it is a separate phase.
- **Pointers, not plans** (section 6): input-output networks (Leontief inverse, linkages, shock propagation) go to
  `pymetrix-official-stats`'s supply and use work and to `pymetrix-macro`; systemic risk on exposure networks
  (Eisenberg–Noe clearing, DebtRank, CoVaR) to `pymetrix-finance`. Community detection, network formation and general
  graph science are left to networkx and igraph.
- **Validation** (section 8): R's ConnectednessApproach (GPL-3, 1.0.4) and frequencyConnectedness (GPL-2, 0.2.4) as
  recorded oracles on the Diebold–Yilmaz data the first ships; vars (GPL-2 | GPL-3, 1.6-1) for the VAR inputs;
  networkx for centralities; spatialreg (1.4-3), spdep (1.4-3) and splm (1.6-5), all GPL, and spreg (BSD-3-Clause,
  already the oracle of today's spatial tests) for the spatial models. All verified on CRAN and PyPI today.
- **Size** (section 10): about 5,700 lines and 50–74 developer days for everything; connectedness alone (phases 1–3)
  about 2,300 lines and 22–33 days.

## Conventions in this note

- **Verified** means checked for this note on 3 December 2026 against the source named: CRAN's package page or
  reference manual, PyPI's metadata, or pymetrix's code on `main` e5d38d7 (module and function named).
- *(unconfirmed)* marks a fact that could not be checked against its primary source, with the reason. Publishers'
  sites, the authors' home pages (Diebold's, Mohaddes's) and GitHub pages were not reachable from this environment;
  cran.r-project.org and pypi.org were. Each must be checked before a test or a help topic relies on it.
- **Inferred** marks a judgement of this note.
- No DOI is given; they are added when the help topics are written and `scripts/check_references.py` confirms them.
- Names follow the API conventions: `periods` for the length of a decomposition (the H of an H-step forecast
  error), `coverage` for bands, `draws`, `seed=0`, `workers`, `bootstrap=`, `window` for a rolling window's length,
  `span` for a sample.

## 1. Who it is for

- **Financial-stability and markets departments** of central banks: spillovers between asset classes, banks or
  countries, total connectedness as a monitoring indicator, its rise in stress periods (the literature's main use).
- **Macro and international departments**: spillovers of growth, inflation or policy rates between countries; trade
  and exposure networks; the global VAR (the companion note).
- **Regional and urban economists and statistics offices**: spatial regressions on regions and districts, with
  spillovers measured as LeSage–Pace indirect effects.
- **Teaching**: a lab in which students fit a VAR, read its connectedness table as a graph and watch it change over a
  crisis.

## 2. What pymetrix has today (read from the code, 3 December 2026)

| Piece | Where | What it gives |
| --- | --- | --- |
| Generalised FEVD, rows normalised | `quantile_var.generalised_fevd_shares(psi, sigma)`: Pesaran–Shin shares from the moving-average weights and the residual covariance, each row divided by its sum (its docstring cites Diebold and Yilmaz 2012) | the arithmetic of the connectedness table, already vectorised over horizons |
| Quantile connectedness | `FittedQuantileVAR.fevd(periods, generalised=True)`: Ando, Greenwood-Nimmo and Shin's (2022) quantile connectedness; the help topic cites them and Diebold and Yilmaz (2009) | the only connectedness in pymetrix today: a variance decomposition, not yet the table (no total, to, from or net) |
| Orthogonalised FEVD | `FittedVAR.fevd(periods, bootstrap=, coverage=)` (bootstrap bands, point identification only); `FittedVECM.fevd`, `FittedPanelVAR.fevd`, `FittedBVAR.fevd` (at the posterior mean, no bands); `FittedBVARSV.fevd(period=, coverage=)` (a date's volatilities, posterior bands); `FittedMSVAR.fevd(regime=)`; shared `var_decompositions.fevd_shares` | Cholesky (or other identified) decompositions; the `FEVD` result (`var.FEVD`: values, bands, `table`, `heatmap`) |
| Generalised IRFs | `FittedVAR.girf` (Pesaran–Shin, `Phi_h Sigma e_j / sqrt(sigma_jj)`, `_generalised`), with bootstrap bands; its docstring says "the shocks are correlated, so there is no variance decomposition" | the responses the generalised FEVD squares; the docstring needs changing once the generalised FEVD is offered |
| Moving-average weights | `var._ma(A, horizons)` | shared by every VAR type |
| Time-varying VARs | `FittedTVPVAR` (Primiceri 2005; Del Negro and Primiceri 2015; Gibbs; `beta`, `a`, `h` draws for every date; `irf(period)`, `irf_paths`), no `fevd`; `FittedBVARSV` | per-date coefficients and covariances with posterior draws |
| The bootstrap engine | `pymetrix.bootstrap`: `Bootstrap` (residual, wild, block, parametric, pairs), `resolve`, `var_draws(fit, setting)` returning `(A, sigma, Bd)` per draw and a `BootstrapReport`, `run_draws`, `provenance_with` | bands for any statistic of a VAR's coefficients, with the report in provenance |
| Rolling estimation | `Equation.fit_rolling(data, window, step)` → `RollingFit` (`estimation.rolling`); nothing for VARs | the pattern a rolling VAR would follow |
| Granger causality | `stats.var_tests.Granger` (a Wald test on the VAR, as F); `FittedPanelVAR.granger()` (a table) | the p-values a Granger network is built from |
| Spectra | `spectral.spectrum`, `cross_spectrum` (Daniell-smoothed periodograms) | not needed: frequency connectedness uses the VAR's own transfer function |
| Heat maps | `figures.heatmap_figure`, `FEVD.heatmap` | the connectedness table's heat map as is |
| Figures | `pymetrix.figures`: `Line`, `Scatter`, `Bars`, `Heatmap`, `Fan` and others in `Panel`s, drawn by matplotlib | no graph (nodes and arrows) mark: a gap |
| Spatial models | `pymetrix.spatial` (216 lines): `knn_weights(data, coordinates, k)` (binary k-nearest neighbours, Euclidean); `spatial_diagnostics` (Moran's I with exact moments, Anselin's LM lag and error tests and their robust forms); `spatial_regression(model="lag" \| "error")` by concentrated maximum likelihood with W's eigenvalues and Anselin's analytic information matrix; result `SpatialModel` | cross-section SAR and SEM. Weights are a bare array; no Durbin terms, no impacts, no panels; `SpatialModel` has no provenance (`tests/test_completeness.py` allows it: "a derived result: no provenance yet") and the generic icon. Validated against spreg and libpysal (docs/validation.md) |
| Spanning trees | `pymetrix-finance`'s vine copulas build maximum spanning trees of Kendall's tau (`vines.py`), privately | not reusable from the core |
| Multi-country links | `models.links.Link`: trade-weighted foreign variables in a model solved per entity | moves to `pymetrix-macro` with the rest of group B ([plugin-split.md](plugin-split.md)); the GVAR note builds on it |

Nothing in the core or the plugins computes PageRank, eigenvector centrality, betweenness or clustering, writes
GraphML, or imports networkx (`git grep` over `src` and `packages`).

## 3. Connectedness

### 3.1 The measures

With a VAR's moving-average weights Φ_h (h = 0, 1, …) and residual covariance Σ (σ_jj its diagonal), the generalised
forecast-error variance share of variable i due to shock j at horizon H is (Pesaran and Shin 1998, as
`generalised_fevd_shares` computes it and ConnectednessApproach's `TimeConnectedness` describes it):

```text
θ_ij(H) = σ_jj^-1 Σ_{h<H} (e_i' Φ_h Σ e_j)^2  /  Σ_{h<H} e_i' Φ_h Σ Φ_h' e_i
θ̃_ij(H) = θ_ij(H) / Σ_j θ_ij(H)                       (rows normalised: Diebold and Yilmaz 2012)
```

The shares of a generalised decomposition do not add up to one, because the shocks are correlated; dividing each
row by its sum is Diebold and Yilmaz's (2012) normalisation. Their 2009 paper used the Cholesky decomposition, which
depends on the order of the variables. The table (K variables, in per cent):

| Measure | Formula | Reads |
| --- | --- | --- |
| Pairwise, j to i | 100 θ̃_ij | share of i's H-step forecast-error variance due to shocks in j |
| From others to i | 100 Σ_{j≠i} θ̃_ij | row sum less the diagonal |
| To others from j | 100 Σ_{i≠j} θ̃_ij | column sum less the diagonal |
| Net of i | to − from | transmitter (positive) or receiver |
| Net pairwise, i and j | 100 (θ̃_ji − θ̃_ij) | direction of the bilateral link |
| Total | 100 Σ_{i≠j} θ̃_ij / K | average share of variance from others: the spillover index |

- **Divisors.** Diebold and Yilmaz report directional measures both as sums (the table's margins) and divided by K
  (indices comparable with the total); the result keeps both, named (`from_others`, `from_others_index`), so the
  table never mixes them. Which their 2012 table prints *(unconfirmed: the paper was not reachable; settled by
  matching ConnectednessApproach's `TABLE`, which follows it)*.
- **Corrected total.** ConnectednessApproach offers a "corrected" total (`corrected=TRUE`, verified in its manual):
  the total rescaled by K/(K − 1), so that it can reach 100 (Chatziantoniou and Gabauer 2021 *(unconfirmed: the paper
  was not reachable; the package's manual names the option, not the formula)*). Offered as `corrected=True`, off by
  default.
- **σ_jj.** Pesaran and Shin's formula divides by the variance of shock j. Diebold and Yilmaz (2012) are often
  quoted as calling σ_jj the *standard deviation* *(unconfirmed: the paper was not reachable)*; the packages and
  `generalised_fevd_shares` use the variance. The result uses the variance and its help topic says so.
- **Diebold and Yilmaz (2014)** read the same table as the adjacency matrix of a weighted directed network: "to" and
  "from" are out- and in-strengths, the total is the network's mean degree in variance terms. Section 4 makes that
  literal: `Connectedness.network()`.
- **Orthogonal option.** `generalised=False` gives the Cholesky (or any identified) table, Diebold and Yilmaz's
  (2009) original, with the identification named in the result.

### 3.2 Frequency connectedness (Baruník and Křehlík 2018)

The generalised decomposition is split by frequency ω from the transfer function Ψ(e^{-iω}) = Σ_h Φ_h e^{-iωh}:
the share of variable i's spectrum at ω due to shock j, weighted by i's spectral density at ω and integrated over a
band d, gives a table for each band; the bands' tables add up to the whole table (the H → ∞ generalised
decomposition) *(unconfirmed in detail: the paper was not reachable; the decomposition is stated here as the
frequencyConnectedness and ConnectednessApproach manuals describe it, with its "absolute" and "within" versions,
ConnectednessApproach's `scenario = "ABS"` or `"WTH"`, verified)*. Computed with `numpy.fft` on the weights truncated
at `periods` (frequencyConnectedness's default is 100 there, ConnectednessApproach's `FrequencyConnectedness` default
`nfore = 100`: verified). Bands are given as cycle lengths in periods, which users think in (`frequency_bands=
{"short": (1, 5), "medium": (5, 20), "long": (20, None)}` for daily data, a week and a month), and recorded in
radians in provenance.

### 3.3 Which fitted types, and how

One function does the arithmetic: `connectedness_table(phi, sigma, normalise=True)` in `var_decompositions`, on the
moved `generalised_fevd_shares`. Each type supplies (Φ, Σ) and its draws; the method is the same on all of them.

| Type | Point | Bands | Notes |
| --- | --- | --- | --- |
| `FittedVAR` | `(coefs, sigma)` | `bootstrap=` through `var_draws` (default parametric, `draws=500`), the same draws as `fevd` | `generalised=False` uses the identification |
| `FittedBVAR` | posterior mean | posterior draws (`_draw_coefs`), the median and pointwise quantiles | as `irf` |
| `FittedVECM` | the levels VAR's `coefs` and `sigma` | its residual bootstrap (`_boot_draws`) | a finite H only: with unit roots the H → ∞ limit and the frequency version are not defined; the method refuses `frequency_bands` |
| `FittedPanelVAR` | pooled coefficients | entities resampled, as its `irf` does | an average connectedness of the entities; the help says so |
| `FittedQuantileVAR` | its quantile system (`fevd(generalised=True)` today) | none today; a block bootstrap is a later addition *(inferred)* | quantile connectedness (Ando, Greenwood-Nimmo and Shin 2022) in the same result |
| `FittedBVARSV` | a date's volatilities (`period=`, as `fevd`) | posterior draws | per date in the dynamic form |
| `FittedTVPVAR` | each date's coefficients and covariance | posterior draws (thinned, as `irf_paths`) | dynamic by construction; section 3.4 |
| `FittedMSVAR` | a regime held fixed (`regime=`, as `fevd`) | its parameter draws | later; useful for "calm against stress" tables |
| `FittedFAVAR`, `FittedVARMA`, threshold VARs | not proposed | | ask first |

### 3.4 Dynamic connectedness

- **Rolling windows** (Diebold and Yilmaz 2012's figures). A VAR has no rolling fit today. Proposed:
  `VAR.fit_rolling(data, window, step=1, span=None)` → `RollingVAR` (one light fit per window: coefficients,
  covariance, the window's span; failures counted, as `RollingFit` does), with `connectedness(periods=10)` giving a
  `DynamicConnectedness`. Bands per window are not offered by default (a bootstrap per window is costly);
  `bootstrap=` is allowed with a warning about time.
- **TVP-VAR** (Antonakakis, Chatziantoniou and Gabauer 2020). Two routes:
  1. *Primiceri's sampler, which pymetrix has:* `FittedTVPVAR.connectedness()` computes the table at every date and
     for every kept draw, so the dynamic total, net and pairwise measures come with posterior bands. New; about
     T × draws small decompositions (200 dates × 200 draws × K = 6 is fast).
  2. *Koop and Korobilis's (2014) forgetting-factor TVP-VAR*, which ACG use (ConnectednessApproach's `TVPVAR(x,
     configuration = list(l = c(0.99, 0.99), nlag = 1, prior = ...))`, forgetting factors κ1 = κ2 = 0.99 and a
     prior from a training sample: verified in its manual). A Kalman filter with exponential forgetting for the
     coefficients and an EWMA for the covariance; no sampling, so no bands. Needed to reproduce the literature's
     numbers; proposed as `TVPVAR(..., method="forgetting")`, or a small `ForgettingVAR` (question 3).
- **Result:** `DynamicConnectedness`: dates, the (T, K, K) normalised shares, the summary series (total, to, from,
  net, net pairwise), bands when there are draws, the window or model named; views for the total over time, net by
  variable (small multiples), net pairwise for chosen pairs, and the table at a chosen date.

### 3.5 The result and the verbs

```python
from pymetrix import VAR, Bootstrap

fit = VAR(["us", "uk", "de", "jp"], lags=4).fit(data)
c = fit.connectedness(periods=10)                     # Connectedness: generalised, rows normalised
c.table()                                             # the DY table: pairwise, FROM column, TO and NET rows, total
c.total; c.to_others; c.from_others; c.net; c.net_pairwise
c = fit.connectedness(10, bootstrap=Bootstrap("block", draws=999), coverage=0.9)   # bands on every measure
f = fit.connectedness(100, frequency_bands={"short": (1, 5), "medium": (5, 20), "long": (20, None)})
f.band("short").table()                               # FrequencyConnectedness: a Connectedness per band
roll = VAR(["us", "uk", "de", "jp"], lags=4).fit_rolling(data, window=200)
dyn = roll.connectedness(10); dyn.plot("total")       # DynamicConnectedness
c.network(); c.network(net=True)                      # Network (section 4): pairwise or net pairwise weights
```

- **`Connectedness`** (frozen): `shares` (K × K, normalised), `raw` (before normalising), `variables`, `periods`,
  `kind` ("generalised" or the identification), `normalised`, `corrected`, bands (`lower`, `upper` for shares and
  every summary), `coverage`, `band_source`, `bootstrap` (a `BootstrapReport`), `provenance` (the model's, with the
  decomposition's settings under `method`). Verbs: `summary()` (the table), `table()`, `to_frame(view=)`,
  `heatmap()`, `plot()` (net by variable), `network()`. Views: **Connectedness table**, **Heat map**, **Net**,
  **Net pairwise**, **Network**, **Provenance**, **Bootstrap** when bands come from it.
- **`FrequencyConnectedness`**: a `Connectedness` per band plus the whole; views per band.
- **`DynamicConnectedness`**: as above.
- **Dialog** (Estimate → VARs → *Connectedness…*, command `pymetrix:connectedness`): the fitted VAR, horizon,
  generalised or identified, corrected, frequency bands, rolling window (when given a specification and data),
  bands (bootstrap kind, draws, seed, coverage), Save as. Help topic `connectedness`, cross-linked from `var`,
  `bayesian-var`, `tvp-var` and the quantile VAR's.
- **Generalised FEVD**: `FittedVAR.fevd(periods, generalised=True)` (and on `FittedVECM`, `FittedPanelVAR`,
  `FittedBVAR`) returns the existing `FEVD` with the normalised shares and `identification="generalised
  (Pesaran-Shin, rows normalised)"`, exactly as `FittedQuantileVAR.fevd` labels it today; `girf`'s docstring is
  corrected. Optional Lanne and Nyberg (2016) normalisation (`normalise="lanne-nyberg"`), which BGVAR uses for its
  `gfevd` (verified in BGVAR's manual) and the GVAR note needs *(the paper itself unconfirmed: not reachable)*.

## 4. Network views of linkage matrices

### 4.1 The result

`Network` (frozen; `pymetrix.network`): a weighted graph on named nodes.

- **Fields:** `nodes` (names), `weights` (a K × K DataFrame, row i column j = the weight of the edge from j to i *or*
  i to j: the convention is stated once — **row = receiver, column = sender**, as the connectedness table reads, and
  `Network.from_matrix(..., rows="senders")` transposes), `directed`, `source` (what built it: "connectedness",
  "granger", "correlation", "matrix"), `threshold` or filter applied, `layout` (cached positions, optional),
  `provenance` (the source result's, with the construction under `method`).
- **Constructors:**
  - `Network.from_matrix(matrix, directed=True, rows="receivers")`: any exposure, trade, payments or input-output
    matrix (a `Matrix`, DataFrame or array with names).
  - `Connectedness.network(net=False, threshold=None)`: pairwise shares as weights (diagonal dropped), or net
    pairwise (positive part, edge from transmitter to receiver).
  - `Network.from_granger(fit, level=0.05, weight="1-p")`: an edge j → i where j Granger-causes i in the VAR (the
    pairwise test given the other variables, `stats.var_tests.Granger`), weighted by 1 − p, −log p or 1. Multiple
    testing is the user's call; the help says so (Billio, Getmansky, Lo and Pelizzon 2012 use these networks *(the
    paper itself unconfirmed: not reachable)*).
  - `Network.from_correlation(data_or_matrix, filter="mst" | "threshold" | "pmfg", distance="mantegna")`:
    undirected; Mantegna's (1999) distance d_ij = √(2(1 − ρ_ij)); the minimum spanning tree by
    `scipy.sparse.csgraph.minimum_spanning_tree`; a threshold graph; or the planar maximally filtered graph
    (Tumminello, Aste, Di Matteo and Mantegna 2005), which needs a planarity test and so needs networkx
    (`check_planarity`) *(papers unconfirmed: not reachable)*.
- **Measures** (each a `pandas.Series` by node, or a number), with the weight convention and any distance
  transform recorded in provenance:
  - **in-strength, out-strength, net strength** (weighted degrees; for a connectedness network they are FROM, TO and
    NET);
  - **degree** (binary, after any threshold) and **density**;
  - **eigenvector centrality** (Perron vector by power iteration; for a directed graph, of the in- or out-direction,
    `direction=`; refuses a graph that is not strongly connected and points to PageRank);
  - **PageRank** (damping 0.85 by default, dangling nodes spread uniformly, as networkx does *(networkx's handling
    to be matched in the test)*);
  - **betweenness** (Brandes's algorithm on shortest paths, weights turned into lengths by `1/w` or `−log w`,
    `length=`; SciPy's `csgraph.shortest_path` for distances, the path counting written natively, about 80 lines);
  - **clustering** (unweighted; weighted by Onnela et al. 2005 for undirected graphs; directed by Fagiolo 2007
    *(papers unconfirmed: not reachable; the formulas will be matched to networkx's `clustering`, whose
    documentation cites both)*).
  - `Network.measures()` returns them as one table, the **Measures** view.
- **Verbs:** `summary()`, `table()`, `to_frame(view=)`, `plot(layout="circle" | "spring", size="out_strength",
  threshold=)`, `subgraph(nodes)`, `threshold(value | quantile=)`, `to_networkx()`, `from_networkx(G)`,
  `to_graphml(path)`.

### 4.2 Drawing it without heavy dependencies

- **Layouts in NumPy:** circular (the default up to 30 nodes); a spring layout (Fruchterman and Reingold 1991, about
  50 lines, `seed=0` so a recorded call draws the same picture); a tree layout for spanning trees. Positions are part
  of the view's data (`to_frame("Graph")`), so a figure replays.
- **A `Graph` mark in `pymetrix.figures`** (nodes with positions, sizes, colours and labels; edges with widths,
  colours and arrowheads), drawn by matplotlib (`FancyArrowPatch` for curved directed edges). The app shows figures
  through the same renderer (`ui.render`), so the **Network** view works in the app, notebooks and reports with no
  new dependency. Interactivity (dragging nodes) is out.
- **networkx as an optional extra** `[network] = ["networkx>=3.4"]`: for `to_networkx`, `from_networkx` and the
  PMFG. Licence BSD-3-Clause (verified on PyPI, `license_expression`). Its newest release, 3.7 (21 September 2026),
  requires Python ≥ 3.12 (verified); 3.6.1 supports ≥ 3.11 (verified), so pymetrix's floor (3.11) still installs a
  working version. It goes into `[dev]` for the centrality checks and into `[all]`.
- **GraphML** is written natively (`xml.etree`): nodes with their measures as attributes, edges with weights. Read
  back by networkx in a test.
- Not added: igraph (its Python package is GPL, verified on PyPI), graph-tool, pyvis, Plotly.

### 4.3 In the app

*Network…* (Statistics → Networks, `pymetrix:network`): source (a connectedness result, a fitted VAR for Granger, a
dataset's series for correlations, or a matrix object), filter and threshold, layout, node size by a measure, Save
as. Each result window has **Graph**, **Measures**, **Adjacency** (heat map) and **Provenance** views. Next steps
from a `Connectedness` include *Network*.

## 5. Spatial econometrics: extensions to `pymetrix.spatial` (scope and size)

Today: SAR and SEM for a cross-section, k-nearest-neighbour weights, the diagnostics (section 2). Proposed, each
validated as section 8 says:

1. **`SpatialWeights`** (a value with provenance, replacing the bare array where given; arrays still accepted):
   ids, the matrix (dense up to a few thousand units, `scipy.sparse` beyond), kind, whether row-standardised.
   Constructors: `knn` (today's, moved), `distance(data, coordinates, band=, power=, metric="euclidean" |
   "great_circle")` (inverse distance and distance bands; great-circle for longitude and latitude),
   `contiguity(neighbours)` from a neighbour list or a GAL file (pymetrix has no geometry; building contiguity from
   polygons needs libpysal, BSD-3-Clause, verified on PyPI, as an optional extra), `from_matrix` (trade or any
   user matrix). Moran's I of a series as well as of residuals. About 400 lines.
2. **Durbin family:** SLX (y = Xβ + WXθ + ε, least squares), the spatial Durbin model (y = ρWy + Xβ + WXθ + ε, the
   lag model's likelihood with X augmented by WX) and SDEM (WX terms with a spatial error). About 250 lines on
   today's likelihood code.
3. **LeSage and Pace (2009) impacts** for SAR and SDM: S_r(W) = (I − ρW)^{-1}(Iβ_r + Wθ_r); direct = the mean of
   its diagonal, total = the mean row sum, indirect = total − direct; inference by simulating (β, θ, ρ) from the
   estimates' asymptotic normal distribution, as spatialreg's `impacts` does (described on its CRAN page, verified;
   the simulation details *unconfirmed* until matched), and trace approximations for large n. A `SpatialImpacts`
   result. About 300 lines.
4. **Spatial panels, fixed effects** (Elhorst 2003, 2014; Lee and Yu 2010's bias correction): SAR, SEM and SDM with
   unit and time fixed effects on a balanced panel, by concentrated maximum likelihood on demeaned data, with the
   same impacts. About 600 lines. Random effects and dynamic spatial panels later *(inferred)*.
5. **Provenance and an icon for `SpatialModel`**, removing its two entries from the completeness allow-lists.

Where: the core, since `pymetrix.spatial` is there and the additions need nothing new. If polygon-based work
(shapefiles, maps) is wanted later, that is a plugin (`pymetrix-spatial`, with geopandas): question 5.

## 6. Pointers: input-output and systemic-risk networks

**Input-output networks.** The Leontief inverse (I − A)^{-1} of a technical-coefficients matrix, backward and
forward linkages (Rasmussen's indices; the Ghosh supply-side inverse), output multipliers, and the propagation of
sectoral shocks through the network, as in Acemoglu, Carvalho, Ozdaglar and Tahbaz-Salehi (2012), where the
influence vector (Domar weights) decides whether idiosyncratic shocks average out *(paper unconfirmed: not
reachable)*. The arithmetic belongs with the supply and use tables that `pymetrix-official-stats` will balance
(phase 3 of `docs/design/official-statistics.md`, on branch `design/official-stats`): symmetric input-output
tables derived from balanced SUTs, the Leontief inverse and linkages, about 500 lines and 5–8 days. Shock propagation
and the influence vector as a macro tool (a production network inside a model) fit `pymetrix-macro`, about 400
lines and 4–6 days, later. Both use the core `Network` for views. The official-statistics note puts symmetric
input-output tables out of its scope today; this would change that, so it is the owner's call (question 6).

**Systemic risk on exposure networks**, for `pymetrix-finance` (which has risk, copulas, multivariate GARCH and
credit, but no network measures: verified by search): the Eisenberg and Noe (2001) clearing payment vector (the
greatest fixed point, by their fictitious-default algorithm), DebtRank (Battiston, Puliga, Kaushik, Tasca and
Caldarelli 2012) for distress propagation on an exposure matrix, and CoVaR and ΔCoVaR (Adrian and Brunnermeier 2016)
by quantile regression, for which the core's `quantile_var.quantile_regression` (a HiGHS linear programme) is
already there; MES and SRISK (Brownlees and Engle 2017) are natural neighbours *(all papers unconfirmed: not
reachable)*. About 900 lines and 9–13 days; the exposure matrix is a core `Network`, and the results draw on its
views.

**Deliberately out:** community detection (modularity, Louvain, stochastic block models), network formation and
random-graph models (ERGMs, configuration models), link prediction, motif counts, graph embeddings and graph neural
networks, and general path and flow algorithms beyond betweenness. They are general graph science, done well by
networkx (BSD-3-Clause) and igraph (GPL); `Network.to_networkx()` hands a graph over. pymetrix's part is the
econometrics that produces the weights and the few measures applied papers report.

## 7. What core needs

All additive, with no new required dependency:

1. `var_decompositions.generalised_fevd_shares` (moved from `quantile_var`, which imports it from there) and
   `connectedness_table`; a Fourier version for frequency bands.
2. `connectedness(...)` on the types of section 3.3; `fevd(generalised=True)` on `FittedVAR`, `FittedVECM`,
   `FittedPanelVAR`, `FittedBVAR`.
3. `VAR.fit_rolling` and `RollingVAR`.
4. `FittedTVPVAR.connectedness` (per date, per draw), and optionally the forgetting-factor TVP-VAR (question 3).
5. `pymetrix.network`: `Network`, the measures, layouts; a `Graph` mark in `pymetrix.figures`; GraphML writing;
   the `[network]` extra.
6. Result types complete in the sense of `tests/test_completeness.py`: provenance, `summary()`, views, gallery
   builders (`tests/_gallery.py`), icons; command IDs in `tests/fixtures/command_ids.json`; help topics with
   references; a line in `docs/guide.md` and `docs/features.md`.
7. `pymetrix.extension`: nothing new for this note, since it is all core. For the GVAR plugin, the generalised FEVD
   and `Connectedness` are exported through the stable `pymetrix` namespace.

## 8. Validation

Each check a test marked `@pytest.mark.reference(...)`, so it joins the validation register.

1. **Identities and properties.** Rows of the normalised table add up to 100; to and from margins add up to K times
   the total; net strengths add up to zero; the generalised table is invariant to the order of the variables; with a
   diagonal Σ the generalised and Cholesky tables coincide; the frequency bands' tables add up to the whole; the
   quantile VAR's `fevd(generalised=True)` is unchanged bit for bit after the move. To 1e-12.
2. **ConnectednessApproach** (R, David Gabauer; 1.0.4, published 1 March 2025, GPL-3, verified on CRAN). Its manual's
   example "Replication of DY2012" fits a VAR(4) to its `dy2012` data and calls `TimeConnectedness(Phi, Sigma,
   nfore = 10, generalized = TRUE)` (verified); the same data through pymetrix's VAR and connectedness, recorded
   output compared to 1e-8. Also `FrequencyConnectedness` (`partition`, `scenario`), the rolling form
   (`window.size`), its TVP-VAR (κ = 0.99) on `acg2020` (the data of Antonakakis, Chatziantoniou and Gabauer 2020,
   verified as shipped) and the corrected total. Its `dy2012` is documented as from Yahoo Finance (verified), so it
   is the package's reconstruction of the Diebold–Yilmaz data, not necessarily theirs *(unconfirmed which series
   and dates; its format line, "30x1141", reads oddly)*. Used as a recorded oracle only: GPL code is not copied.
3. **frequencyConnectedness** (R, Tomas Krehlik; 0.2.4, published 24 February 2023, GPL-2, verified): `spilloverDY12`,
   `spilloverBK12` and their rolling forms on its bundled Oxford-Man volatilities (`volatilities`, verified as
   shipped); a second implementation of both decompositions.
4. **vars** (R; 1.6-1, GPL-2 | GPL-3, verified): the VAR estimates feeding the above, so that a disagreement is
   located in the estimate or in the decomposition.
5. **Published tables.** Diebold and Yilmaz's (2012) full-sample volatility spillover table on their own data. Their
   data (range-based volatilities of US stocks, bonds, commodities and the dollar) were not reachable, so whether the
   published table can be matched is *unconfirmed*; if the data are public, the table is a test to the printed
   decimals; if not, check 2 stands in.
6. **networkx** (3.6.1 or later, BSD-3-Clause): in-, out-strength, eigenvector centrality, PageRank, betweenness
   (with the same length transform), clustering (unweighted and weighted), density and the MST against networkx's
   functions on random and real graphs, to 1e-10; GraphML read back by networkx.
7. **Spatial**: SDM, SLX, SDEM estimates, standard errors and log likelihoods, and the impacts, against spatialreg
   (1.4-3, published 21 March 2026, GPL-2; `lagsarlm(type = "mixed")`, `errorsarlm(Durbin = TRUE)`, `impacts`) and
   spreg (Python, BSD-3-Clause; 1.9.2 requires Python ≥ 3.12, verified, so the test runs where it installs, as today's
   spatial tests do); weights against spdep (1.4-3, published 22 November 2026, GPL-2 | GPL-3) and libpysal (4.15.1,
   BSD-3-Clause); spatial panels against splm (1.6-5, published 20 December 2023, GPL-2) and Elhorst's published
   examples *(unconfirmed: his code and examples were not reachable)*.
8. **Recovery.** Connectedness of a simulated VAR with known Φ and Σ (the true table computed analytically) recovered
   as T grows; bootstrap bands' coverage in a small Monte Carlo.

## 9. Teaching

A lab (an exercise pack): fit a VAR to four markets' volatilities; read the table; compare Cholesky orderings with
the generalised table; draw the network; roll a 200-day window through a crisis and explain the jump in the total;
split by frequency and say which spillovers are short-lived. A spatial lab: Moran's I, SAR against SDM, and why the
indirect effect, not ρ, is the spillover.

## 10. Phases and size

Rough figures for one developer who knows the codebase; tests about as much again. Inferences from the size of
comparable modules (`quantile_var`, 228 lines; `spatial`, 216; `tvpvar`, 358), not measurements.

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 1 | Static connectedness: move `generalised_fevd_shares`; `connectedness_table`; `fevd(generalised=True)`; `connectedness` on VAR, BVAR, VECM, panel VAR, quantile VAR, BVAR-SV; `Connectedness` with bands (bootstrap and posterior) and views; dialog, help; checks 1, 2 (static), 4 | 1,000 | 8–12 |
| 2 | Dynamic: `VAR.fit_rolling`, `RollingVAR`, `DynamicConnectedness` and views; `FittedTVPVAR.connectedness` with posterior bands; the forgetting-factor TVP-VAR (if question 3 says yes); checks 2 (rolling, TVP-VAR), 3 | 900 | 9–14 |
| 3 | Frequency connectedness (static and rolling), `FrequencyConnectedness`; checks 2 and 3 for it | 400 | 5–7 |
| 4 | `Network`: constructors, measures, layouts, the `Graph` figure mark, GraphML, `[network]` extra, networkx round trip, PMFG through it; dialog, views, help; check 6 | 1,500 | 10–14 |
| 5a | Spatial: `SpatialWeights`, Durbin family, impacts, provenance and icon for `SpatialModel`; check 7 (cross-section) | 1,000 | 8–12 |
| 5b | Spatial panels with fixed effects; check 7 (panels) | 900 | 10–15 |
| **Total** | | **about 5,700** | **about 50–74** |

Phases 1–3 (connectedness) are useful alone, and phase 1 alone is a week or two. Phase 4 depends only on phase 1
(for `Connectedness.network()`); 5a and 5b are independent of the rest. The lab follows phase 4.

## 11. Open questions for the owner

1. **Core or plugin?** The owner's rule is that new *domain toolkits* start as plugins. *Recommendation:* the core.
   Connectedness is a verb on the advanced VARs (group C), which the plugin-split note keeps in the core because
   `var` and `bvar` import into it; `Network` is a generic result type that finance, official statistics and the GVAR
   will all draw on, and plugins should not depend on one another for it; the spatial models are already in the
   core. Input-output and systemic-risk work go to plugins (section 6). **Decided:** the core.
2. **Default normalisation and horizon.** *Recommendation:* generalised, rows normalised, `periods=10`, not
   corrected: the literature's default and ConnectednessApproach's (`nfore = 10`, `generalized = TRUE`, `corrected =
   FALSE`, verified). Recorded in `docs/defaults.md`. **Decided:** as recommended.
3. **The forgetting-factor TVP-VAR.** Add Koop and Korobilis's estimator so that ACG (2020) results can be matched,
   or offer only connectedness from pymetrix's Primiceri TVP-VAR? *Recommendation:* add it (about 250 lines, 3–4
   days), as `TVPVAR(method="forgetting")` so the time-varying VAR stays one concept; most applied connectedness
   papers since 2020 use it, and without it users cannot reproduce them. **Decided:** add it.
4. **networkx: optional extra, or required?** *Recommendation:* optional (`[network]`, in `[all]` and `[dev]`);
   everything but the PMFG and the round trip works without it. **Decided:** optional.
5. **A spatial plugin later?** If maps and polygon contiguity are wanted (geopandas, libpysal), a `pymetrix-spatial`
   plugin; the estimators stay in the core. *Recommendation:* decide when a user asks; phases 5a and 5b need neither.
6. **Input-output tables in `pymetrix-official-stats`.** Its note puts symmetric input-output tables out of scope.
   *Recommendation:* add the Leontief inverse and linkages to its phase 3 as an optional step after balancing (5–8
   days), since the balanced SUT is their input; production-network shock propagation waits for `pymetrix-macro`. **Decided:** add it.
7. **Granger networks and multiple testing.** Offer a false-discovery-rate option (Benjamini–Hochberg) in
   `from_granger`? *Recommendation:* yes, off by default, the adjustment recorded.

## References

- Acemoglu, D., V. M. Carvalho, A. Ozdaglar and A. Tahbaz-Salehi (2012), "The network origins of aggregate
  fluctuations", *Econometrica* 80(5). *(Not read: unreachable.)*
- Adrian, T. and M. K. Brunnermeier (2016), "CoVaR", *American Economic Review* 106(7). *(Not read.)*
- Ando, T., M. Greenwood-Nimmo and Y. Shin (2022), "Quantile connectedness: modeling tail behavior in the topology of
  financial networks", *Management Science* 68(4), 2401–2431 (as cited in pymetrix's help).
- Anselin, L. (1988), *Spatial Econometrics: Methods and Models*, Kluwer (as cited on spatialreg's CRAN page).
- Antonakakis, N., I. Chatziantoniou and D. Gabauer (2020), "Refined measures of dynamic connectedness based on
  time-varying parameter vector autoregressions", *Journal of Risk and Financial Management* 13(4), 84 (as cited in
  ConnectednessApproach's manual).
- Baruník, J. and T. Křehlík (2018), "Measuring the frequency dynamics of financial connectedness and systemic risk",
  *Journal of Financial Econometrics* 16(2), 271–296 (as cited in ConnectednessApproach's manual and on
  frequencyConnectedness's CRAN page).
- Battiston, S., M. Puliga, R. Kaushik, P. Tasca and G. Caldarelli (2012), "DebtRank: too central to fail? Financial
  networks, the FED and systemic risk", *Scientific Reports* 2. *(Not read.)*
- Billio, M., M. Getmansky, A. W. Lo and L. Pelizzon (2012), "Econometric measures of connectedness and systemic risk
  in the finance and insurance sectors", *Journal of Financial Economics* 104(3). *(Not read.)*
- Brownlees, C. and R. F. Engle (2017), "SRISK: a conditional capital shortfall measure of systemic risk", *Review
  of Financial Studies* 30(1). *(Not read.)*
- Chatziantoniou, I. and D. Gabauer (2021), "EMU risk-synchronisation and financial fragility through the prism of
  dynamic connectedness", *Quarterly Review of Economics and Finance* 79 *(unconfirmed as the source of the corrected
  total)*.
- Diebold, F. X. and K. Yilmaz (2009), "Measuring financial asset return and volatility spillovers, with application
  to global equity markets", *Economic Journal* 119(534), 158–171 (as cited in pymetrix's help and
  ConnectednessApproach's manual).
- Diebold, F. X. and K. Yilmaz (2012), "Better to give than to receive: predictive directional measurement of
  volatility spillovers", *International Journal of Forecasting* 28(1), 57–66 (as cited in ConnectednessApproach's
  manual).
- Diebold, F. X. and K. Yilmaz (2014), "On the network topology of variance decompositions: measuring the
  connectedness of financial firms", *Journal of Econometrics* 182(1), 119–134. *(Not read.)*
- Eisenberg, L. and T. H. Noe (2001), "Systemic risk in financial systems", *Management Science* 47(2). *(Not read.)*
- Elhorst, J. P. (2003), "Specification and estimation of spatial panel data models", *International Regional
  Science Review* 26(3); Elhorst, J. P. (2014), *Spatial Econometrics: From Cross-Sectional Data to Spatial Panels*,
  Springer. *(Not read.)*
- Fagiolo, G. (2007), "Clustering in complex directed networks", *Physical Review E* 76. *(Not read.)*
- Fruchterman, T. M. J. and E. M. Reingold (1991), "Graph drawing by force-directed placement", *Software: Practice
  and Experience* 21(11). *(Not read.)*
- Koop, G. and D. Korobilis (2014), "A new index of financial conditions", *European Economic Review* 71, 101–116 (as
  cited in ConnectednessApproach's manual).
- Lanne, M. and H. Nyberg (2016), "Generalized forecast error variance decomposition for linear and nonlinear
  multivariate models", *Oxford Bulletin of Economics and Statistics* 78(4) *(unconfirmed: BGVAR's manual names the
  authors and year only)*.
- Lee, L.-f. and J. Yu (2010), "Estimation of spatial autoregressive panel data models with fixed effects", *Journal
  of Econometrics* 154(2). *(Not read.)*
- LeSage, J. and R. K. Pace (2009), *Introduction to Spatial Econometrics*, CRC Press (as cited on spatialreg's CRAN
  page).
- Mantegna, R. N. (1999), "Hierarchical structure in financial markets", *European Physical Journal B* 11. *(Not
  read.)*
- Onnela, J.-P., J. Saramäki, J. Kertész and K. Kaski (2005), "Intensity and coherence of motifs in weighted complex
  networks", *Physical Review E* 71. *(Not read.)*
- Pesaran, H. H. and Y. Shin (1998), "Generalized impulse response analysis in linear multivariate models",
  *Economics Letters* 58(1). *(Not read.)*
- Tumminello, M., T. Aste, T. Di Matteo and R. N. Mantegna (2005), "A tool for filtering information in complex
  systems", *PNAS* 102(30). *(Not read.)*

Packages (CRAN and PyPI pages read 3 December 2026): ConnectednessApproach 1.0.4 (GPL-3) and its reference manual;
frequencyConnectedness 0.2.4 (GPL-2) and its reference manual; vars 1.6-1; spdep 1.4-3; spatialreg 1.4-3; splm 1.6-5;
igraph (R) 2.3.4 (GPL-2 | GPL-3); networkx 3.7 and 3.6.1 (BSD-3-Clause); libpysal 4.15.1, spreg 1.9.2, esda 2.10.0
(BSD-3-Clause); python-igraph 1.0.0 (GPL). Two other R spillover packages, Spillover and GVARX, were archived on CRAN
in 2026 (verified). Not read, because unreachable: every paper above marked so, and Diebold's and Yilmaz's data pages.
