# Effective state in every result

> **Status (5 December 2026).** Built: effective state in every result (`pymetrix._capture`, `Provenance`), and confidential data (decision 8). Left:
> nothing planned here.

Plan item 3 · built 24 October 2026 · modules `pymetrix._capture`, `pymetrix.metadata.Provenance`, the estimators

## The problem

Provenance already held the sample rule, the method with its defaults, warnings, convergence and a data
fingerprint. But:
- several results reported the wrong sample, because the library took rows pymetrix did not know about:
  - VECM counted its presample;
  - ARDL, Markov switching and ETS hard-coded `dropped=0`;
  - linearmodels' first differences reported 80 observations where it used 70;
- a sample with gaps looked the same as one without (only the first and last period were kept);
- VAR, VECM, systems and state space did not keep warnings;
- native estimators did not say which code did the numbers;
- tests on data counted every sample row, observed or not, and silently joined gaps.

## The decisions

1. **One function for the rows used.** `_capture.effective_sample(data, used, span=, where=, variables=,
   presample=)` gives:
   - `sample` (first and last period), `nobs` and `dropped`;
   - `rows`: runs of consecutive periods (`[["2000Q2", "2002Q2"], ["2003Q1", "2008Q4"]]`; by entity for panels;
     `None` without a time axis);
   - `presample`;
   - `dropped_rows`: `{"by_reason": {...}, "rows": [[row, reason], ...], "more": n}`, listing the first 50.

   The reason for each requested row that was not used is one of:
   - `presample`: the library took it for lags or initial values;
   - `missing`: a variable of the result is missing there;
   - `lag`: its variables are observed, but a lag, lead or difference reaches outside the data.
2. **Used everywhere.**
   - `Equation.fit` uses the residuals' rows. If a library dropped some of pymetrix's rows, those are the
     presample.
   - VAR, System and state space call it directly. State space uses the periods with an observation, since the
     filter runs through the rest.
   - VECM takes `lags + 1` presample rows from statsmodels' own `nobs`.
   - ARDL and Markov switching pass the rows the library held back. `provenance_for` (used by ETS, MIDAS and
     others) computes the rest.
3. **Every result names its backend.** `provenance.backend` is `{"name", "version", "wraps"}`:
   - the library, through its adapter (item 5);
   - pymetrix itself for native estimators;
   - for state space, whichever engine ran the filter;
   - for tests on data, the library named in the test's `wraps`. ADF, KPSS, Engle-Granger and Fisher ADF now
     declare it.
4. **Warnings everywhere.** `_capture.records_warnings` wraps `VAR.fit`, `VECM.fit`, `System.fit` and
   `StateSpace.fit`, as `Equation.fit` already did. Warnings are recorded once and still shown.
5. **Messages beside warnings.** `provenance.messages` holds what a library returned rather than warned:
   - arch's convergence flag;
   - IV-GMM hitting its iteration limit;
   - a state-space optimiser that did not converge;
   - a test that joined a gappy series.
6. **The Provenance view** shows the dropped rows by reason, any gaps, the presample, the backend, the backend
   options and the messages.
7. **Filter estimates keep their data's lineage** (`pymetrix._lineage`). `StateSpaceSystem.filter` (and so an
   estimated model's `filter`) returns a new dataset of model variables, so the data's release dates would otherwise
   stop there. The estimates keep the data's request as their `meta.vintage` and a record in
   `meta.extra["lineage"]`: the series read, their fingerprint, last period and release dates, and each tune with
   its value, standard deviation and source (`tune_source`: the object's name, a fingerprint of its series, its own
   cutoff and release dates). `contributions` records the same under `method["lineage"]`. A linear model's solution
   started from data records `vintage_request`, the release dates in `data_vintages` and a `forecast` record with the
   filter's record; `Solution.solved()` keeps that provenance (a `Forecast`). A round's `changes` then list the
   release dates and tunes item by item, and a report's appendix gives "data as of" and "tune sources".

## Compatibility

- **New fields, with defaults.** `Provenance` gains `rows`, `presample` and `dropped_rows` (with item 5's
  `backend`, `options` and `messages`). All have defaults, so saved results load.
- **Some numbers change, because they become right:**
  - `nobs` and `sample` for VECM, first differences and state space with missing periods;
  - `dropped` for ARDL, Markov switching, ETS, VAR and tests on data;
  - `nobs` for tests on series with missing values.

  Data fingerprints are unchanged.

7. **Backtests (decision D7).** A backtest's provenance gathers what its re-estimates record:
   - `spec["model"]` and `method["refit"]`: the model and method re-estimated at each origin;
   - `backend` and `options`: the library and its options, once when every origin used the same, else by origin;
   - `warnings` and `messages`: each one once, with the origins where it arose; `converged` is false if any
     re-estimate did not converge;
   - `nobs`: the forecasts scored; `dropped` and `dropped_rows`: those with no outcome yet;
   - `vintage_request`: what the outcomes were asked as, and each origin's data when there are vintages.
   - `sample`: the first and last origins; `spec["re-estimates"]`: how many, and the estimation samples of the first and
     the last (`views.sample_text` writes them for the Provenance tab and a report's appendix). Rolling and recursive
     fits record the same over their windows' ends.

   A combination names each member's backend and options, and keeps their warnings and messages.

8. **Confidential data (extension API 1.14).** Price quotes name outlets, survey microdata households
   ([official-statistics.md](official-statistics.md), section 3.6). `Dataset.mark_confidential()` sets
   `DatasetMeta.confidential` (kept in Parquet files and projects; a step that marks a dataset replays). A result
   made from such data has `provenance.confidential` set, and:
   - `dropped_rows` gives counts by reason only (`"rows": []`, `"confidential": true`);
   - `rows` (runs of rows, by entity in a panel) and `presample` are not recorded; `nobs`, `dropped` and `sample`
     (first and last period) are;
   - warnings and messages have the units' labels (the entity axes' values) written as `[withheld]`, in
     `with_effective_sample`, `fit_provenance` and `records_warnings`; periods stay, as they name no one;
   - the data fingerprint is kept: it identifies the data without revealing a value.

   `Provenance.from_data` follows the data; `Provenance.from_inputs(..., inputs=[data])` (or `confidential=True`)
   marks a result made from numbers taken from such data. The Provenance view says "rows counted, not named", and
   `pymetrix.disclosure` marks the object confidential, gives a confidential dataset's span only from a time axis,
   and sends no code of a step that read or made a confidential object, even in `full_context`. Nothing changes for
   data not marked.

## Not yet

- **Impulse responses and variance decompositions without bands** still have no provenance, as documented in
  `known-gaps.md`. Results computed from a model alone (solutions, moments, OccBin paths, sweeps, optimal policy)
  have one made by `_capture.input_provenance`: the model's equations and parameter values and the method, with
  `sample_source` "none (no data)" (the Provenance tab then lists the inputs instead of a sample).

## Tests

`tests/test_effective_state.py` covers:
- reasons for dropped rows, and gaps;
- presample for ARDL, VECM and Markov switching against the library's own counts;
- first differences and between;
- ETS trimming;
- VAR and system rows;
- state space with a missing period;
- tests on gappy data;
- warnings from a VAR;
- data without a time axis;
- the cap on listed rows.
