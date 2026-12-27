# Analytical responsibilities and the a32 baseline

This decision governs the client integration, macro framework and exchange proposals. An economist should be able to reproduce an entire numerical experiment in Python with supplied data and assumptions. The institution decides which experiment counts as its forecast.

## Who owns each decision?

| Owner | Responsibility | Example of a test |
| --- | --- | --- |
| PyMetrix core | Estimation, nowcasting, scoring, labelled paths, constrained reconciliation, numerical diagnostics, portable model and result data | Shuffle draw IDs and dates. Align equal labels or reject incompatible sets before arithmetic. |
| pymetrix-macro | Structural equations, simultaneous solution, reusable accounting identities, mathematical closure rules, QPM conditioning and implied shocks | Run a standalone four-sector model. Bind a financing ceiling and report an uncovered gap until the caller supplies an alternative closure. |
| pymetrix-fiscal and pymetrix-finance | Reusable debt dynamics and financial calculations respectively. Keep existing general risk estimators in their current packages. | Replay supplied joint draws, preserve failed draws and reconcile the debt stock and financing gap by period. |
| MacroWorkbench | Source access, eligibility and vintage selection, model links, orchestration, judgement, adopted closures, operations schedules, roles, review, sign-off, publication, audit, UI and AI tools | Revoke approval after an input changes. Reproduce the saved edition and its Excel tables and chart series from pinned inputs. |
| Country or institution configuration | Source mappings, calendars, calibration, policy limits, permitted substitutions, release rules, scenario sets and templates | Change profiles without changing library code. Test each profile against its approved reference. |

A new library API needs a reproducible numerical problem independent of the client's database, roles and workflow. First exercise the nearest existing public API in a synthetic notebook or test. A second country needing the same workflow is a reason to generalise the client.

## Example from a forecast round

1. The client freezes the information cutoff, dated inputs, model versions and selected judgements. A library refresh uses explicitly chosen fits and update policy. Report any re-estimated auxiliary model.
2. Solve freely, then impose supplied targets and recover implied add factors. The client saves the accepted dated factors. Release the targets, replay the factors and check the conditioned baseline within declared tolerances before applying shocks. Record residuals, timing and any failure at each stage.
3. The library evaluates numerical counterfactuals. The client names revision groups, chooses eligible issued vintages and outcome releases, and explains the contributions. Verify that contributions plus residual reconcile the change. A common seed alone cannot establish draw identity.
4. For domestic liquidity operations the client rolls the opening book, autonomous factors, reserves, auctions, tenor allocations and caps forward. Recompute future maturities after a binding limit. Keep this separate from bank and FX stress ladders. Extract a cash-flow primitive only with an independent use case.

## Evidence on the a32 development line

Source snapshot [46de7d70](https://github.com/GeoffHeenan/pymetrix/tree/46de7d70) still reports 0.1.0a31. This inventory supersedes older sequencing tables. Source presence does not establish installed compatibility, complete issue acceptance or client adoption. Numbers below refer to PyMetrix issues.

| Issues | Available starting point | Remaining check |
| --- | --- | --- |
| #20, #21, #23 | Earlier label alignment, `inspect_project`, `capabilities`, `plot_data` | Verify installed packages, legacy projects and unrounded series for each supported result. |
| #26, #27 | `ForecastStore.scores(rounds=, outcomes=, path=)`, `backtest(..., vintages=, outcomes=)`, `nowcast_refresh(..., update_policy="frozen", fitted=...)` | Pass eligible rounds explicitly. Distinguish unavailable releases, frozen coefficients and bridge fill assumptions. Keep standalone stores and file refresh supported. The client owns the official record. |
| #28, #29 | `aggregate_paths`, heatmap diagnostics, tail calibration and quantile hit tests | Verify partial fiscal periods, stale indicators, small samples and missing mass. Clients choose thresholds. |
| #30, #31 | `inspect_model_file` in macro, `decompose_revision` with caller evaluation | Check unsupported syntax, infeasible groups and matched draws. Inspection grants no execution rights. |
| #32, #33 | `reverse_stress(..., threshold=..., instruments=...)`, `evaluate_tail_models` | Test feasibility and compare against simple out-of-sample benchmarks before adoption. |
| #25 | Fiscal `DSA.project`, `decompose` and `stress` | Check joint path support and financing shortfalls against deterministic results. |
| #37 | `LinearSolution.solve` with `Scenario(hold=..., free=..., unanticipated=...)` already supports conditional plans. See PyMetrix tests `test_plans.py` and `test_plans_least_norm.py` for timing, weighted minimum norm and soft holds. | Verify dated initial states, shock mapping, rank diagnostics and released-target replay before proposing a QPM wrapper. |

Prioritise effective plans and structured failures (#22), joint innovation replay (#24), fiscal simulations (#25) and conditional linear solutions (#37). Demonstrate gaps against existing interfaces before extending them. #38 records the decision to keep the operational schedule in the client.

For each integration record source revision or wheel identity, plugin versions, inputs, actual engine, options, diagnostics and independent reference results. A missing capability must produce an explicit limitation or an authorised, labelled alternative. Never silently refit, change closure, drop failing draws or publish a substitute.
