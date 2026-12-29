# Stability and versions

pymetrix 0.1 is in beta (0.1.0b1, b2, ..., then 0.1.0). This page says what the beta promises, to which features,
and how to protect a course or a project from changes. The reasoning behind each promise is in the
[beta plan](design/beta-plan.md).

## Version numbers

- **The betas** are `0.1.0b1`, `0.1.0b2`, ..., then `0.1.0`. They are pre-releases on PyPI, so
  `pip install --pre pymetrix` installs the newest.
- **0.1.x** releases fix bugs and add things; they break nothing the promises below cover.
- **0.2, 0.3, ...** may break, but only through the deprecation policy below.
- **1.0** is when the stable tier is also frozen across minor versions.

## What is public

The promises cover the public modules, and in each of them the names in its `__all__`: `pymetrix` itself, the modules
a plugin may import from (`pymetrix.extension.STABLE`) and the modules users are taught (`pymetrix.stats`,
`pymetrix.models`, `pymetrix.nowcast`, `pymetrix.report`, ...). The full list is `pymetrix._public.PUBLIC_MODULES`,
and the API pages show what each holds. Anything else is internal, with an underscore or
without, and may change in any release.

## What each tier promises

Each feature has a maturity tier, shown in [features](features.md), on its API page, in its help, in its dialog's
title bar and menu item, and in the provenance of each result it makes.

| | Stable | Beta | Experimental |
| --- | --- | --- | --- |
| Numbers | checked against an independent implementation; a change is a bug fix, marked "results change" | validated in tests; may change as validation improves, marked "results change" | may change, marked |
| Names and arguments | no removal or rename within 0.1; additions only (a new optional argument at the end, with today's behaviour as its default) | a rename or removal only with a deprecation | may change or go without a deprecation, with a CHANGELOG entry under Removed or Changed |
| Defaults | do not change within 0.1, except to fix a bug | change only with a deprecation warning one release before | may change, with an entry |
| Recorded calls and dialog steps | replay forever | replay forever | replay forever, or are kept and marked removed |
| Promotion | — | to stable when it meets stable's test | to beta when its gaps close |

A name with no tier of its own takes one by its category:

- **result classes** take their estimator's tier;
- **data, output, metadata, error and session types** (`Dataset`, `Table`, `Figure`, `Provenance`, `Session`,
  `PyMetrixError`, ...) are stable as interfaces;
- **settings classes, estimators and functions** carry their own tier (`pymetrix.tier_of(name)` says it);
- **a plugin's names** take the tier its package states, unless they state their own.

**In every tier:**

- a saved project opens, or fails with a message that names what is missing;
- a recorded call or dialog step replays, or is kept and marked as removed;
- a result does not change without a "results change" entry in the [changelog](../CHANGELOG.md);
- a default does not change without a test noticing.

**Bug fixes that change results are allowed in every tier.** They come with a "results change" entry, never a
deprecation: a wrong number is not a promise.

## Arguments by keyword

The promise covers keyword use, and positional use of a callable's leading arguments only: the data and the
specification (`date_cycles(data, "gdp")`, `choice_logit(data, "mode", ["cost", "time"])`); a method's data and span
(`var.fit(data, span)`) or what it works on (`fit.irf(8)`); for settings classes, the fields their docs show by
position (`Equation("c ~ y")`, `VAR(["c", "y"], 2)`). Give the rest by keyword
(`date_cycles(data, "gdp", method="bbq")`, `Bootstrap("wild", draws=99)`). Passing one of the rest by position still
works in 0.1, with a `DeprecationWarning` naming it; from 0.2 they are keyword-only.

## Deprecations

- A name deprecated in 0.1 stays until 0.2 at least, with a `DeprecationWarning` that names its replacement, and a
  `FutureWarning` in the last release before it goes, since notebooks and scripts hide `DeprecationWarning`.
- The [changelog](../CHANGELOG.md)'s Deprecated section says what to use instead and which version removes each name;
  its Removed (breaking) section lists what went. The names renamed in 0.1.0a23 went in 0.1.0b1.
- Removing a name never removes its migration: projects and recorded calls that use an old name keep opening and
  replaying.

## Saved projects

- **Backward compatible, always.** Every `.pymx` file saved by a public release (0.1.0a20 on) opens in every later
  release. Its steps replay through migrations, or are kept and marked when removed, and its results are the same
  unless the changelog says that results change. Saved results (`save_result`) and house styles follow the same rule.
- **Not forward compatible.** A file saved by a newer release may be refused by an older one, with a message naming the
  release needed. It is never misread.
- **Tested.** A project saved by each beta and each 0.1.x release is opened by every later one, and its numbers are
  compared.

## Plugins and the extension API

The extension API is versioned (1.1, 1.2, ...), and a plugin states the minor version it needs.

- **Supported names** (`pymetrix.extension.SUPPORTED`) only gain within major 1: nothing is removed, renamed or changed
  incompatibly. The stable modules' `__all__` give the same promise.
- **Provisional names** (`PROVISIONAL`, a core feature's internals for one first-party plugin) may change in a minor
  version of pymetrix, with a changelog entry.
- A plugin declares `pymetrix>=<the release it needs>,<0.2`, as `new_plugin` writes it, since 0.2 may break.
- The experimental plugins (pymetrix-mixedfreq, -text, -official-stats, -fiscal and -ha) stay outside the beta's
  promise, and say so.

## Protecting a course or a project

- **Pin the version.** For a course, a forecast round or a paper, install one release and keep it:
  `pip install "pymetrix==<version>"`, with the version `pip show pymetrix` reports. Everyone then gets the same
  results and the same interface.
- **The version is in the work.** Each result's provenance records the pymetrix version that made it, and its tier, and
  a report's provenance appendix prints them, so the version to reinstall or to cite is in the project itself.
- **Upgrade on purpose.** Read the changelog, open the project in the new release, and compare its results with the
  old ones before relying on them.

Which pymetrix and plugin versions each capability needs, and how an older installation fails, is in
[compatibility](compatibility.md).
