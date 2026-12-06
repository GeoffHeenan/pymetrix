---
summary: The six principles behind PyMetrix, from the user's side first. One workflow from data to report; every click is code; every number can be traced; one consistent grammar; checked against independent references; open and standalone.
---

<!-- The design principles, written for readers who are not reading the code: the website, talks and promotional
     material quote this page. Each principle says what the user gets, then "Under the hood" says how the code
     delivers it, for programmers. The internal statements it draws on: docs/concepts.md (Principles),
     docs/design.md (Purpose and principles; superseded where the built sections differ), docs/roadmap.md
     (Guiding Principles), docs/notes/api-conventions.md and GOVERNANCE.md. Keep claims here no stronger than
     those, and keep known gaps visible (docs/known-gaps.md). The one-line versions at the top are also in
     docs/principles-promo.md, with shorter slogans for slides, and in the README's "Why pymetrix";
     change all three together. -->

# Design principles

PyMetrix is free, open-source software for applied macroeconometrics. These six principles shape every part of it.
Each says first what you get as a user, then how the code delivers it.

1. **One workflow, from data to report.** Load data, estimate, solve models, forecast and write the report in one
   place, with no hand-offs between tools.
2. **Every click is code.** Work in menus, notebooks, scripts or with an AI assistant; every step is recorded as
   Python you can read and rerun.
3. **Every number can be traced.** Results record the data, sample, method and version that produced them, so anyone
   with the project can check them and produce them again.
4. **One consistent grammar.** Learn it once and it works the same everywhere: the same verbs, the same names and the
   same kind of result, from a single equation to a full model.
5. **Checked against independent references.** Methods are tested against other libraries, other packages' output and
   published results on every change.
6. **Open and standalone.** Free and open source under BSD-3, tied to no institution, and built to work alongside the
   tools economists already use.

## 1. One workflow, from data to report

Applied work in economics is usually spread across tools: one package for estimation, another for models, a
spreadsheet for the forecast round and its judgement, a word processor for the report. Every hand-over between them
is a place where work is retyped, lost or left unrecorded.

PyMetrix keeps the whole path in one place. You load and transform data, estimate and test equations, solve and
simulate models, run a forecast round and write the report, and each step builds on the last. It is judged first by
whether that whole path works for an economist, not by the length of its list of estimators.

**Under the hood.** One engine serves every step. Plugins add areas such as finance, fiscal analysis and
heterogeneous-agent models through the same extension API, so they look, script and save like the core. Where a
mature open-source library already does the numerical work well, PyMetrix wraps it rather than rewriting it.

## 2. Every click is code

You can work in a desktop app with menus and dialogs, in a notebook, in a Python script, or through an AI assistant.
They are not separate products. They all run the same engine, and whatever you do in one of them is recorded as
readable Python.

- A dialog shows the code it ran, so the app teaches the library as you use it.
- A session exports as a script that reproduces it.
- A project saves the data and the steps, and replays them to rebuild every result when it opens.
- An AI assistant proposes and runs the same steps as a person, and they are recorded the same way.

So you can start with menus and move to code at your own pace, and a colleague who works only in code can pick up
work done in the app.

**Under the hood.** A session changes only through commands. A dialog builds a command; so does a line of typed code
that calls PyMetrix, and so does an AI agent working through PyMetrix's MCP server (experimental). Each command is
recorded with its settings, what it read and wrote, and the Python it stands for. The engine is headless: nothing in
it imports a user interface, and a test enforces this. So PyMetrix also runs without its interface, from scripts,
notebooks and other Python programs.

## 3. Every number can be traced

An estimate or a forecast is only as good as the ability to check it. In PyMetrix a result is not a page of printed
output: it is a record that remembers how it was made. Start from a number in a report and you can follow it back to
the data, the sample and the method that produced it, and anyone with the project can produce it again.

A result records:

- the data used, with its release dates where the source gives them, and a fingerprint that changes if the data do;
- the sample actually used, and why any rows were left out;
- the method and its settings, including the defaults that applied;
- the library that did the numbers, and its version;
- the PyMetrix version, the random seed, and any warnings raised along the way.

Reports end with an appendix of where their numbers come from. The lab book plugin keeps an append-only record of
the work that names whether a person or an AI agent took each step.

This covers nearly every kind of result: estimates, tests, forecasts and backtests, decompositions, and solutions of
models. The few that do not yet carry their own record are listed in [Known gaps](known-gaps.md).

**Under the hood.** Results are values: once made, they do not change, and every number they report is a named field
a script can read, not text in a table. Each carries a `Provenance` record, and its numbers are PyMetrix's own, not
another library's objects, so a saved result reads back the same years later. The details are in
[Effective state in every result](design/provenance.md).

## 4. One consistent grammar

Learn PyMetrix once and it behaves the same way everywhere. An equation, a VAR and a state-space model are all
estimated with `fit`. Every estimate can be summarised, plotted, forecast from and turned into a table in the same
way. An argument that means the same thing has the same name across the package: the coverage of a band, the length
of a path, the sample. Settings are small, explicit objects, not a different set of options for each command.

PyMetrix also keeps four things apart, so that a change touches only one of them:

- **what** is estimated or solved: an equation or a model;
- **how**: the method or solver and its settings;
- **on what**: the data and the sample;
- **what came out**: the result.

```python
from pymetrix import OLS, Dataset, Equation

data = Dataset.example("sample_macro")                 # on what
eq = Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]")       # what

fit = eq.fit(data, method=OLS())                       # how: least squares
robust = eq.fit(data, method=OLS(cov="hac"))           # the same, robust errors
recent = eq.fit(data, span=("2010Q1", "2024Q4"),       # the same, a later sample
                method=OLS())
```

**Under the hood.** A concept has one name: there is no `estimate` beside `fit`. Specifications and settings are
frozen dataclasses, interfaces are `Protocol`s, and class hierarchies are shallow, so there are few types to learn.
The naming rules were set by an audit of the whole public interface, and a test checks new code against them. The
vocabulary is in [Concepts](concepts.md).

## 5. Checked against independent references

A number from PyMetrix should be checkable against something other than PyMetrix. The methods it implements itself
are tested against independent references: another library, another package's recorded output (such as Dynare, R,
gretl, JMulTi, Stata and X-13), a published table, a closed form, or recovery of known values from simulated data.
These checks run on every change, on Windows, macOS and Linux.

**Under the hood.** [Validation](validation.md) lists what each area is checked against and how closely they agree.
The [validation register](reference/validation-register.md) is written from the tests themselves, and names every
public estimator that has no outside check yet, with the reason. Methods are written from published papers and
public documentation, never from commercial packages' source code ([governance](../GOVERNANCE.md)).

## 6. Open and standalone

PyMetrix is free and open source under the BSD-3-Clause licence, for professional work, teaching and research. It
depends on no single institution's data systems or models: an institution's data stores and model collections
connect through plugins, and none is built in. It is meant to work alongside the tools economists already use. It
brings in EViews workfiles and translates EViews programs (through a plugin), reads IRIS and Dynare models, and
loads data from public sources such as FRED, the World Bank and SDMX providers. It does not try to become a copy of
any of them.

**Under the hood.** Plugins use a versioned extension API, described in [Wrappers](wrappers.md). The project's
rules on intellectual property, related tools and AI-assisted contributions are in its
[governance](../GOVERNANCE.md).

## Further reading

- [Why PyMetrix](why.md): who it is for, and the case for it as a public good.
- [How PyMetrix works](how-it-works.md): the design in pictures, with a real result.
- [Concepts](concepts.md): the objects and verbs, and which name each has in the code.
- [Known gaps](known-gaps.md): what is not finished, stated plainly.
