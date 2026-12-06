---
summary: How PyMetrix works, in four ideas. Data, model, method and result are separate objects; a result remembers how it was made; one result shows everywhere; and every click is code.
---

<!-- The design in plain terms, for readers who are not reading the code; docs/concepts.md is the reference it draws on.
     scripts/build_docs_site.py fills in the diagrams: "diagram: <name>" lines (in HTML comments) become
     docs/assets/diagrams/<name>.html, and "generated: cards/<name>.html" lines the cards scripts/make_docs_images.py
     draws from a real result (docs/images.toml: [[card]]). -->

# How PyMetrix works

PyMetrix rests on four ideas. Each is a choice about how the pieces fit together, and each is there so that work
can be changed, shown and checked without being redone.

1. **Data, model, method and result are separate objects,** so you can swap the method or the sample without
   rewriting anything else.
2. **A result is a value that remembers how it was made.**
3. **One result, every surface:** the same result shows in the desktop app, a notebook, a report, a saved project
   and generated Python.
4. **Every click is code:** dialogs, notebooks, project replay and AI agents all run the same recorded commands.

<!-- diagram: pipeline -->

## Separate pieces, so you change one at a time

Every piece of an analysis is an object of its own, and no object mixes two jobs:

- **the data:** a dataset of series, with their units, sources and release dates;
- **what is estimated or solved:** an equation or a model, written as a formula such as `c ~ y + c[-1]`;
- **how:** the method or solver and its settings, such as ordinary least squares with robust standard errors;
- **what came out:** the result.

Because they are separate, a change touches one piece only. Here the same equation is estimated three ways:

```python
from pymetrix import OLS, Dataset, Equation

data = Dataset.example("sample_macro")                 # the data
eq = Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]")       # what to estimate

fit = eq.fit(data, method=OLS())                       # how: least squares
robust = eq.fit(data, method=OLS(cov="hac"))           # the same, robust errors
recent = eq.fit(data, span=("2010Q1", "2024Q4"),       # the same, a later sample
                method=OLS())
```

The same holds for models: one model, solved under several scenarios; one forecast round, compared with the last. A
dialog in the app fills in the same objects, so a form and a script describe a step in the same terms.

## A result remembers how it was made

An estimate is not a page of printed output. It is a value: its numbers are named fields a script can read, and it
keeps a record of how it was made, its *provenance*. Nothing important exists only in a summary table or a chart.

Below is a real result, drawn from the object when this site was built: the consumption function of
[Estimate and test an equation](../src/pymetrix/howto/estimate-and-test-an-equation.md), fitted on the example data
installed with pymetrix.

<!-- generated: cards/result-anatomy.html -->

The provenance is what lets a reader check the number. Two estimates on different samples or different data
releases say so, even when their coefficients look alike, and the data fingerprint changes if the data do. Estimates
and model solutions record it today; [Concepts](concepts.md#results) lists the kinds of result that do not yet.

## One result, every surface

What a result shows is defined once, as a list of views: a summary, a graph, the diagnostics, the provenance and so
on. Each place that shows the result draws those same views. The desktop window lists them down its side; a notebook
prints them; a report lays them out on the page; a saved project keeps the steps and rebuilds the result when it
opens; and the generated Python says how to make it again.

So a number is the same number wherever you see it, and a new kind of result shows up everywhere once its views are
written.

<!-- generated: cards/one-result.html -->

## Every click is code

A session changes only through commands. A dialog builds a command; so does a line of typed code that calls
pymetrix; so does an AI agent working through pymetrix's tools. Each command is recorded in the session's history
with its settings, the objects it read and wrote, and the Python it stands for.

- **Dialogs** show the code they ran, so the app teaches the library as you use it.
- **Notebooks and scripts** run the same commands, and their history exports as a script like any other.
- **Projects** save the data and the commands, and replay them to rebuild every result when opened. Typed code in a
  project runs only once you trust it.
- **AI agents** run the same commands through pymetrix's MCP server or the assistant plugin. Their steps land in the
  same history and replay the same way, and the lab book plugin records whether a person or an agent took each one.

That is what makes a number traceable. Start from any figure in a report and follow it back:

<!-- diagram: audit-trail -->

## Further reading

- [Why PyMetrix](why.md): who it is for, and why it is open.
- [Design principles](principles.md): the six principles behind PyMetrix, in one page.
- [Concepts](concepts.md): every object and verb, with its name in the code. This page is a plain-terms tour of it.
- [Provenance](design/provenance.md): what a result records, field by field.
- [The guide](guide.md): the whole of pymetrix, from data to reports.
