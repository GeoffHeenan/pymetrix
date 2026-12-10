# pymetrix-labbook

A research lab book for pymetrix, as a plugin: an append-only, hash-chained record of the work, kept inside the
project and checked by replay. It records what a project's history does not keep: steps that were undone,
cancelled, failed or removed, as well as the steps kept. A reviewer can then see the paths not taken, not only the
one reported. The design is in pymetrix's `docs/design/research-audit.md`; this is its first stage.

```bash
pip install --pre "pymetrix[labbook]"           # from PyPI (0.1.0a1; also in pymetrix[all])
pip install -e packages/pymetrix-labbook        # or from a clone of the pymetrix repository
```

Once installed, it records every session (scripts, notebooks, the desktop app and the MCP server) with no set-up.
Each project saved then carries its lab book in `attachments/labbook/labbook.jsonl`.

```bash
pymetrix-labbook verify study.pymx              # check the lab book and replay; exit code 1 if it fails
pymetrix-labbook verify --strict study.pymx     # also exit 2 if the numerical replay was not complete
pymetrix-labbook verify --source us_macrodata.csv study.pymx   # compare a delivered source file with the one imported
pymetrix-labbook show study.pymx                # list its entries
```

```python
from pymetrix_labbook import verify

result = verify("study.pymx")    # result.headline, result.ok, result.complete, result.manifest, result.inputs
print(result)
```

## The project brief, notes and objectives

Before the work, record what it sets out to do. Steps run inside `objective(...)` are linked to what they address:

```python
from pymetrix_labbook import brief, note, objective

brief(session, "Consumption and income", "How much of a rise in income is consumed?",
      objectives={"O1": "Estimate the marginal propensity to consume"},
      hypotheses={"H1": {"statement": "The MPC is below one", "supports": "a coefficient on y under 1"}},
      primary_outcomes=["the coefficient on y"], data={"sources": "national accounts, 2024 vintage"})
with objective("O1", "H1"):
    session.run(FitEquation("c ~ y", name="fit"))
note(session, "Kept the full sample: no breaks found", about="O1")
```

- **Amendments, never edits:** calling `brief` again restates the brief with a `reason`; both stay in the chain.
- **No brief:** `skip_brief(session, reason)` records that there is none, and why.
- **A private brief:** `commit_brief(session, "brief.json", ...)` writes the brief, with a random salt, to a file you
  keep private, and puts only its hash in the lab book. Register the hash with a time-stamping service (OSF, an RFC
  3161 authority) to prove when it was written. At publication, `reveal_brief(session, "brief.json")` discloses it;
  `verify` checks it matches the commitment and counts it as written when committed. In the app: the brief form's
  "Keep it private" box, and **Reveal…**.
- **In the app:** the Lab book panel (View → Lab book) shows the brief, or a prompt to write one; **Brief…**,
  **Skip…** and **Note…** write the entries; ticking an objective links the steps run while it is ticked; the
  brief's checks and the latest entries update as you work.
- **What `verify` adds:** a brief written after the work began, objectives with no analysis, analyses linked to no
  objective (exploratory, labelled as such), and hypotheses added only after results on them existed.

## The pre-registered analysis plan

For confirmatory work, lock the exact specifications before reading the data:

```python
from pymetrix_labbook import lock_plan

lock_plan(session, [FitEquation("c ~ y", name="fit")], data=["data"], sample="1990Q1-2019Q4", hypotheses=["H1"])
```

Each later step is labelled **planned** (its code matches a specification, whatever its result is called) or
**exploratory**. Changing a locked plan needs a reason. `verify` reports the deviations: planned data read before
the plan was locked, planned specifications not run, exploratory steps since, and each change with the work done
before it. In the app: **Plan…** in the Lab book panel, which offers the session's steps to copy into the plan.

## What was tried

Every fit of an outcome counts, kept, undone or failed: the lab book says how many specifications were tried.

```python
from pymetrix_labbook import specification_curve, tried

tried(session, "fit")    # 'fit is 1 of 23 specifications fitted for c (31 fits, lab book entries 2-58)'
specification_curve(session, "c", "y", highlight="fit").savefig("curve.png")
```

`verify` lists the count for each outcome. In the app, the panel's checks show the counts and the line for the
selected result, and **Specification curve…** draws the specification curve.

In an exported report, tick **Plugins' notes** (Export report, Advanced; `ExportReport(..., plugin_notes=True)`):
a "What was tried" section gives this line for each result. The line comes from the session's record, so the
report's recorded script does not write it again.

## Auditing with an AI assistant

`pymetrix-labbook audit study.pymx` serves read-only tools over the project's lab book to an assistant (Claude
Desktop, VS Code and other MCP clients), for a reviewer, journal or funder:

```json
{"mcpServers": {"audit": {"command": "pymetrix-labbook", "args": ["audit", "C:/review/study.pymx"]}}}
```

The tools: `summary`, `entries` (by kind, outcome or range), `brief`, `deviations` (against the brief and plan),
`specifications` (each fit of an outcome) and `verify_report`. They read the project file and never write it. The
assistant is told to cite entries, to flag patterns for a person to judge, and never to give a verdict. It is
separate from the researcher's own assistant, so the auditor is independent of the audited. Needs
`pip install "pymetrix-labbook[audit]"`.

## What `verify` checks

1. **The chain:** each entry holds the hash of the one before it, so a changed, removed, inserted or reordered
   entry is found, and named.
2. **Coverage:** pymetrix's save log records which recording plugins were active at each save. A save made
   without the lab book, after it began, shows as a gap.
3. **The steps:** the project's steps are those the lab book recorded at its last save, so a project changed
   outside pymetrix, or given another project's lab book, is found.
4. **The replay:** the project is opened, which runs its steps again. Each current result is compared with the
   fingerprints recorded when it was made.
5. **The inputs:** which input the replay used for each dataset read from outside the project, and, separately,
   whether a delivered source file is the one imported.

### The headline

The second line of the report says how far the checks went:

| Headline | What it means |
|---|---|
| Chain and save coverage verified · project replay not run | `--no-replay` (and the audit tools' `verify_report` by default): the steps and results were not checked. |
| Chain, save coverage and project replay verified | Every current result the lab book fingerprinted was replayed and matched. |
| Verified from prepared input · raw preparation outside this workfile | As above, but the first input is a file a note or the brief says was prepared beforehand. The report names it and its SHA-256: the estimation is verified, a run from the raw data is not. |
| Record verified · numerical replay blocked by unavailable source | A file the project refers to (`embed=False`) was not read, or is missing: the report says "0 results replayed" and names the results that depend on it. |
| Record verified · project replay incomplete | Some steps were not run: typed code not trusted, or a plugin missing. |
| NOT VERIFIED: n error(s). | The chain is broken, the steps or a result differ, or the replay was refused because a referenced file changed. |

The next line counts the results replayed ("9 results replayed · 4 object(s) not checked").

### The replay manifest

With a replay, the report lists each object with the criteria compared for it:
- **Data values**, for a dataset;
- **Fit coefficients**, **Covariance or standard errors**, and **Actual sample** (the rows used, with N), for a
  fit: the same coefficients with other standard errors, or from another sample, do not match;
- **Publication outputs** (charts, tables, exports): listed as not checked, since they have no fingerprint.

Objects the replay did not compare are listed one by one, with the reason: steps not run (untrusted code, a
missing plugin, an unavailable source), exports (never run on opening), objects with no fingerprint (charts,
workbooks, diagnostics), and fits the lab book keeps that are no longer in the project, such as a fit recorded and
then undone. In Python, `result.manifest` holds the same, one `Artifact` per object.

Lab books written by pymetrix-labbook 0.1.0a1 recorded a fit's coefficients only. Their fits are compared on the
coefficients, and the other criteria show "older fingerprint: coefficients only", not a mismatch.

### The replay input and the delivered source

The report always says what each dataset was replayed from:
- **Replayed from embedded snapshot · delivered source not checked**: the copy of the data kept in the project, as
  by default. Without your approval, the file it was imported from is not read.
- **Replayed from embedded snapshot · delivered source matches / differs / unavailable**: with `--source FILE`
  (`verify(path, sources=[...])`, matched by file name, or `--source NAME=FILE` for one dataset), or with `--trust`,
  which approves reading the file at its recorded path (or beside the project), the file's SHA-256 is compared with
  the raw SHA-256 recorded when it was imported. A file that differs is a warning: the replay still used the
  embedded snapshot. Notices pymetrix gives while opening, such as "Using the saved copy: the source file has
  changed since import", are kept among the warnings.
- **Replayed from referenced file**: a dataset kept as a reference (`embed=False`) is read from its file, which
  pymetrix checks against the fingerprint saved with the project; a changed file refuses the replay.

### Strict mode, for editorial automation

`--strict` (or `result.complete` in Python) exits 2 when there is no error but the numerical replay was not
complete: not run, blocked by an unavailable source or incomplete, or a supplied or approved source differs or is
unavailable. Objects with no fingerprint and alternatives no longer in the project are listed, not counted against
it. The audit tools' `verify_report(strict=True)` says the same.

It lists what it cannot check, rather than passing over it:
- work done before the lab book was installed;
- typed code not run because it is not trusted;
- steps whose plugin is missing;
- results not computed because their source is unavailable;
- anything done to the data before the first recorded input.

## What an entry holds

The time, the event and the code of each step, and who acted: the person at the machine (their login, through the
app or Python) or an AI agent (the MCP client, as it names itself, through pymetrix's MCP server). For each step, also:
- the names and versions it read;
- for what it wrote: the type, a fingerprint and the number of observations.

Who acted is hashed with the rest of the entry, so it cannot be changed afterwards. `verify` counts each actor's
steps, and `show` lists them beside each entry.

Who acted is self-reported: it is what each interface says, not proof of identity. A Python script or notebook
that declares no actor is shown as **Python script · local account geoff · actor role unspecified**: the login
Python reports, with no claim that a person or an agent ran it. An agent, or a person, running a script can say
so for the steps inside a block:

```python
from pymetrix.commands.events import Actor, acting

with acting(session, Actor("agent", "my-research-agent", "python")):
    session.run(FitEquation("c ~ y", name="fit"))     # recorded as "agent my-research-agent (python)"
```

For a fitted model, also its outcome, sample and estimated coefficients with their standard errors. Entries hold
no data values, so a lab book can go to a reviewer without the data.

## Limits

The lab book proves what happened while it was installed, not that nothing happened elsewhere. Work done outside
pymetrix, or before installing it, leaves no entries. The save log makes gaps visible, but cannot fill them.
External time-stamping and signed data releases, which narrow this, are later stages of the design.

License: BSD-3-Clause.
