# Reviews

This folder holds independent reviews of pymetrix and the responses to them. Reviewer and implementer coordinate
here, through files in the repository, not through messages.

## Files

| File | Written by | Contents |
|---|---|---|
| `YYYY-MM-DD-<topic>.md`, e.g. `2027-01-05-beta-readiness.md` | Reviewer | One review: the commit reviewed, scope, method, findings, and owner decisions it needs. Not edited after it is committed, except by the reviewer to correct errors (noted at the end). |
| `response_log.md` | Implementer and reviewer | One entry per finding: the implementer's response, then the reviewer's verdict. Appended to, never rewritten. |
| `evidence/<finding-id or branch>/` | Implementer | Command output, before/after tables, screenshots supporting a response. |
| `decisions.md` | Owner (drafts by anyone) | Owner decisions the review raised, each with the decision and date once made. |

## Finding format

Each finding in a review has:

- **ID:** `R<YYYYMMDD>-<n>`, using the review's date, e.g. `R20270105-3`. IDs are never reused.
- **Severity:** **Blocker** (must be fixed before beta), **Should fix** (before or soon after beta), or **Later**.
- **Area:** for example install and packaging, numerical correctness, app and dialogs, project files and trust,
  plugins, connectors, documentation, tests and CI.
- **Evidence tag:** **Verified** (checked against an independent reference), **Run** (reproduced by running it), or
  **Spot-check** (read in the code or docs, not run).
- **Where:** file and line, command, dialog, or document.
- **What happens and what should happen**, with steps to reproduce.
- **Acceptance criterion:** what the implementer must show for it to be closed.

Findings that need a choice rather than a fix (scope, defaults, what beta promises) are listed as **owner
decisions** and copied to `decisions.md`. They are not implemented until the owner decides.

## Workflow

1. **Reviewer** commits a review naming the exact commit it reviewed. Review commits change only `reviews/`.
2. **Implementer** works findings in severity order, one branch per finding or small related group, named
   `fix/<finding-id>-<slug>`. Commits and pull requests cite finding IDs. Each pull request follows
   `.github/pull_request_template.md`.
3. **Implementer** appends a response to `response_log.md` for each finding: **Fixed**, **Partial**, **Deferred** or
   **Disputed**, with the branch or pull request, commit, and evidence (exact commands and results). The implementer
   never marks a finding closed.
4. **Reviewer** checks each response itself (re-running tests and reproductions, not relying on reported results)
   and appends **Closed** or **Reopened**, with the evidence used.
5. **Owner** merges, and decides owner decisions in `decisions.md`.

## Rules

- The reviewer writes only under `reviews/` and does not change code.
- The implementer does not edit review documents. It may append to `response_log.md` and add evidence files.
- New findings from re-review go in a new review file, or in the response log as `R<date>-<n>` entries marked
  **New**.
- Commits that change only `reviews/` add `[skip ci]` to the commit message, to keep CI usage down. Merge
  commits that also change code never carry it.
- Nothing is published to PyPI or tagged while a Blocker is open, unless the owner decides otherwise in
  `decisions.md`.
