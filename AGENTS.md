# Guide for AI agents

People and AI agents work on this repository. Read `CONTRIBUTING.md` first: its rules on tests, independent
numerical checks, documentation, sign-off and AI-assisted contributions apply to agents too.

## Roles and review protocol

Implementation and review are kept apart:

- **Owner** (the project lead) sets scope and priorities, decides owner decisions, and merges to `main`.
- **Reviewer** (an independent agent, currently Codex, doing the beta-readiness review) reviews the code base and
  pull requests, and writes only under `reviews/`.
- **Implementer** (Claude Code sessions) fixes findings, one branch and pull request per finding or small group.

The review protocol, file layout and finding format are in [reviews/README.md](reviews/README.md). Every
agent reads it, the latest review in `reviews/`, and `reviews/response_log.md` before starting work.

Feature development is paused while the beta-readiness review runs. Implementers fix review findings only, until the
owner says otherwise in `reviews/response_log.md` or directly.
