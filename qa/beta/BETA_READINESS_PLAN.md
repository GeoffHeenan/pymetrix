# Independent beta certification
Baseline 13e97e57a37c7043214d4f811646e4e4f0798de2. Honor docs/design/beta-plan.md and research/road-to-beta.md. Audit stable numerical oracles, beta tests, experimental isolation, data integrity, migrations, API/GUI/CLI/MCP, all companion packages, packaging and release gates. No main pushes, merges or publication. Record source inspection separately from executed tests and CI. No unresolved P0/P1 in supported scope. Reconcile existing QA and collaborator must-fix items before certification.

## Findings ledger
| ID | Finding | Status |
|---|---|---|
| QA-001 | Theil T zero-weight validation | source finding |
| QA-002 | weighted quantile fixed tolerance | source finding |
| QA-003 | constant origin mobility | source finding |
| QA-004 | fractional VAR grid | draft PR #97 |
| QA-005 | mixing time zero | draft PR #97 |
| QA-006 | nonunique stationary summary | source finding |
| QA-007 | unknown probabilities plotted as zero | source finding |
| QA-008 | spectral gap documentation | source finding |

PR #97 tests not executed locally. Next: inspect CI, inequality fixes, supported estimation and data paths. Full certification outstanding.
