"""Summarise ``check_upgrade.py``'s results: every difference grouped by item, stage and object.

    python -I tests/upgrade/summarize.py OUT/results.json [item ...]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict


def main() -> None:
    results = json.load(open(sys.argv[1]))
    only = sys.argv[2:]
    totals = defaultdict(int)
    for item, r in results.items():
        for stage, st in r["stages"].items():
            if "compared" in st:
                totals[f"{stage} compared"] += st["compared"]
                totals[f"{stage} differ"] += len(st["diffs"])
            else:
                totals[f"{stage} fatal"] += 1
        if only and item not in only:
            continue
        print(f"=== {item}  (A: {r['a_failures']} failed steps, script error {r['a_script_error']!r}, "
              f"{r['a_nonreproducible']} numbers not reproducible in A)")
        for stage, st in r["stages"].items():
            if "fatal" in st:
                print(f"  [{stage}] FATAL {st['fatal']}")
                continue
            by_obj = defaultdict(list)
            for obj, k, a, b in st["diffs"]:
                by_obj[obj].append((k, a, b))
            print(f"  [{stage}] {st['compared']} compared, {len(st['diffs'])} differ; missing objects "
                  f"{st['missing_objects']}; missing numbers {st['missing_numbers']} {st['missing_examples']}")
            for obj, rows in by_obj.items():
                print(f"     {obj}: {len(rows)} differ")
                for k, a, b in rows[:8]:
                    rel = abs(a - b) / abs(a) if a not in (0, None) and b is not None else float("nan")
                    print(f"        {k}: A {a!r}  B {b!r}  rel {rel:.2e}")
            for e in st.get("errors", []):
                print(f"     step error: {e}")
            for w in st.get("new_warnings", []):
                print(f"     new warning: {w}")
            for t in st.get("retried_a_failures", []):
                print(f"     A's failed step {t['step']}: {t['now']}")
    print("TOTALS", dict(totals))


if __name__ == "__main__":
    main()
