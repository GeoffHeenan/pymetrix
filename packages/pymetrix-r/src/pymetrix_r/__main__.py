"""The command line: ``python -m pymetrix_r analysis.R`` prints the translated script; ``--report`` the report (a row
per line, with its status and reason); ``--data name=path`` says where a file the script reads is now (repeatable);
``--entity name=column`` names a file's identifier column; ``--run`` runs the steps in a new session and lists the
objects made; ``--fixest-vcov iid`` for scripts written for a fixest whose default covariance is iid."""

from __future__ import annotations

import argparse
import sys
from typing import Any


def _pairs(values: list[str] | None, what: str) -> dict[str, str]:
    out = {}
    for v in values or []:
        key, sep, value = v.partition("=")
        if not sep:
            raise SystemExit(f"--{what} takes name=value, not {v!r}")
        out[key] = value
    return out


def main(argv: Any = None) -> int:
    from . import FIXEST_VCOV, translate_r

    parser = argparse.ArgumentParser(prog="pymetrix-r", description="Translate an R script into a pymetrix script.")
    parser.add_argument("script", help="the R script (.R)")
    parser.add_argument("--data", action="append", metavar="FILE=PATH", help="where a file the script reads is now")
    parser.add_argument("--entity", action="append", metavar="FILE=COLUMN", help="the column that identifies a file's rows")
    parser.add_argument("--report", action="store_true", help="print the report instead of the script")
    parser.add_argument("--run", action="store_true", help="run the steps in a new session and list what they made")
    parser.add_argument("--fixest-vcov", choices=FIXEST_VCOV, default="cluster",
                        help="what feols does without vcov=: the default of the fixest version the script was written for")
    parser.add_argument("-o", "--output", help="write the script (or the report) to this file")
    args = parser.parse_args(argv)
    options = {k: {"entity": v} for k, v in _pairs(args.entity, "entity").items()}
    t = translate_r(args.script, _pairs(args.data, "data"), read_options=options, fixest_vcov=args.fixest_vcov)
    text = t.report.to_text() if args.report else t.script
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + ("\n" if not text.endswith("\n") else ""))
    else:
        sys.stdout.write(text + ("\n" if not text.endswith("\n") else ""))
    if args.run:
        out = t.run()
        sys.stdout.write("made: " + ", ".join(sorted(out["session"].objects)) + "\n")
    counts = t.report.counts()
    sys.stderr.write("; ".join(f"{n} {s}" for s, n in counts.items()) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
