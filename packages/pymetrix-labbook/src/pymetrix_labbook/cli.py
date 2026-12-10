"""``pymetrix-labbook``: check a project's lab book, list its entries, or serve read-only audit tools over MCP.

``pymetrix-labbook verify`` exits 0 when the checks found no error, 1 when they did, and with ``--strict`` 2 when there
is no error but the numerical replay was not complete (not run, blocked by an unavailable source, or partial), or a
supplied or approved source file differs from the one imported or is unavailable."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pymetrix-labbook", description="Check or list the lab book of a pymetrix project.")
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("verify", help="check the chain, the save log, the steps and a replay")
    check.add_argument("project")
    check.add_argument("--no-replay", action="store_true", help="check the lab book only, without opening the project")
    check.add_argument("--trust", action="store_true", help="run the project's typed code in the replay and read the files "
                       "it reads outside itself, comparing each source file with the one imported (read it first)")
    check.add_argument("--source", action="append", default=[], metavar="FILE",
                       help="a delivered source file to compare with the one imported (matched by file name, or "
                            "NAME=FILE for dataset NAME); repeat for several")
    check.add_argument("--strict", action="store_true",
                       help="exit 2 unless the numerical replay is complete: for editorial automation")
    show = sub.add_parser("show", help="list the lab book's entries")
    show.add_argument("project")
    audit = sub.add_parser("audit", help="serve read-only audit tools over MCP (stdio), for an auditor's assistant")
    audit.add_argument("project")
    args = parser.parse_args(argv)
    from pymetrix.errors import SpecificationError

    try:
        return _run(args)
    except SpecificationError as exc:  # a project file refused (damaged, hostile, not a project): say why, no traceback
        print(f"{args.project}: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.action == "audit":
        from .audit import build_audit_server

        build_audit_server(args.project).run("stdio")
        return 0

    if args.action == "verify":
        from .verify import verify

        sources: dict[str, str] = {}  # dataset name -> file; files given alone are matched by file name
        for i, given in enumerate(args.source):
            name, eq, file = given.partition("=")
            if eq and not Path(given).exists():
                sources[name] = file
            else:
                sources[f"file {i + 1}"] = given
        result = verify(args.project, replay=not args.no_replay, trust=True if args.trust else None, sources=sources)
        print(result)
        if not result.ok:
            return 1
        if args.strict and not result.complete:
            print("\nStrict: not complete: " + "; ".join(result.strict_problems))
            return 2
        return 0

    from ._archive import open_project
    from .chain import Chain
    from .recorder import FILE, KEY
    from .verify import describe_actor

    with open_project(args.project) as z:
        try:
            blob = z.read(f"attachments/{KEY}/{FILE}")
        except KeyError:
            print(f"{args.project} has no lab book", file=sys.stderr)
            return 1
    for e in Chain.from_bytes(blob).entries:
        data = e.get("data", {})
        what = (data.get("code") or ", ".join(data.get("codes", [])) or data.get("path", "") or data.get("title", "")
                or data.get("text", "") or data.get("reason", "")
                or (f"{len(data['specifications'])} specification(s)" if "specifications" in data else "")
                or data.get("brief", {}).get("title", "") or data.get("hash", ""))
        first = str(what).strip().splitlines()[0] if str(what).strip() else ""
        by = describe_actor(e.get("by")) if "by" in e else ""
        print(f"{e.get('seq', '?'):>4}  {e.get('time', '')}  {e.get('event', '?'):<9} {e.get('during', ''):<13} {by:<24} {first}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
