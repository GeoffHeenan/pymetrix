"""Save the repository's GitHub traffic, which GitHub keeps for 14 days only (the `traffic` workflow runs it daily).

    python scripts/save_traffic.py OUT_DIR          # reads the API with GH_TOKEN (needs Administration: read)

Writes, in OUT_DIR, adding to what is there:

- views.csv and clones.csv: date, count, uniques, one row a day. A day is replaced by a later reading of it, since
  GitHub's figures for the current day are partial; days older than GitHub's window are kept as they were.
- referrers.csv and paths.csv: fetched, name (and title for a path), count, uniques: GitHub's totals for the 14 days
  before `fetched`, one set of rows per day they are fetched (they overlap, so don't add them across days).
- repo.csv: fetched, stars, forks, watchers.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys
import urllib.request
from pathlib import Path

API = "https://api.github.com"


def get(path: str, token: str) -> object:
    req = urllib.request.Request(f"{API}/{path}", headers={
        "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "pymetrix-traffic"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def merge_daily(old: list[dict[str, str]], new: list[dict[str, object]]) -> list[dict[str, object]]:
    """Rows by date: a date in ``new`` replaces the same date in ``old``; sorted by date."""
    by_date: dict[str, dict[str, object]] = {r["date"]: r for r in old}
    by_date.update({str(r["date"]): r for r in new})
    return [by_date[d] for d in sorted(by_date)]


def merge_snapshot(old: list[dict[str, str]], new: list[dict[str, object]], fetched: str) -> list[dict[str, object]]:
    """Today's snapshot replaces any earlier one fetched today; the other days' are kept."""
    return [r for r in old if r["fetched"] != fetched] + new


def daily(items: list[dict]) -> list[dict[str, object]]:
    return [{"date": i["timestamp"][:10], "count": i["count"], "uniques": i["uniques"]} for i in items]


def save(out: Path, repo: str, fetch, today: str) -> None:
    """Fetch the traffic of ``repo`` with ``fetch(path)`` and add it to the CSV files in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    base = f"repos/{repo}"
    for name, key in (("views", "views"), ("clones", "clones")):
        rows = daily(fetch(f"{base}/traffic/{name}")[key])
        write(out / f"{name}.csv", ["date", "count", "uniques"], merge_daily(read(out / f"{name}.csv"), rows))
    referrers = [{"fetched": today, "referrer": r["referrer"], "count": r["count"], "uniques": r["uniques"]}
                 for r in fetch(f"{base}/traffic/popular/referrers")]
    write(out / "referrers.csv", ["fetched", "referrer", "count", "uniques"],
          merge_snapshot(read(out / "referrers.csv"), referrers, today))
    paths = [{"fetched": today, "path": p["path"], "title": p["title"], "count": p["count"], "uniques": p["uniques"]}
             for p in fetch(f"{base}/traffic/popular/paths")]
    write(out / "paths.csv", ["fetched", "path", "title", "count", "uniques"],
          merge_snapshot(read(out / "paths.csv"), paths, today))
    r = fetch(base)
    repo_row = [{"fetched": today, "stars": r["stargazers_count"], "forks": r["forks_count"],
                 "watchers": r["subscribers_count"]}]
    write(out / "repo.csv", ["fetched", "stars", "forks", "watchers"],
          merge_snapshot(read(out / "repo.csv"), repo_row, today))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    token, repo = os.environ.get("GH_TOKEN", ""), os.environ.get("GITHUB_REPOSITORY", "GeoffHeenan/pymetrix")
    if not token:
        print("GH_TOKEN is not set", file=sys.stderr)
        return 2
    save(Path(argv[1]), repo, lambda p: get(p, token), dt.datetime.now(dt.timezone.utc).date().isoformat())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
