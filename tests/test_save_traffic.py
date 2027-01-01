"""scripts/save_traffic.py: GitHub's traffic, kept past its 14 days (the `traffic` workflow)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import save_traffic  # noqa: E402


def _api(day: str, views: list[tuple[str, int, int]], stars: int = 1):
    def fetch(path: str):
        if path.endswith("/traffic/views"):
            return {"views": [{"timestamp": f"{d}T00:00:00Z", "count": c, "uniques": u} for d, c, u in views]}
        if path.endswith("/traffic/clones"):
            return {"clones": [{"timestamp": f"{day}T00:00:00Z", "count": 100, "uniques": 9}]}
        if path.endswith("/referrers"):
            return [{"referrer": "pypi.org", "count": 4, "uniques": 1}]
        if path.endswith("/paths"):
            return [{"path": "/o/r", "title": "Overview", "count": 36, "uniques": 8}]
        return {"stargazers_count": stars, "forks_count": 1, "subscribers_count": 0}
    return fetch


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_days_are_kept_past_the_window_and_a_partial_day_is_replaced(tmp_path):
    save_traffic.save(tmp_path, "o/r", _api("2026-12-02", [("2026-12-01", 7, 1), ("2026-12-02", 3, 1)]), "2026-12-02")
    # a day later: 1 December has left GitHub's window, and 2 December is complete
    save_traffic.save(tmp_path, "o/r", _api("2026-12-03", [("2026-12-02", 25, 4), ("2026-12-03", 1, 1)], stars=2),
                      "2026-12-03")
    views = _rows(tmp_path / "views.csv")
    assert [(r["date"], r["count"], r["uniques"]) for r in views] == [
        ("2026-12-01", "7", "1"), ("2026-12-02", "25", "4"), ("2026-12-03", "1", "1")]
    assert [r["date"] for r in _rows(tmp_path / "clones.csv")] == ["2026-12-02", "2026-12-03"]
    assert [(r["fetched"], r["stars"]) for r in _rows(tmp_path / "repo.csv")] == [("2026-12-02", "1"), ("2026-12-03", "2")]


def test_a_second_run_on_the_same_day_replaces_that_days_snapshot(tmp_path):
    for _ in range(2):
        save_traffic.save(tmp_path, "o/r", _api("2026-12-02", [("2026-12-02", 3, 1)]), "2026-12-02")
    assert _rows(tmp_path / "referrers.csv") == [
        {"fetched": "2026-12-02", "referrer": "pypi.org", "count": "4", "uniques": "1"}]
    assert len(_rows(tmp_path / "paths.csv")) == 1 and len(_rows(tmp_path / "views.csv")) == 1
