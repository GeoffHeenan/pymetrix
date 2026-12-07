"""Revisions of quarterly national accounts: ``qna_revisions`` makes a real-time database (a revisions triangle) from
successive rounds and the revisions indicators of the IMF *Quarterly National Accounts Manual* (2017), chapter 12.

    rounds = [qna_2025q3, qna_2025q4_flash, qna_2025q4, qna_2026q1]     # QNAResults, each with its release date
    rev = qna_revisions(rounds, series="GDP", measure="growth")        # recorded: officialstats:qna_revisions
    rev.triangle()       # a row per release, a column per quarter: Example 12.1's layout
    rev.indicators()     # mean revision, mean absolute revision, standard deviation and range (Example 12.2)
    rev.flash()          # each flash estimate against the release that followed it

The vintages are a core ``VintageTable`` (``VintageTable.from_datasets``, one vintage a release), so its ``triangle``
(by release number), ``release(k)``, ``latest()`` and ``plot()`` are reused, and ``revision_analysis`` gives Mankiw
and Shapiro's news and noise tests on the same table. Published figures (the Manual's example, or an office's past
releases) are given as ``{release date: series}`` instead of rounds and taken as they are.

**The indicators** (QNA Manual 2017, paragraphs 12.35-12.38 and Example 12.2): a revision is a later estimate less
the first, R = L - P. For each pair of estimates compared (the second against the first; the estimate a year after
the first, which with one release a quarter is the fifth, against the first; the latest against the first), over
the quarters that have both: the mean revision MR (the average of R), the mean absolute revision MAR (the average of
|R|), the standard deviation of revisions STDR (with n - 1) and the range RR (the largest less the smallest R).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pymetrix.errors import DataError, SpecificationError
from pymetrix.extension import api

from .qna import LABEL, QNAResult, _version

MEASURES = ("growth", "growth-year", "level")


def _release_day(label: Any, what: str) -> pd.Timestamp:
    try:
        day = pd.Timestamp(str(label))
    except (ValueError, TypeError) as exc:
        raise SpecificationError(f"{what}: a release is named by its date (2026-03-15, or June 2010), not {label!r}") from exc
    if pd.isna(day):
        raise SpecificationError(f"{what}: give the release's date")
    return day.normalize()


def _as_series(value: Any, what: str) -> pd.Series:
    if isinstance(value, pd.Series):
        s = value
    elif isinstance(value, pd.DataFrame) and value.shape[1] == 1:
        s = value.iloc[:, 0]
    elif hasattr(value, "frame") and isinstance(value.frame, pd.DataFrame) and value.frame.shape[1] == 1:
        s = value.frame.iloc[:, 0]
    else:
        raise SpecificationError(f"{what}: a release's figures are one series (a pandas Series, or a dataset of one column)")
    idx = s.index if isinstance(s.index, pd.PeriodIndex) else pd.PeriodIndex([pd.Period(str(p), freq="Q") for p in s.index])
    return pd.Series(np.asarray(s, dtype=float), index=idx.asfreq("Q"))


class QNARevisions:
    """Revisions of one QNA series across releases: the ``vintages`` (a core ``VintageTable``, a column per release),
    which releases were flash estimates (``stages``), and ``provenance``. Verbs: ``triangle``, ``by_release``,
    ``revisions``, ``indicators``, ``flash``, ``analysis``, ``summary``, ``to_frame``, ``plot``."""

    provenance: Any  # the releases, the series and the measure (pymetrix.metadata.Provenance)

    def __init__(self, vintages: Any, stages: dict[pd.Timestamp, str], labels: dict[pd.Timestamp, str], series: str,
                 measure: str, provenance: Any, per_year: int = 4, name: str = "") -> None:
        self.vintages = vintages
        self.stages = stages
        self.labels = labels
        self.series = series
        self.measure = measure
        self.provenance = provenance
        self.per_year = per_year
        self.name = name

    @property
    def releases(self) -> list[pd.Timestamp]:
        return list(self.vintages.vintage_dates)

    def triangle(self) -> pd.DataFrame:
        """The real-time database as the QNA Manual's Example 12.1 prints it: a row per release (labelled by its date,
        and "(flash)" for a flash estimate), a column per reference quarter."""
        out = self.vintages.values.T.copy()
        out.index = [self.labels[d] + (" (flash)" if self.stages.get(d) == "flash" else "") for d in out.index]
        out.index.name = "release"
        out.columns = [str(c) for c in out.columns]
        out.columns.name = "quarter"
        return out

    def by_release(self) -> pd.DataFrame:
        """A row per quarter, a column per estimate (1: the first published, 2: the second...): the triangle by
        estimate (``VintageTable.triangle``)."""
        return self.vintages.triangle()

    def _pairs(self) -> list[tuple[str, pd.Series]]:
        tri = self.by_release()
        out = []
        if 2 in tri.columns:
            out.append(("second estimate", tri[2]))
        k = self.per_year + 1  # with one release a quarter, the estimate a year after the first is the fifth
        if k in tri.columns:
            out.append(("estimate after one year", tri[k]))
        out.append(("latest estimate", self.vintages.latest()))
        return out

    def revisions(self) -> pd.DataFrame:
        """Example 12.2's columns: each quarter's first estimate, and each later estimate with its revision from the
        first (later less first)."""
        tri = self.by_release()
        first = tri[1] if 1 in tri.columns else pd.Series(np.nan, index=tri.index)
        cols = {"first estimate": first}
        for label, later in self._pairs():
            cols[label] = later
            cols[f"{label} less first"] = later - first
        out = pd.DataFrame(cols)
        out.index = [str(p) for p in out.index]
        out.index.name = "quarter"
        return out

    def indicators(self) -> pd.DataFrame:
        """The revisions indicators of Example 12.2, a row for each later estimate against the first (over the
        quarters that have both): n, mean revision (MR), mean absolute revision (MAR), standard deviation (STDR, with
        n - 1) and range (RR)."""
        rev = self.revisions()
        rows = {}
        for label, _ in self._pairs():
            r = rev[f"{label} less first"].dropna()
            n = len(r)
            rows[f"{label} against the first"] = {
                "n": n, "mean revision": float(r.mean()) if n else np.nan,
                "mean absolute revision": float(r.abs().mean()) if n else np.nan,
                "standard deviation": float(r.std(ddof=1)) if n > 1 else np.nan,
                "range": float(r.max() - r.min()) if n else np.nan}
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "revision"
        return out

    def flash(self) -> pd.DataFrame:
        """Each flash estimate's newest quarter against the release that followed it: the quarter, the flash, the
        next estimate and the revision (next less flash)."""
        dates = self.releases
        rows = []
        for k, d in enumerate(dates):
            if self.stages.get(d) != "flash" or k + 1 >= len(dates):
                continue
            column = self.vintages.values[d]
            quarter = column.last_valid_index()
            later = self.vintages.values[dates[k + 1]].get(quarter, np.nan)
            rows.append({"flash release": self.labels[d], "quarter": str(quarter), "flash": float(column[quarter]),
                         "next release": self.labels[dates[k + 1]], "next estimate": float(later),
                         "revision": float(later - column[quarter])})
        return pd.DataFrame(rows, columns=["flash release", "quarter", "flash", "next release", "next estimate", "revision"])

    def analysis(self, releases: int = 4) -> Any:
        """Core's ``revision_analysis`` of the same vintages: revisions from the first release to releases 2 ...
        ``releases`` and to the latest, with Mankiw and Shapiro's news and noise tests (needs four quarters with a
        first and a latest estimate)."""
        from pymetrix import revision_analysis

        return revision_analysis(self.vintages, releases=releases)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The triangle (a row per release); or ``by_release``, ``revisions``, ``indicators``, ``flash``, or a view by
        its title."""
        simple = {None: self.triangle, "triangle": self.triangle, "by_release": self.by_release,
                  "revisions": self.revisions, "indicators": self.indicators, "flash": self.flash}
        if view in simple:
            return simple[view]()
        from pymetrix.extension import views_frame

        return views_frame(self, view)

    def plot(self, periods: int = 24) -> Any:
        """The revisions of the last ``periods`` quarters as a heat map, by estimate (``VintageTable.plot``)."""
        return self.vintages.plot(periods)

    def summary(self) -> Any:
        from pymetrix.output import Table

        dates = self.releases
        rows = [["series", self.series], ["measure", {"growth": "change on the quarter before (per cent)",
                                                      "growth-year": "change on a year before (per cent)",
                                                      "level": "as published"}[self.measure]],
                ["releases", f"{len(dates)}: {self.labels[dates[0]]} to {self.labels[dates[-1]]}" if dates else "none"],
                ["quarters", f"{self.vintages.periods[0]} to {self.vintages.periods[-1]}"]]
        flashes = sum(1 for d in dates if self.stages.get(d) == "flash")
        if flashes:
            rows.append(["flash estimates", str(flashes)])
        for label, r in self.indicators().iterrows():
            if r["n"]:
                rows.append([f"{label}: mean revision", f"{r['mean revision']:.3f} ({int(r['n'])} quarters)"])
                rows.append([f"{label}: mean absolute revision", f"{r['mean absolute revision']:.3f}"])
        return Table(["value"], [[x[1]] for x in rows], index=[x[0] for x in rows], index_name="",
                     title=f"QNA revisions{': ' + self.name if self.name else ''}", notes=[LABEL + "."])

    def __repr__(self) -> str:
        return f"QNARevisions({self.series}, {len(self.releases)} releases, {self.measure})"


def _from_result(result: QNAResult, series: str, measure: str, prices: str, adjusted: bool) -> pd.Series:
    s = result.series(series or None, prices=prices, adjusted=adjusted)
    if measure == "growth":
        return 100 * (s / s.shift(1) - 1)
    if measure == "growth-year":
        return 100 * (s / s.shift(4) - 1)
    return s


@api("officialstats:qna_revisions")
def qna_revisions(rounds: Any, *, series: str = "", measure: str = "growth", prices: str = "volume",
                  adjusted: bool = False, name: str = "") -> QNARevisions:
    """The revisions of one series across QNA releases. ``rounds``: ``QNAResult``s from ``compile_qna``, each with
    its ``release`` date (flash rounds are marked so), or ``{release date: series}`` of published figures, taken as
    they are. For rounds: ``series`` (an aggregate or total; the first total by default), ``prices`` (``volume``,
    ``current`` or ``deflator``), ``adjusted`` (seasonally adjusted, a total indirectly) and ``measure``
    (``growth``: the change on the quarter before, per cent; ``growth-year``: on a year before; ``level``). Returns a
    ``QNARevisions``."""
    from pymetrix import Dataset, VintageTable
    from pymetrix.metadata import Provenance

    if measure not in MEASURES:
        raise SpecificationError(f"measure is one of {', '.join(MEASURES)}, not {measure!r}")
    figures: dict[pd.Timestamp, pd.Series] = {}
    stages: dict[pd.Timestamp, str] = {}
    labels: dict[pd.Timestamp, str] = {}
    if isinstance(rounds, Mapping):
        items = [(k, v, "published") for k, v in rounds.items()]
        variable = series or "published figures"
    elif isinstance(rounds, Sequence) and not isinstance(rounds, str):
        items = []
        for r in rounds:
            if not isinstance(r, QNAResult):
                raise SpecificationError(f"rounds are QNA results (Compile → QNA compilation…), not {type(r).__name__}")
            if not r.release:
                raise SpecificationError("each round needs its release date (compile_qna(..., release='2026-03-15'))")
            items.append((r.release, r, r.stage))
        variable = series or (rounds[0].totals[0] if rounds else "")
    else:
        raise SpecificationError("rounds are QNA results, or {release date: series} of published figures")
    if len(items) < 2:
        raise SpecificationError("revisions need two releases or more")
    for label, value, stage in items:
        day = _release_day(label, "rounds")
        if day in figures:
            raise DataError(f"two releases on {day.date()}: one release a day")
        if isinstance(value, QNAResult):
            figures[day] = _from_result(value, series, measure, prices, adjusted)
        else:
            figures[day] = _as_series(value, f"the release of {label}")
        stages[day] = stage
        labels[day] = str(label)
    data = {d: Dataset.from_frame(pd.DataFrame({"x": s.to_numpy()}, index=pd.PeriodIndex(s.index, name="time")))
            for d, s in sorted(figures.items())}
    vintages = VintageTable.from_datasets(data, "x", source="QNA releases")
    vintages = VintageTable(variable, vintages.values, source="QNA releases")
    prov = Provenance.from_inputs(
        {"series": variable, "measure": measure, "prices": prices, "adjusted": bool(adjusted),
         "releases": [labels[d] for d in sorted(labels)], "flash": [labels[d] for d in sorted(labels) if stages[d] == "flash"]},
        {"type": "QNA revisions", "plugin": f"pymetrix-official-stats {_version()}", "label": LABEL,
         "indicators": "mean revision, mean absolute revision, standard deviation, range (QNA Manual 2017, Example 12.2)"},
        wraps="pymetrix_official_stats.qna_revisions")
    return QNARevisions(vintages, stages, labels, variable, measure, prov, name=name)


__all__ = ["MEASURES", "QNARevisions", "qna_revisions"]
