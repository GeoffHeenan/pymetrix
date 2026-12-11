"""Figure-by-figure news for nowcasting models without a state-space form (bridge equations, MIDAS).

    news = bridge.news(quarterly, monthly.as_of("2025-04-15"), quarterly, monthly.as_of("2025-02-15"))
    news.details             # each new figure: period, series, observed, expected, news, weight, impact, release, released
    news.revisions_by_series # each series' revised figures' impact

A factor model's news comes from its Kalman filter (Banbura and Modugno 2014): each new figure's impact is a weight
times its news (observed less expected), all at once. A bridge equation or a MIDAS regression has no such form, so its
news is computed by adding the figures one at a time, with the model's parameters held fixed: start from the data as
they were, apply the revisions (each series' revised figures together), then add each new figure in the order it was
published (the release calendar's day when one is given, else each series' publication lag; figures out on the same
day by release, then in the data's order of series), and take the change in the nowcast at each step. The steps add up
to the change in the nowcast exactly. ``expected`` is the value the model had in place of the figure before it came
out (the indicator's autoregressive forecast, which completes the quarter's months), so ``news`` is the surprise and
``weight`` its impact per unit; figures the model did not forecast (a target's own figure) have no expected value.

Because the months still missing are forecast from those known, a figure's impact depends on the figures added before
it: the order is part of the decomposition, and is recorded with it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .data import Dataset

FIGURE_COLUMNS = ["period", "series", "observed", "expected", "news", "weight", "impact", "release", "released"]
REVISION_COLUMNS = ["period", "series", "previous", "revised", "revision", "weight", "impact"]
ORDER_TEXT = ("one at a time, parameters held fixed: revisions first (each series' together), then each new figure "
              "in the order it was published ({how}; on the same day by release, then by series)")

# what predict returns: the nowcast, and the data the model read with its missing months filled (for expected values)
Predict = Callable[["Dataset", "Dataset"], tuple[float, "Dataset | None"]]


def _rebuilt(template: Dataset, frame: pd.DataFrame) -> Dataset:
    from .data import Dataset

    return Dataset(frame, template.axes, template.variables, None, template.meta)


def _release_info(data: Dataset, calendar: Any, lags: Mapping[str, int] | None) -> dict[str, tuple[pd.DatetimeIndex, list[str]]]:
    """Each series' publication day and release, by period (as ``as_of`` dates them); {} when they cannot be told."""
    from .release_calendar import release_days

    if not isinstance(data.frame.index, pd.PeriodIndex):
        return {}
    try:
        resolved = calendar.for_data(data, lags) if calendar is not None else None
        return {name: (days, release) for name, (days, _, release) in release_days(data, lags, resolved).items()}
    except Exception:  # noqa: BLE001 - an index the calendar cannot date: the figures keep the data's order
        return {}


def _changes(old: pd.DataFrame, new: pd.DataFrame, names: Sequence[str]) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """The cells of ``names`` new in ``new`` (missing in ``old``) and those revised (or withdrawn), in the data's order."""
    added, revised = [], []
    for name in names:
        n = new[name].astype(float)
        o = old[name].astype(float).reindex(n.index) if name in old.columns else pd.Series(np.nan, index=n.index)
        for period in n.index[n.notna() & o.isna()]:
            added.append((name, period))
        for period in n.index[(o.notna() & (n.isna() | (n != o)))]:
            revised.append((name, period))
    return added, revised


def _start(old: Dataset, new: Dataset, names: Sequence[str]) -> pd.DataFrame:
    """The newer data with the series the model reads as they were in the older data (on the newer data's periods)."""
    frame = new.frame.copy()
    for name in names:
        frame[name] = old.frame[name].astype(float).reindex(frame.index) if name in old.names else np.nan
    return frame


def figure_news(predict: Predict, before: tuple[Dataset, Dataset], after: tuple[Dataset, Dataset],
                used: tuple[Sequence[str], Sequence[str]], calendar: Any = None,
                lags: Mapping[str, int] | None = None) -> dict[str, Any]:
    """The news of each figure new in ``after`` (low and high data) against ``before``, and the impact of each series'
    revisions, by adding them one at a time to the older data with ``predict`` (the model, parameters fixed).
    ``used``: the low and the high series the model reads (others are not looked at). Returns the nowcasts before and
    after, the figures' rows, the revisions' rows and their total, and how the figures were ordered."""
    (lo0, hi0), (lo1, hi1) = before, after
    used_lo = [n for n in used[0] if n in lo1.names]
    used_hi = [n for n in used[1] if n in hi1.names]
    value_before, _ = predict(lo0, hi0)
    value_after, _ = predict(lo1, hi1)
    frames = {"low": _start(lo0, lo1, used_lo), "high": _start(hi0, hi1, used_hi)}
    templates = {"low": lo1, "high": hi1}
    newer = {"low": lo1.frame, "high": hi1.frame}
    added: list[tuple[str, str, Any]] = []
    revised: list[tuple[str, str, Any]] = []
    for which, names in (("low", used_lo), ("high", used_hi)):
        a, r = _changes(frames[which], newer[which], names)
        added += [(which, s, p) for s, p in a]
        revised += [(which, s, p) for s, p in r]
    info = {"low": _release_info(lo1, calendar, lags), "high": _release_info(hi1, calendar, lags)}
    position = {(w, s): i for i, (w, s) in enumerate([("low", n) for n in used_lo] + [("high", n) for n in used_hi])}

    def when(which: str, series: str, period: Any) -> tuple[pd.Timestamp, str]:
        days, release = info[which].get(series, (None, None))
        if days is None:
            return pd.NaT, series
        at = newer[which].index.get_loc(period)
        return days[at], str(release[at])

    def step() -> tuple[float, Dataset | None]:
        return predict(_rebuilt(templates["low"], frames["low"]), _rebuilt(templates["high"], frames["high"]))

    current, filled = step()
    start_value = current
    revision_rows = []
    by_series: dict[tuple[str, str], list[Any]] = {}
    for which, series, period in revised:
        by_series.setdefault((which, series), []).append(period)
    for (which, series), periods in sorted(by_series.items(), key=lambda kv: position[kv[0]]):
        old = frames[which].loc[periods, series].to_numpy(float).copy()
        new = newer[which].loc[periods, series].to_numpy(float)
        frames[which].loc[periods, series] = new
        value, filled = step()
        impact, current = value - current, value
        one = len(periods) == 1
        revision = float(new[0] - old[0]) if one else np.nan
        period_text = str(periods[0]) if one else f"{periods[0]} to {periods[-1]} ({len(periods)} figures)"
        revision_rows.append({"period": period_text, "series": series, "previous": float(old[0]) if one else np.nan,
                              "revised": float(new[0]) if one else np.nan, "revision": revision,
                              "weight": impact / revision if one and np.isfinite(revision) and revision != 0 else np.nan, "impact": impact})
    revisions_total = current - start_value
    timed = [(when(w, s, p), w, s, p) for w, s, p in added]
    timed.sort(key=lambda t: (t[0][0] if pd.notna(t[0][0]) else pd.Timestamp.max, t[0][1], position[(t[1], t[2])], t[3]))
    rows = []
    for (day, release), which, series, period in timed:
        expected = np.nan
        if which == "high" and filled is not None and series in filled.names and period in filled.frame.index:
            expected = float(filled.frame.loc[period, series])
        observed = float(newer[which].loc[period, series])
        frames[which].loc[period, series] = observed
        value, filled = step()
        impact, current = value - current, value
        news = observed - expected
        rows.append({"period": str(period), "series": series, "observed": observed, "expected": expected, "news": news,
                     "weight": impact / news if np.isfinite(news) and news != 0 else np.nan, "impact": impact,
                     "release": release, "released": str(day.date()) if pd.notna(day) else ""})
    # what the steps do not explain (series the model reads only through others, none in a well-formed model): the
    # start's gap to the nowcast before, and the end's to the nowcast after; zero but for rounding
    gap = (start_value - value_before) + (value_after - current)
    how = "the release calendar's days" if calendar is not None else "each series' publication lag"
    return {"before": float(value_before), "after": float(value_after), "details": pd.DataFrame(rows, columns=FIGURE_COLUMNS),
            "revision_details": pd.DataFrame(revision_rows, columns=REVISION_COLUMNS), "revisions": float(revisions_total),
            "unexplained": float(gap), "order": ORDER_TEXT.format(how=how)}


def news_result(variable: str, period: str, found: Mapping[str, Any], provenance: Any, model: str, before: tuple[Dataset, Dataset],
                after: tuple[Dataset, Dataset]) -> Any:
    """A ``News`` from ``figure_news``: the impacts and revisions reconciled with the change (or reported unavailable),
    with the model's provenance, the comparison under its method and the newer data's cut-off as its own."""
    from dataclasses import replace

    from .nowcast import News, _reconciled, data_request

    details, revisions, note = _reconciled(found["details"], found["revisions"], found["before"], found["after"], f"{variable} {period}")
    revision_details = found["revision_details"]
    if note:
        revision_details = revision_details.assign(impact=np.nan)
    from ._capture import derived_provenance

    prov = None
    if provenance is not None:
        prov = derived_provenance(provenance, news={"type": f"news by figure ({model}; parameters held fixed)", "variable": variable,
                                                    "period": period, "order": found["order"], "figures": len(found["details"]),
                                                    "revised series": len(found["revision_details"]),
                                                    "previous data": {"asked for": data_request(before[1], before[0])}})
        prov = replace(prov, vintage_request=data_request(after[1], after[0]) or prov.vintage_request)
    return News(variable, period, found["before"], found["after"], details.reset_index(drop=True), revisions, prov, note,
                revision_details.reset_index(drop=True), found["order"])
