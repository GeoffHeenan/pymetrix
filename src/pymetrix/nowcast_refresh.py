"""A headless nowcast refresh: read the latest data, run the nowcast models, and add the day's nowcast, band and news
to a store. Meant for cron or a scheduled CI job.

    nowcast_refresh("nowcast.toml", store="nowcasts.csv", report="nowcast.md")
    pymetrix-nowcast refresh nowcast.toml --store nowcasts.csv --report nowcast.md      # the same, from a shell

The specification (a TOML or JSON file, or a dict) names the data, how to transform them and the model::

    variable = "gy"                       # the quarterly series to nowcast
    level = 0.9                           # the band's probability
    calendar = "releases.csv"             # optional: a release calendar (ReleaseCalendar.from_table)

    [quarterly]
    source = "fred://GDPC1"               # any Dataset.read address or file; example = "sample_macro" for an example
    derive = { gy = "400*dlog(gdpc1)" }
    release_lags = { gdpc1 = 30 }

    [monthly]
    source = "fred://INDPRO,PAYEMS"
    derive = { gip = "1200*dlog(indpro)", gemp = "1200*dlog(payems)" }
    release_lags = { indpro = 16, payems = 5 }
    tcodes = { }                          # optional: FRED-MD transformation codes (apply_tcodes), before derive

    [model]                               # or [[models]], each with a name
    type = "DynamicFactor"                # DynamicFactor, Bridge or MIDAS, with their settings
    monthly = ["gip", "gemp"]
    quarterly = ["gy"]
    mask = { "2020-03" = "2021-06" }

Each run reads the data, keeps what was known on ``day`` (today by default: ``as_of``, with the calendar if given),
estimates each model, and appends a row per model and quarter to ``store`` (CSV, or Parquet when the name ends
.parquet): the nowcast, its standard error and band, the change since the store's previous nowcast of that quarter,
and that change split into the news of the figures published since (by series or by release: a factor model's from
its Kalman filter, a bridge equation's or MIDAS model's by adding the figures one at a time in the order they were
published, each with today's parameters), revisions, and the rest (re-estimation). The news itself goes, figure by
figure, to the file beside the store named ``<store>_news.csv``. ``report`` writes a short Markdown report.

The store is the record: re-running on the same day replaces that day's rows, so a failed job can simply run again.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import PyMetrixError, SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["NowcastRefresh", "NowcastRefreshError", "main", "nowcast_refresh"]

STORE_COLUMNS = ["run", "day", "model", "variable", "quarter", "nowcast", "se", "lower", "upper", "level", "previous", "previous day",
                 "change", "news", "revisions", "other"]
NEWS_COLUMNS = ["run", "day", "model", "variable", "quarter", "period", "series", "release", "observed", "expected", "news", "weight",
                "impact"]


class NowcastRefreshError(PyMetrixError, ValueError):
    """A refresh that cannot run as specified (an unreadable specification, a model of an unknown type)."""


# -- the specification ------------------------------------------------------------------------------------------------


def _load_spec(spec: Any) -> tuple[dict[str, Any], Path]:
    if isinstance(spec, Mapping):
        return dict(spec), Path.cwd()
    path = Path(spec).expanduser()
    if not path.exists():
        raise NowcastRefreshError(f"no nowcast specification at {path}")
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json":
            loaded = json.loads(text)
        else:
            import tomllib

            loaded = tomllib.loads(text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise NowcastRefreshError(f"{path} is not a valid {'JSON' if path.suffix.lower() == '.json' else 'TOML'} file: {exc}") from None
    return loaded, path.parent


def _resolve(where: Path, value: str) -> str:
    """A file named relative to the specification's folder; an address (``fred://``) as it is."""
    if "://" in value:
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else where / path)


def _read(part: Mapping[str, Any], where: Path, what: str) -> Dataset:
    from .data import Dataset

    if "example" in part:
        data = Dataset.example(str(part["example"]))
    elif "source" in part:
        sources = part["source"] if isinstance(part["source"], (list, tuple)) else [part["source"]]
        parts = [Dataset.read(_resolve(where, str(s))) for s in sources]
        data = parts[0]
        for more in parts[1:]:
            frame = pd.concat([data.frame, more.frame], axis=1)
            data = Dataset.from_frame(frame, variables={**data.variables, **more.variables})
    else:
        raise NowcastRefreshError(f"the {what} data need a source (a Dataset.read address or file) or an example")
    lags = dict(part.get("release_lags") or {})
    if lags:
        unknown = [n for n in lags if n not in data.names]
        if unknown:
            raise NowcastRefreshError(f"release_lags name {', '.join(unknown)}, not in the {what} data ({', '.join(data.names)})")
        variables = {n: replace(v, release_lag=int(lags[n])) if n in lags else v for n, v in data.variables.items()}
        data = Dataset(data.frame, data.axes, variables, data.flags, data.meta)
    if part.get("tcodes"):
        from .tcodes import apply_tcodes

        data = apply_tcodes(data, dict(part["tcodes"]))
    if part.get("derive"):
        data = data.derive(**{str(k): str(v) for k, v in dict(part["derive"]).items()})
    return data


_TYPES = ("DynamicFactor", "Bridge", "MIDAS")


def _model(settings: Mapping[str, Any]) -> tuple[str, Any]:
    from .midas import MIDAS
    from .nowcast import Bridge, DynamicFactor

    settings = dict(settings)
    kind = str(settings.pop("type", "DynamicFactor"))
    name = str(settings.pop("name", kind))
    cls = {"DynamicFactor": DynamicFactor, "Bridge": Bridge, "MIDAS": MIDAS}.get(kind)
    if cls is None:
        raise NowcastRefreshError(f"a model's type is one of {', '.join(_TYPES)}, not {kind!r}")
    try:
        return name, cls(**settings)
    except TypeError as exc:
        raise NowcastRefreshError(f"{name}: {exc}") from None


# -- the store --------------------------------------------------------------------------------------------------------


def _news_path(store: Path) -> Path:
    return store.with_name(f"{store.stem}_news{'.parquet' if store.suffix.lower() == '.parquet' else '.csv'}")


def _read_store(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(columns))
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path, dtype={"quarter": str, "day": str, "period": str})
    return frame


def _write_store(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, index=False)
    tmp.replace(path)  # never a half-written store


# -- one model --------------------------------------------------------------------------------------------------------


def _density(fitted: Any, low: Dataset, high: Dataset, variable: str, level: float) -> Any:
    from .nowcast import FittedDynamicFactor

    if isinstance(fitted, FittedDynamicFactor):
        return fitted.nowcast_density(variable, coverage=level)
    return fitted.nowcast_density(low, high, coverage=level)


def _news_since(fitted: Any, low: Dataset, high: Dataset, since: pd.Timestamp, variable: str, quarter: str, known: Any,
                calendar: Any) -> tuple[pd.DataFrame, float, float] | None:
    """The news between the data as known on ``since`` and now, with today's parameters: the figures' rows, their total
    impact, and the impact of revisions. A factor model's from its Kalman filter; a bridge equation's or MIDAS model's
    by adding the figures one at a time in the order they were published (``FittedBridge.news``). None for others."""
    from .midas import FittedMIDAS
    from .nowcast import FittedBridge, FittedDynamicFactor

    lo_then, hi_then = known(low, since), known(high, since)
    if isinstance(fitted, FittedDynamicFactor):
        then = fitted.update(lo_then, hi_then)
        now = fitted.update(low, high)
        news = now.news(then, variable, quarter)
        rows = news.details.copy()
        release = calendar.for_data(high).for_data(low) if calendar is not None else None
        rows["release"] = [release.release_of(s) if release is not None else s for s in rows["series"]]
    elif isinstance(fitted, (FittedBridge, FittedMIDAS)):
        try:
            news = fitted.news(low, high, lo_then, hi_then, period=quarter, calendar=calendar)
        except SpecificationError:  # a quarter already published (MIDAS gives its fitted value too): nothing to explain
            return None
        rows = news.details.copy()
    else:
        return None
    impact = float(rows["impact"].sum()) if news.available else np.nan  # missing when the breakdown is unavailable
    return rows, impact, float(news.revisions) if news.available else np.nan


@dataclass(frozen=True, eq=False)
class NowcastRefresh:
    """One refresh: ``rows`` (the day's nowcasts, as added to the store), ``news`` (the figures behind the change since
    the previous refresh), ``history`` (the store after the refresh), and where the store and report are."""

    day: str
    rows: pd.DataFrame
    news: pd.DataFrame
    history: pd.DataFrame
    store: str
    report: str = ""
    provenance: Any = None

    def summary(self) -> Table:
        frame = self.rows.set_index("model")[["variable", "quarter", "nowcast", "se", "lower", "upper", "previous", "change", "news",
                                              "revisions", "other"]]
        notes = [f"Nowcasts on {self.day}, added to {self.store}" + (f"; report {self.report}" if self.report else ""),
                 "change: since the store's previous nowcast of the quarter = news + revisions + other (re-estimation)"]
        return Table.from_frame(frame, title=f"Nowcast refresh: {self.day}", notes=notes)

    def news_table(self) -> Table:
        frame = self.news.drop(columns=["run"], errors="ignore")
        return Table.from_frame(frame.set_index("series") if len(frame) else frame, title="News since the previous refresh")

    def plot(self) -> Any:
        """Each model's nowcasts of the latest quarter in the store, refresh by refresh."""
        from .figures import Figure, Line, Panel

        layers = []
        for (model, quarter), g in self.history.groupby(["model", "quarter"], sort=False):
            if str(quarter) not in set(self.rows["quarter"].astype(str)):
                continue
            days = pd.PeriodIndex(pd.to_datetime(g["day"]), freq="D")
            layers.append(Line(pd.Series(g["nowcast"].to_numpy(float), index=days), f"{model} {quarter}", step=True))
        return Figure((Panel(tuple(layers), ylabel=str(self.rows["variable"].iloc[0]) if len(self.rows) else ""),),
                      title="Nowcasts by refresh")

    def __repr__(self) -> str:
        return f"<NowcastRefresh {self.day}: {len(self.rows)} nowcast(s), {len(self.news)} new figure(s)>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _report(path: Path, result: NowcastRefresh) -> None:
    lines = [f"# Nowcast, {result.day}", ""]
    lines += ["| model | variable | quarter | nowcast | band | change | news | revisions | other |", "|---|---|---|---|---|---|---|---|---|"]
    for r in result.rows.itertuples(index=False):
        band = f"{r.lower:.2f} to {r.upper:.2f} ({100 * r.level:g}%)"
        change = "" if pd.isna(r.change) else f"{r.change:+.2f}"
        parts = ["" if pd.isna(v) else f"{v:+.2f}" for v in (r.news, r.revisions, r.other)]
        lines.append(f"| {r.model} | {r.variable} | {r.quarter} | {r.nowcast:.2f} | {band} | {change} | {' | '.join(parts)} |")
    if len(result.news):
        lines += ["", "## News since the previous refresh", "", "| model | release | series | period | observed | expected | impact |",
                  "|---|---|---|---|---|---|---|"]
        for r in result.news.itertuples(index=False):
            lines.append(f"| {r.model} | {r.release} | {r.series} | {r.period} | {r.observed:.3g} | {r.expected:.3g} | {r.impact:+.3f} |")
    lines += ["", "## The record", "", "| day | model | quarter | nowcast | se |", "|---|---|---|---|---|"]
    for r in result.history.tail(20).itertuples(index=False):
        lines.append(f"| {r.day} | {r.model} | {r.quarter} | {float(r.nowcast):.2f} | {float(r.se):.2f} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@api("pymetrix:nowcast_refresh")
def nowcast_refresh(spec: Any, store: Any, day: Any = None, report: Any = None) -> NowcastRefresh:
    """Read the data the specification ``spec`` names (a TOML or JSON file, or a dict), keep what was known on ``day``
    (default today), estimate each model, and append each quarter's nowcast, band and news to ``store`` (CSV or
    Parquet); ``report``: a Markdown file to write. See the module's documentation for the specification."""
    from ._version import __version__
    from .metadata import Provenance
    from .nowcast_backtest import _Known
    from .release_calendar import ReleaseCalendar

    settings, where = _load_spec(spec)
    variable = str(settings.get("variable") or "")
    if not variable:
        raise NowcastRefreshError("the specification names no variable (the quarterly series to nowcast)")
    level = float(settings.get("level", 0.9))
    when = pd.Timestamp(str(day) if day is not None else datetime.now().date().isoformat()).normalize()
    low = _read(settings.get("quarterly") or {}, where, "quarterly")
    high = _read(settings.get("monthly") or {}, where, "monthly")
    if variable not in low.names:
        raise NowcastRefreshError(f"no series {variable!r} in the quarterly data ({', '.join(low.names)})")
    calendar = ReleaseCalendar.from_table(_resolve(where, str(settings["calendar"]))) if settings.get("calendar") else None
    at = _Known(None, calendar)  # series made from others are dated by the figures they use (release_days)
    known = lambda data, d: at(data, data, d)[0]  # noqa: E731 - one dataset as known on a day
    lo, hi = known(low, when), known(high, when)
    models = settings.get("models") or ([settings["model"]] if settings.get("model") else [])
    if not models:
        raise NowcastRefreshError("the specification has no model: a [model] table or [[models]]")
    store_path = Path(store).expanduser()
    history = _read_store(store_path, STORE_COLUMNS)
    news_history = _read_store(_news_path(store_path), NEWS_COLUMNS)
    run = datetime.now().isoformat(timespec="seconds")
    today = str(when.date())
    rows, news_rows = [], []
    for entry in models:
        name, spec_ = _model(entry)
        fitted = spec_.fit(lo, hi)
        density = _density(fitted, lo, hi, variable, level)
        frame = density.to_frame()
        for quarter, r in frame.iterrows():
            q = str(quarter)
            before = history[(history["model"] == name) & (history["quarter"].astype(str) == q) & (history["day"].astype(str) < today)] \
                if len(history) else history
            previous = float(before["nowcast"].iloc[-1]) if len(before) else np.nan
            previous_day = str(before["day"].iloc[-1]) if len(before) else ""
            news = revisions = other = np.nan
            if previous_day:
                found = _news_since(fitted, lo, hi, pd.Timestamp(previous_day), variable, q, known, calendar)
                if found is not None:
                    details, news, revisions = found
                    other = float(r["forecast"]) - previous - news - revisions
                    for d in details.itertuples(index=False):
                        news_rows.append({"run": run, "day": today, "model": name, "variable": variable, "quarter": q, "period": d.period,
                                          "series": d.series, "release": d.release, "observed": d.observed, "expected": d.expected,
                                          "news": d.news, "weight": d.weight, "impact": d.impact})
                else:
                    other = float(r["forecast"]) - previous  # a model without news: new data and re-estimation together
            rows.append({"run": run, "day": today, "model": name, "variable": variable, "quarter": q, "nowcast": float(r["forecast"]),
                         "se": float(r["se"]), "lower": float(r["lower"]), "upper": float(r["upper"]), "level": level,
                         "previous": previous, "previous day": previous_day,
                         "change": float(r["forecast"]) - previous if previous_day else np.nan,
                         "news": news, "revisions": revisions, "other": other})
    new = pd.DataFrame(rows, columns=STORE_COLUMNS)
    new_news = pd.DataFrame(news_rows, columns=NEWS_COLUMNS)
    names = set(new["model"])
    keep = history[~((history["day"].astype(str) == today) & history["model"].isin(names))] if len(history) else history
    history = pd.concat([keep, new], ignore_index=True) if len(keep) else new.copy()
    history = history.sort_values(["day", "model", "quarter"], kind="stable").reset_index(drop=True)
    _write_store(history, store_path)
    keep_news = news_history[~((news_history["day"].astype(str) == today) & news_history["model"].isin(names))] if len(news_history) else news_history
    all_news = pd.concat([keep_news, new_news], ignore_index=True) if len(keep_news) else new_news.copy()
    _write_store(all_news, _news_path(store_path))
    prov = Provenance(
        data_vintages={n: d.variables[n].vintage for d in (low, high) for n in d.names if n in d.variables},
        spec={"specification": str(spec) if not isinstance(spec, Mapping) else "a dict", "variable": variable, "day": today,
              "models": [str(m.get("name", m.get("type", "DynamicFactor"))) for m in models], "store": str(store_path),
              **({"release calendar": str(settings["calendar"])} if settings.get("calendar") else {})},
        method={"type": "nowcast refresh: data as known on the day, each model re-estimated"},
        sample=(today, today), nobs=len(new), dropped=0, package_version=__version__)
    result = NowcastRefresh(today, new, new_news, history, str(store_path), str(report) if report else "", prov)
    if report:
        _report(Path(report).expanduser(), result)
    return result


# -- the command line -------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """``pymetrix-nowcast refresh SPEC --store FILE [--report FILE] [--day YYYY-MM-DD]``: exit 0 when the refresh ran,
    1 when a model failed, 2 when the specification cannot be read."""
    parser = argparse.ArgumentParser(prog="pymetrix-nowcast", description="Refresh nowcasts from the latest data (for cron or CI).")
    sub = parser.add_subparsers(dest="command", required=True)
    refresh = sub.add_parser("refresh", help="read the data, run the models, add the day's nowcasts to the store")
    refresh.add_argument("spec", help="the nowcast specification (TOML or JSON)")
    refresh.add_argument("--store", required=True, help="the store of nowcasts (CSV, or .parquet)")
    refresh.add_argument("--report", default=None, help="a Markdown report to write")
    refresh.add_argument("--day", default=None, help="the day of the nowcast (default today): the data as known then")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = nowcast_refresh(args.spec, args.store, args.day, args.report)
    except (NowcastRefreshError, SpecificationError) as exc:
        print(f"pymetrix-nowcast: {exc}", file=sys.stderr)
        return 2
    except (PyMetrixError, ValueError, ConnectionError) as exc:
        print(f"pymetrix-nowcast: the refresh failed: {exc}", file=sys.stderr)
        return 1
    for r in result.rows.to_dict("records"):
        change = "" if pd.isna(r["change"]) else f", change {r['change']:+.3f} since {r['previous day']}"
        print(f"{result.day} {r['model']} {r['variable']} {r['quarter']}: {r['nowcast']:.3f} ({r['lower']:.3f} to {r['upper']:.3f}){change}")
    print(f"stored in {result.store}" + (f"; report {result.report}" if result.report else ""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
