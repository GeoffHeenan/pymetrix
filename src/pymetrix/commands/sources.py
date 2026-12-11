"""Where a result came from, as the session recorded it: the dataset a model was estimated on, or a forecast made from.

The dialogs that carry a result into the next step (a fit into Forecast, a forecast into Make forecast round) start on
that dataset, rather than on whatever dataset is called ``data``, and say so: "Estimated on: release". A dataset chosen
instead is said beside the field and in the result ("Forecast uses data; model estimated on release").
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .session import Session

# how a forecast made from other data than its model's says so: beside the dialog's Data field, and in the result
# (metadata.result_cautions: the window's banner, its first table's notes, Problems)
DATA_MISMATCH = "Forecast uses {data}; model estimated on {source}"


def data_mismatch(data: str, source: str, what: str = "Forecast") -> str:
    """"Forecast uses data; model estimated on release" (``what``: "Backtest" for a backtest's)."""
    return DATA_MISMATCH.format(data=data, source=source).replace("Forecast", what, 1)


def _is_data(obj: Any) -> bool:
    """A dataset that is data, not a forecast held as data (a ``Forecast``, or data with forecast intervals)."""
    from ..data import Dataset

    if not isinstance(obj, Dataset) or type(obj).__name__ == "Forecast":
        return False
    columns = [str(c) for c in getattr(getattr(obj, "frame", None), "columns", [])]
    return not (any(c.endswith("_lower") for c in columns) and any(c.endswith("_upper") for c in columns))


def made_from(session: Session, name: str) -> str | None:
    """The dataset in the session that the step which made ``name`` read: its ``data`` field when that names a
    dataset, else the one dataset it read. None when the step is not in the history (an object placed directly, an
    imported forecast, a model solution), when it read several datasets, or when that dataset is gone."""
    if name not in session.objects:
        return None
    record = session.producer(name)
    if record is None:
        return None
    data = getattr(record.command, "data", None)
    if isinstance(data, str) and data and data != name and _is_data(session.objects.get(data)):
        return data
    read = [n for n in record.reads if n != name and n not in record.writes and _is_data(session.objects.get(n))]
    return read[0] if len(read) == 1 else None


def datasets_with(session: Session, series: Any) -> list[str]:
    """The datasets in the session that hold every one of ``series`` (all datasets when ``series`` is None: not
    known), forecasts held as data left out."""
    wanted = set(series) if series is not None else None
    return [n for n, o in session.objects.items()
            if _is_data(o) and (wanted is None or wanted <= set(getattr(o, "names", ()) or ()))]
