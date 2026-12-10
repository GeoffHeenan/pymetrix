"""Measures on irregular dates as regular series (docs/design/text-plugin.md, section 6).

Documents arrive on irregular dates: eight statements a year, speeches whenever they are given, several on one day.
``Dataset.to_freq`` sets a period missing when any sub-period is missing, which for documents is almost always, so
``to_series`` is the plugin's own aggregation: the documents in each period averaged (or summed, or the last taken),
with a count ``n_docs`` beside the measures so that empty periods show.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.extension import api

from .corpus import PLUGIN_LABEL

FREQUENCIES = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year", "A": "year"}
HOW = ("mean", "sum", "last", "first", "max", "min", "median")


def _frame(measures: Any) -> tuple[pd.DataFrame, tuple[str, ...], dict[str, str], bool]:
    """(frame with a date column, the measures, their descriptions, confidential) from a result or a dataset."""
    from pymetrix import Dataset
    from pymetrix.errors import SpecificationError

    from .results import TextMeasures

    if isinstance(measures, TextMeasures):
        return (measures.frame, measures.measures, dict(measures.descriptions),
                bool(getattr(measures.provenance, "confidential", False)))
    if isinstance(measures, Dataset):
        t = measures.time_axis
        if t is None:
            raise SpecificationError("the dataset has no dates")
        frame = measures.frame.reset_index()
        when = frame[t.name]
        frame["date"] = [p.to_timestamp().date() if isinstance(p, pd.Period) else pd.Timestamp(p).date() for p in when]
        names = tuple(c for c in measures.names if c not in ("words", "n_docs"))
        return frame, names, {}, bool(measures.meta.confidential)
    raise SpecificationError(f"to_series takes the plugin's measures (tone, complexity, similarity) or a dataset of "
                             f"documents, not {type(measures).__name__}")


@api("text:to_series")
def to_series(measures: Any, freq: str = "M", how: str = "mean", weights: str = "", fill: str = "none",
              onto: Any = None, columns: Sequence[str] = (), prefix: str = "", name: str = "") -> Any:
    """Measures by document as a ``Dataset`` of ``freq`` (``"D"``, ``"W"``, ``"M"``, ``"Q"`` or ``"Y"``): in each
    period, the documents' ``how`` (``"mean"``, ``"sum"``, ``"last"``, ``"first"``, ``"max"``, ``"min"``,
    ``"median"``), with ``weights="words"`` a mean weighted by the documents' words; ``n_docs`` counts the documents
    in each period. ``"last"`` and ``"first"`` take the last or first document with a value, in date order (on one
    day, in the corpus's order). Periods with none are missing, or, with ``fill="carry"``, hold the last value (a
    statement's tone in force until the next, also into the first periods of ``onto``). ``columns`` chooses the
    measures (default: all); ``prefix`` goes before their names. ``onto``: a dataset of the same frequency to add the
    series to (on its periods, its anchor or fiscal year kept), rather than a new one."""
    from pymetrix import Dataset
    from pymetrix.errors import SpecificationError
    from pymetrix.metadata import Variable

    freq = freq.upper()
    if freq not in FREQUENCIES:
        raise SpecificationError(f"freq is one of {', '.join(k for k in FREQUENCIES if k != 'A')}, not {freq!r}")
    freq = "Y" if freq == "A" else freq
    if how not in HOW:
        raise SpecificationError(f"how is one of {', '.join(HOW)}, not {how!r}")
    if weights not in ("", "words"):
        raise SpecificationError(f"weights is '' (none) or 'words', not {weights!r}")
    if fill not in ("none", "carry"):
        raise SpecificationError(f"fill is 'none' or 'carry', not {fill!r}")
    frame, names, descriptions, confidential = _frame(measures)
    cols = tuple(columns) or names
    unknown = [c for c in cols if c not in frame.columns]
    if unknown:
        raise SpecificationError(f"no measure {', '.join(map(repr, unknown))}; there are {', '.join(names)}")
    if frame["date"].isna().any():
        raise SpecificationError("some documents are undated: they cannot be put on a time axis")
    if weights == "words" and "words" not in frame.columns:
        raise SpecificationError("weights='words' needs the documents' words")
    target = None
    if onto is not None:  # the periods of the dataset added to, on its own frequency (a weekly anchor, a fiscal year)
        t = onto.time_axis
        if t is None or str(t.freq)[:1].upper() != freq[:1] and not (freq == "Y" and str(t.freq)[:1].upper() in ("A", "Y")):
            raise SpecificationError(f"onto is a dataset of frequency {freq}")
        index = onto.frame.index.get_level_values(t.name) if isinstance(onto.frame.index, pd.MultiIndex) else onto.frame.index
        target = pd.PeriodIndex(sorted(set(index))) if isinstance(index, pd.PeriodIndex) else \
            pd.PeriodIndex(sorted({pd.Period(v, freq=str(t.freq)) for v in index}))
    data = frame[list(cols)].apply(pd.to_numeric, errors="coerce").astype(float)
    pfreq = target.freqstr if target is not None else freq
    periods = pd.PeriodIndex([pd.Period(str(d), freq=pfreq) for d in frame["date"]])
    data.index = periods
    order = np.argsort(np.asarray([pd.Timestamp(str(d)).value for d in frame["date"]]), kind="stable")
    data = data.iloc[order]
    grouped = data.groupby(level=0, sort=True)
    if weights == "words" and how == "mean":
        w = pd.Series(np.asarray(frame["words"], dtype=float)[order], index=data.index)
        out = pd.DataFrame({c: (data[c] * w).groupby(level=0).sum(min_count=1) / w.where(data[c].notna()).groupby(level=0).sum()
                            for c in cols})
    elif weights == "words":
        raise SpecificationError("weights='words' goes with how='mean'")
    else:
        out = getattr(grouped, how)()
    n_docs = data.groupby(level=0).size().astype(float)
    span = pd.period_range(data.index.min(), data.index.max(), freq=pfreq)
    full = span if target is None else target
    if fill == "carry":  # over every period from the first document on, so that a value carries into onto's first
        span = pd.period_range(span[0], max(span[-1], full[-1]), freq=pfreq)
        out = out.reindex(span).ffill()
    out = out.reindex(full)
    n_docs = n_docs.reindex(full).fillna(0.0)
    out.columns = [f"{prefix}{c}" for c in out.columns]
    count = f"{prefix}n_docs"
    word = FREQUENCIES[freq]
    how_text = f"{'mean weighted by words' if weights else how} of the documents in each {word}"
    labels = {f"{prefix}{c}": f"{descriptions.get(c, c)}; {how_text}" + ("; carried to the next" if fill == "carry" else "")
              for c in cols}
    labels[count] = f"documents in each {word}"
    if onto is not None:
        result = onto
        for c in [*out.columns, count]:
            values = out[c] if c != count else n_docs
            result = result.add_series(c, values, source=PLUGIN_LABEL, label=labels[c])
        return result.mark_confidential() if confidential else result
    out[count] = n_docs
    out.index.name = "time"
    variables = {c: Variable(c, description=labels[c], source=PLUGIN_LABEL) for c in out.columns}
    result = Dataset.from_frame(out, variables=variables)
    return result.mark_confidential() if confidential else result
