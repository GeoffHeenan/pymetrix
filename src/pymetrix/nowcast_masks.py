"""Periods left out of a nowcasting model's estimation: chosen periods (the pandemic) and outliers.

    DynamicFactor(monthly=[...], quarterly=["gy"], mask={"2020-03": "2021-06"})       # those months set to missing
    DynamicFactor(..., mask=["2020-04", "2020-05"])                                  # a list of periods
    DynamicFactor(..., mask={"gip": {"2020-03": "2020-12"}, "pmi": ["2020-04"]})     # per series
    DynamicFactor(..., outliers=10)                       # values more than 10 IQRs from the median set to missing
    Bridge("gy ~ gr + pmi", mask={"2020Q1": "2021Q2"})    # those quarters left out of the estimation sample

A factor model's masked values are set to missing before estimation, so the Kalman filter and EM treat them as not
observed (the New York Fed's and the ECB's practice since 2020; Banbura and Modugno 2014 for the missing-data EM).
Outliers are values of the series as the model uses them (after transformation) whose distance from the series'
median is more than ``outliers`` times its interquartile range (``outlier_method="iqr"``) or its median absolute
deviation (``"mad"``, scaled by 1.4826 to match a normal standard deviation). A bridge equation or MIDAS keeps the
masked periods' values (as lags) but leaves those low-frequency periods out of the estimation sample.

A mask is a dict {first: last} of ranges (any frequency: "2020-03", "2020Q2", "2020"), a list of periods, one
period, or a dict from series to any of these. An observation is masked when its period overlaps a masked range, so a
quarter is masked when any of its months is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .errors import SpecificationError

__all__ = ["ALL", "mask_ranges", "masked_rows", "normalise_mask", "outlier_rows"]

ALL = "*"  # the key of ranges that apply to every series
OUTLIER_METHODS = ("iqr", "mad")


def _period(text: Any) -> pd.Period:
    if isinstance(text, pd.Period):
        return text
    try:
        return pd.Period(str(text).strip())
    except (ValueError, TypeError):
        raise SpecificationError(f"{text!r} is not a period (e.g. 2020-03, 2020Q2 or 2020)") from None


def _ranges(value: Any) -> list[list[str]]:
    """[[first, last], ...] as text, from a dict of ranges, a list of periods or one period."""
    if isinstance(value, Mapping):
        out = [[str(k), str(v)] for k, v in value.items()]
    elif isinstance(value, (str, pd.Period)):
        out = [[str(value), str(value)]]
    elif isinstance(value, Sequence):
        out = [[str(v), str(v)] for v in value]
    else:
        raise SpecificationError(f"a mask is a dict of ranges {{first: last}}, a list of periods or a period, not {value!r}")
    for first, last in out:
        if _period(first).start_time > _period(last).end_time:
            raise SpecificationError(f"a masked range runs from the earlier to the later: {first} to {last}")
    return out


def normalise_mask(mask: Any, series: Sequence[str] = ()) -> Any:
    """The mask as given, checked, with text periods and lists (so it is saved and compared as written): a dict of
    ranges, a list of periods, or a dict from series to either. None stays None."""
    if mask is None or (not isinstance(mask, (str, pd.Period)) and len(mask) == 0):
        return None
    names = set(series)
    if isinstance(mask, Mapping) and mask and all(str(k) in names or str(k) == ALL for k in mask):
        out = {}
        for name, value in mask.items():
            _ranges(value)
            out[str(name)] = ({str(k): str(v) for k, v in value.items()} if isinstance(value, Mapping)
                              else [str(value)] if isinstance(value, (str, pd.Period)) else [str(v) for v in value])
        return out
    if isinstance(mask, Mapping):
        unknown = [str(k) for k in mask if not _is_period(k)]
        if unknown:
            raise SpecificationError(f"the mask names {', '.join(unknown)}: neither periods nor the model's series ({', '.join(series)})")
        _ranges(mask)
        return {str(k): str(v) for k, v in mask.items()}
    _ranges(mask)
    return [str(mask)] if isinstance(mask, (str, pd.Period)) else [str(v) for v in mask]


def _is_period(text: Any) -> bool:
    try:
        _period(text)
    except SpecificationError:
        return False
    return True


def mask_ranges(mask: Any, series: Sequence[str] = ()) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """{series or ALL: [(start, end), ...]} as timestamps: each range from its first period's start to its last's end."""
    mask = normalise_mask(mask, series)
    if mask is None:
        return {}
    names = set(series)
    per = mask if isinstance(mask, Mapping) and all(k in names or k == ALL for k in mask) else {ALL: mask}
    return {name: [(_period(a).start_time, _period(b).end_time) for a, b in _ranges(value)] for name, value in per.items()}


def masked_rows(index: pd.PeriodIndex, ranges: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]], name: str | None = None) -> np.ndarray:
    """True for the periods of ``index`` that overlap a range for ``name`` (or for every series)."""
    index = pd.PeriodIndex(index)
    starts, ends = index.start_time, index.end_time
    out = np.zeros(len(index), dtype=bool)
    for key in (ALL, name):
        for a, b in ranges.get(key, []) if key is not None else []:
            out |= np.asarray((starts <= b) & (ends >= a))
    return out


def outlier_rows(values: pd.Series, k: float, method: str = "iqr") -> np.ndarray:
    """True for the values more than ``k`` IQRs (or scaled MADs) from the median of the series' observed values."""
    x = values.astype(float).to_numpy()
    finite = x[np.isfinite(x)]
    if len(finite) < 4:
        return np.zeros(len(x), dtype=bool)
    med = float(np.median(finite))
    if method == "iqr":
        q1, q3 = np.percentile(finite, [25, 75])
        scale = float(q3 - q1)
    elif method == "mad":
        scale = 1.4826 * float(np.median(np.abs(finite - med)))
    else:
        raise SpecificationError(f"outlier_method is one of {', '.join(OUTLIER_METHODS)}, not {method!r}")
    if not scale > 0:
        return np.zeros(len(x), dtype=bool)
    with np.errstate(invalid="ignore"):
        return np.isfinite(x) & (np.abs(x - med) > float(k) * scale)


def check_outliers(k: Any, method: str) -> None:
    if k is not None and (isinstance(k, bool) or not isinstance(k, (int, float, np.integer, np.floating)) or not k > 0):
        raise SpecificationError(f"outliers is a number of IQRs (or MADs) from the median, e.g. 10, or None; not {k!r}")
    if method not in OUTLIER_METHODS:
        raise SpecificationError(f"outlier_method is one of {', '.join(OUTLIER_METHODS)}, not {method!r}")


def apply_masks(frame: pd.DataFrame, ranges: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]], k: Any, method: str,
                rows: list[dict[str, Any]]) -> pd.DataFrame:
    """``frame`` with masked periods, then outliers among the rest, set to missing; each value removed added to ``rows``
    (series, period, value, reason)."""
    frame = frame.copy()
    for name in frame.columns:
        values = frame[name]
        hit = masked_rows(frame.index, ranges, str(name)) & values.notna().to_numpy()
        for p in frame.index[hit]:
            rows.append({"series": str(name), "period": str(p), "value": float(values[p]), "reason": "mask"})
        frame.loc[hit, name] = np.nan
        if k is not None:
            far = outlier_rows(frame[name], float(k), method)
            for p in frame.index[far]:
                rows.append({"series": str(name), "period": str(p), "value": float(frame.loc[p, name]),
                             "reason": f"outlier ({method.upper()} > {float(k):g})"})
            frame.loc[far, name] = np.nan
    return frame


MASKED_COLUMNS = ["series", "period", "value", "reason"]


def masked_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=MASKED_COLUMNS)


def describe(masked: pd.DataFrame | None, mask: Any = None) -> str:
    """One line for a summary: how many values were masked, by reason and series."""
    if masked is None or masked.empty:
        return "Masked: none" + (f" (mask {describe_mask(mask)} has no observations)" if mask is not None else "")
    parts = []
    for reason, g in masked.groupby("reason", sort=False):
        counts = g.groupby("series", sort=False).size()
        parts.append(f"{reason} {len(g)} ({', '.join(f'{s} {n}' for s, n in counts.items())})")
    head = f"Masked (set to missing for estimation): {len(masked)} value(s); " + "; ".join(parts)
    return head + (f"; mask {describe_mask(mask)}" if mask is not None else "")


def describe_mask(mask: Any) -> str:
    if mask is None:
        return "none"
    if isinstance(mask, Mapping):
        items = []
        for k, v in mask.items():
            if isinstance(v, (Mapping, list)):
                items.append(f"{k}: {describe_mask(v)}")
            else:
                items.append(f"{k} to {v}" if k != v else str(k))
        return ", ".join(items)
    return ", ".join(map(str, mask))
