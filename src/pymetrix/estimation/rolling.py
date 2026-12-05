"""Rolling (moving-window) and recursive (expanding-window) estimation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._lineage import records_forecast
from .._api import api
from .._calendar import periods_spanned, window_bounds, window_ends
from ..errors import SpecificationError
from ..output import Figure, Table

if TYPE_CHECKING:
    from ..data import Dataset
    from .equation import Equation
    from .fitted import FittedEquation


@dataclass(frozen=True, eq=False)
class RollingFit:
    """One fit per window, keyed by the window's last period."""

    equation: Equation
    method: Any
    window: int | None  # None: expanding (recursive) window
    fits: Mapping[pd.Period, FittedEquation]
    failed: Mapping[pd.Period, str]

    def _frame(self, values: Any) -> pd.DataFrame:
        ends = list(self.fits)
        rows = [values(f) for f in self.fits.values()]
        return pd.DataFrame(rows, index=pd.PeriodIndex(ends, name="end"))

    def _dataset(self, frame: pd.DataFrame) -> Dataset:
        from ..data import Dataset

        return Dataset.from_frame(frame)

    @property
    def params(self) -> Dataset:
        return self._dataset(self._frame(lambda f: f.params.as_dict()))

    @property
    def se(self) -> Dataset:
        return self._dataset(self._frame(lambda f: dict(zip(f.params.names, f.params.se))))

    @property
    def stats(self) -> Dataset:
        keep = ("nobs", "r2", "r2_adj", "se_regression", "loglike", "aic", "bic")
        return self._dataset(self._frame(lambda f: {k: f.stats[k] for k in keep if k in f.stats}))

    def plot(self, names: Sequence[str] | None = None) -> Figure:
        """Coefficient paths with bands of two standard errors."""
        from ..figures import coefficient_paths_figure

        return coefficient_paths_figure(self, names)

    @api()
    @records_forecast
    def forecast(self, data: Dataset, horizon: int = 1, dynamic: bool = False) -> Dataset:
        """Forecast of period end + horizon from each window's estimates (pseudo out-of-sample)."""
        from ..data import Dataset

        rows, index = [], []
        for end, fit in self.fits.items():
            target = end + horizon
            span = (str(end + 1), str(target)) if dynamic else (str(target), str(target))
            try:
                fc = fit.forecast(data, span=span, dynamic=dynamic).frame
            except (ValueError, KeyError):
                continue
            if fc.empty or not np.isfinite(fc["forecast"].iloc[-1]):  # target outside the data
                continue
            row = fc.iloc[-1]
            rows.append({"origin": str(end), "forecast": row["forecast"], "se": row["se"], "actual": row["actual"]})
            index.append(target)
        frame = pd.DataFrame(rows, index=pd.PeriodIndex(index, name=data.time_axis.name))  # type: ignore[union-attr]
        frame["error"] = frame["actual"] - frame["forecast"]
        return Dataset(frame, data.axes)

    @property
    def provenance(self) -> Any:
        """The windows' provenance gathered (as a backtest gathers its re-estimates'): the sample is the windows' last
        periods, with the first and the last window's estimation samples; observations are the periods any window
        used; warnings are each window's, once, with the windows where they arose. None if no window was estimated."""
        from dataclasses import replace

        from ..forecasting import _reestimates

        provs = {str(end): f.provenance for end, f in self.fits.items() if f.provenance is not None}
        if not provs:
            return None
        first, last = next(iter(provs.values())), list(provs.values())[-1]
        where: dict[str, list[str]] = {}
        for end, p in provs.items():
            for text in p.warnings:
                where.setdefault(text, []).append(end)
        used = set().union(*(f.resid.index for f in self.fits.values() if f.resid is not None))
        converged = [p.converged for p in provs.values() if p.converged is not None]
        ends = list(self.fits)
        return replace(last, spec={**dict(first.spec), "re-estimates": _reestimates("windows ending", self.fits, failed=len(self.failed))},
                       method={"type": f"{self._kind().lower()} estimation", "refit": dict(first.method)},
                       sample=(str(ends[0]), str(ends[-1])), nobs=len(used) or last.nobs, dropped=0, rows=None, presample=(), dropped_rows=None,
                       data_fingerprint=last.data_fingerprint if self.window is None else "",  # recursive: the last window holds every row
                       warnings=tuple(f"{t} (window{'s' if len(e) > 1 else ''} ending {', '.join(e)})" for t, e in where.items()),
                       converged=all(converged) if converged else None)

    def _kind(self) -> str:
        return "Recursive" if self.window is None else f"Rolling ({self.window}-period)"

    def summary(self, last: int = 12) -> Table:
        params = self.params.frame.tail(last)
        notes = [f"{len(self.fits)} windows ending {min(self.fits)} to {max(self.fits)}"]
        if self.failed:
            notes.append(f"{len(self.failed)} windows could not be estimated (e.g. {next(iter(self.failed.values()))})")
        from .._capture import with_status
        from .fitted import _covariance_note

        last = self.fits[max(self.fits)] if self.fits else None
        if last is not None:  # how each window's standard errors were computed (the method is every window's)
            cov = _covariance_note(self.method, last.stats.get("nobs"), None,
                                   (getattr(last.provenance, "resolved", None) or {}).get("clusters")).lstrip("; ")
            automatic = getattr(self.method, "cov", None) == "hac" and getattr(self.method, "hac_lags", None) is None
            notes.append(f"Standard errors: {cov or 'classic'}" + ("; HAC lags chosen in each window" if automatic else ""))
            if last.weights:
                notes.append(f"Weights: {last.weights} (every window)")
        return Table.from_frame(params, title=f"{self._kind()} estimates: {self.equation.text} (last {len(params)})",
                                notes=with_status(notes, self.provenance if self.fits else None))

    def __repr__(self) -> str:
        return f"<RollingFit {self._kind().lower()}, {len(self.fits)} windows: {self.equation.text!r}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def fit_windows(
    eq: Equation,
    data: Dataset,
    window: int | None,
    min_obs: int | None,
    span: tuple[Any, Any] | None,
    method: Any,
    step: int,
    where: str | None = None,
    weights: str | None = None,
) -> RollingFit:
    from dataclasses import replace as _replace

    from .specification import FitSpecification

    t = data.time_axis
    if t is None:
        raise SpecificationError("rolling and recursive estimation need a time axis")
    spec = FitSpecification.of(eq, method, span=span, where=where, weights=weights)
    full = spec.refit(data)
    method = full.method
    spec = _replace(spec, method=method).movable("rolling and recursive estimation",
                                                    "give the sample as a span and the condition as where=")  # each window: the same specification
    periods = pd.PeriodIndex(sorted(set(full.resid.index.get_level_values(t.name))))  # type: ignore[union-attr]
    k = len(full.params)
    size = window if window is not None else (min_obs or k + 1)
    if size <= k:
        raise SpecificationError(f"windows need more than {k} periods (the number of parameters)")
    if window is not None:
        # A rolling window is ``window`` calendar periods ending at its end period, not ``window`` usable rows: a
        # period missing from the data (omitted or blank) leaves the window with fewer observations, and the window
        # does not reach further back to make up the count.
        span_periods = periods_spanned(periods)
        if size > span_periods:
            raise SpecificationError(f"the sample spans only {span_periods} periods")
        candidates = window_ends(periods, size)
    else:
        if size > len(periods):
            raise SpecificationError(f"the sample has only {len(periods)} periods")
        candidates = periods[size - 1:]
    fits, failed = {}, {}
    from ..progress import report

    ends = candidates[::step]
    for j, end in enumerate(ends):
        report(j / max(len(ends), 1), f"window ending {end} ({j + 1} of {len(ends)})")  # outside the try: Cancel stops
        first = window_bounds(end, window)[0] if window is not None else periods[0]
        if window is not None:
            nobs = int(((periods >= first) & (periods <= end)).sum())
            if nobs <= k:  # minimum: more usable periods than parameters
                failed[end] = (f"the window {first} to {end} has {nobs} usable period{'s' if nobs != 1 else ''} "
                               f"(gaps in the calendar); it needs more than {k}")
                continue
        try:
            fits[end] = spec.refit(data, span=(str(first), str(end)))
        except Exception as exc:  # a window that cannot be estimated is recorded, not fatal
            failed[end] = str(exc)
    return RollingFit(eq, method, window, fits, failed)
