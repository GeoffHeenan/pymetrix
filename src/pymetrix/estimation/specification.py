"""A fit's effective specification: what was estimated and on which rows, kept so that every refit re-estimates
exactly that and changes only what the refit is for.

    spec = FitSpecification.from_fit(fit)
    spec.refit(data)                                  # the same specification, on these data
    spec.refit(data, span=("1990Q1", "2015Q4"))       # with another time window (a backtest origin, a rolling window)
    spec.refit(data, rows=train)                      # on a subset of the fit's rows (conformal training periods)
    spec.refit(data, model=smaller)                   # another equation, otherwise the same (GETS's final model)
    spec.refit(data, method=replace(spec.method, quantile=0.05))   # another estimator, the same sample and weights

What it carries: the equation or specification estimated (``model``) and the ``method`` with every setting (its
covariance, cov type, clusters and HAC lags, and for a likelihood model its ``weight_kind``); the ``weights`` series
and what they are (``weight_kind``); and the sample rule: the requested ``start`` and ``end`` (not the first and last
rows the fit happened to use), the row condition ``where``, entity ``levels`` and ``windows``. A fit made on the
dataset's active sample keeps that sample's rule, so a refit on other data (a vintage) uses the same rule rather than
the other data's active sample. A fit whose sample combines samples (``a & b``, ``~a``) keeps it whole: a refit on
the same rule or on a subset of its rows is possible, but it has no single start to keep and end to move, so a refit
over another span is refused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from ..errors import SpecificationError

ROWS_COLUMN = "_refit_rows"  # the marker of the rows a refit on given rows uses (``FitSpecification.refit(rows=...)``)


@dataclass(frozen=True)
class FitSpecification:
    """How a fit was estimated and on which rows, so that a refit re-estimates the same specification (see the module
    notes). ``kind`` is how it is re-estimated: ``"equation"`` (``model.fit(data, span, where, method, weights)``:
    equations and machine-learning fits), ``"var"`` (``model.fit(data, span, method)``: VARs, Bayesian VARs with
    their prior), ``"spec"`` (``model.fit(data, span)``: a fitted model that keeps its specification, exponential
    smoothing, or a specification given unfitted) or ``""`` (nothing to re-estimate)."""

    start: str | None = None
    where: str | None = None
    weights: str | None = None
    weight_kind: str | None = None
    levels: Mapping[str, Any] = field(default_factory=dict)
    windows: Mapping[str, Any] = field(default_factory=dict)
    end: str | None = None
    model: Any = field(default=None, compare=False, repr=False)
    method: Any = field(default=None, compare=False, repr=False)
    kind: str = ""
    combined: Mapping[str, Any] | None = None  # a sample that combines samples (a & b, ~a): kept whole
    source: str | None = None  # how the fit's rows were chosen ("explicit", "active sample of the dataset", ...)

    # -- from a fit -------------------------------------------------------------------------------------------------

    @classmethod
    def from_fit(cls, fitted: Any) -> FitSpecification:
        """The effective specification of ``fitted``: its model and method, its weights (and what they are) and the
        rule its rows were chosen by (from its provenance's sample definition)."""
        model, method, kind = _what(fitted)
        prov = getattr(fitted, "provenance", None)
        rule = getattr(prov, "sample_definition", None) or {}
        if not isinstance(rule, Mapping):
            rule = {}
        weights = getattr(fitted, "weights", None)
        weights = weights if isinstance(weights, str) and weights else None
        kind_of_weights = None
        if weights is not None:
            from .fitted import weight_record

            record = getattr(prov, "weights", None) or weight_record(fitted)
            kind_of_weights = record.get("kind") if isinstance(record, Mapping) else None
        source = getattr(prov, "sample_source", None)
        if "op" in rule:
            return cls(weights=weights, weight_kind=kind_of_weights, model=model, method=method, kind=kind,
                       combined=dict(rule), source=source)
        span = rule.get("span")
        start = span[0] if span else rule.get("start")
        end = span[1] if span and len(span) > 1 else rule.get("end")
        return cls(start=None if start is None else str(start), where=rule.get("where"), weights=weights,
                   weight_kind=kind_of_weights, levels=dict(rule.get("levels") or {}), windows=dict(rule.get("windows") or {}),
                   end=None if end is None else str(end), model=model, method=method, kind=kind, source=source)

    @classmethod
    def of(cls, model: Any, method: Any = None, *, span: Any = None, where: str | None = None, weights: str | None = None,
           kind: str = "equation") -> FitSpecification:
        """The specification of ``model`` estimated by ``method`` on ``span`` and ``where`` with ``weights``, for a
        refit path that is given a specification rather than a fit (rolling and recursive estimation)."""
        from ..data import Sample
        from ..data.sample import as_span

        span = as_span(span)
        if isinstance(span, Sample):
            d = span.to_dict()
            if "op" in d:
                return cls(where=where, weights=weights, model=model, method=method, kind=kind, combined=d, source="explicit")
            if where is not None and d.get("where") is not None:
                raise SpecificationError("give the row condition once: in the sample or as where=")
            return cls(start=d.get("start"), end=d.get("end"), where=where if where is not None else d.get("where"),
                       weights=weights, levels=dict(d.get("levels") or {}), windows=dict(d.get("windows") or {}),
                       model=model, method=method, kind=kind, source="explicit")
        start, end = (None, None) if span is None else span
        return cls(start=None if start is None else str(start), end=None if end is None else str(end), where=where,
                   weights=weights, model=model, method=method, kind=kind, source="explicit" if span or where else None)

    # -- the sample -------------------------------------------------------------------------------------------------

    def movable(self, what: str = "a backtest", instead: str | None = None) -> FitSpecification:
        """This specification, refusing a sample that combines samples: it has no single start to keep and end to move."""
        if self.combined is not None:
            instead = instead or "give backtest a function (data, origin) -> fit that sets the sample"
            raise SpecificationError(f"the fit's sample combines samples, so {what} cannot move its end to each origin: {instead}")
        return self

    def first(self, origin: Any, window: int | None = None) -> str | None:
        """The first period of the estimation window at ``origin``: a rolling window's (it overrides the start), else
        the requested start (None: from the first period the data allow)."""
        return str(origin - int(window) + 1) if window else self.start

    def sample(self, origin: Any, window: int | None = None) -> Any:
        """The sample of a refit at ``origin``: a ``(start, end)`` span, or a ``Sample`` when there are entity
        levels or windows to carry."""
        return self._span((self.first(origin, window), str(origin)))

    def _span(self, span: Sequence[Any] | None) -> Any:
        """The sample to pass for the time window ``span`` (the fit's own when None), with the fit's levels and
        windows; the row condition goes in the ``Sample`` when there are levels or windows (else as ``where=``)."""
        from ..data import Sample

        if self.combined is not None:
            if span is not None:
                self.movable("a refit over another span", "refit it on its own sample, or on given rows")
            return Sample.from_dict(self.combined)
        start, end = (self.start, self.end) if span is None else (span[0], span[1])
        start, end = (None if start is None else str(start)), (None if end is None else str(end))
        if start is None and end is None and not (self.levels or self.windows):
            return None  # every period (a cross-section has no time axis to span)
        if self.levels or self.windows:
            return Sample(start=start, end=end, where=self.where, windows={k: tuple(v) for k, v in self.windows.items()} or None,
                          **{k: list(v) for k, v in self.levels.items()})
        return (start, end)

    def check(self, data: Any, origin: Any = None) -> None:
        """Refuse data that lack the weight series or that the row condition cannot be read on (a vintage without the
        filter's series), naming the origin when given: the refit would otherwise be another specification."""
        if origin is not None:
            where_text, data_text, tail = (f"origin {origin}: ", "the data for this origin",
                                           "the backtest re-estimates with the same {} at every origin")
        else:
            where_text, data_text, tail = "", "the data", "a refit re-estimates with the same {}"
        if self.weights is not None and self.weights not in data.names:
            raise SpecificationError(f"{where_text}{data_text} have no series {self.weights!r}, the fit's weights; "
                                     + tail.format("weights"))
        if self.where is not None:
            try:
                data.sample_mask(where=self.where)
            except Exception as exc:
                raise SpecificationError(f"{where_text}the fit's row condition where={self.where!r} cannot be applied to "
                                         f"{data_text} ({exc}); " + tail.format("condition")) from exc

    # -- the refit --------------------------------------------------------------------------------------------------

    def refit(self, data: Any, span: Sequence[Any] | None = None, rows: Any = None, *, model: Any = None,
              method: Any = None) -> Any:
        """Re-estimate this specification on ``data``. Only what is given changes: ``span`` (first, last) replaces
        the time window (the requested start and end; levels, windows, the row condition and the weights stay),
        ``rows`` keeps only those rows (an index of the data's rows: within them the fit's own rule still applies),
        ``model`` replaces the equation and ``method`` the estimator."""
        model = self.model if model is None else model
        method = self.method if method is None else method
        if model is None or not self.kind:
            raise SpecificationError("this fit keeps no specification to re-estimate: give a function (data, ...) -> fit")
        self.check(data)
        sample = self._span(span)
        where = self.where
        from ..data import Sample

        in_sample = isinstance(sample, Sample)
        if rows is not None and _beyond(data, sample, where, rows):  # rows the rule alone would add: mark the ones to use
            data = data.with_series(**{ROWS_COLUMN: _marker(rows, data)})
            sample = (sample if in_sample else Sample(sample, where=where)) & Sample(where=f"{ROWS_COLUMN} == 1")
            in_sample, where = True, None
        if self.kind == "equation":
            options: dict[str, Any] = {"method": method}
            if self.weights is not None:
                options["weights"] = self.weights
            if where is not None and not in_sample:
                options["where"] = where
            return model.fit(data, span=sample, **options)
        if self.kind == "var":
            if where is not None and not in_sample:
                sample = Sample(sample, where=where)
            return model.fit(data, span=sample, method=method)
        if where is not None and not in_sample:
            sample = Sample(sample, where=where)
        if method is not None:
            return model.fit(data, span=sample, method=method)
        return model.fit(data, span=sample)

    def replace(self, **changes: Any) -> FitSpecification:
        """This specification with ``changes`` (``model=``, ``method=``, ``start=``...)."""
        return replace(self, **changes)

    # -- records ----------------------------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The sample rule and weights, for provenance (a backtest's "fit specification")."""
        if self.combined is not None:
            out: dict[str, Any] = {"sample": dict(self.combined)}
        else:
            out = {"start": self.start}
        for k in ("where", "weights", "weight_kind"):
            if getattr(self, k) is not None:
                out[k] = getattr(self, k)
        if self.levels:
            out["levels"] = {k: list(v) for k, v in self.levels.items()}
        if self.windows:
            out["windows"] = {k: list(v) for k, v in self.windows.items()}
        return out


def _what(fitted: Any) -> tuple[Any, Any, str]:
    """The model a fit estimated, its method, and how to re-estimate it (``FitSpecification.kind``)."""
    if hasattr(fitted, "equation") and hasattr(fitted, "method") and callable(getattr(fitted.equation, "fit", None)):
        return fitted.equation, fitted.method, "equation"  # equations and machine-learning fits
    from ..var import FittedVAR

    if isinstance(fitted, FittedVAR):
        # a Bayesian VAR keeps its prior (method), a VAR with zero restrictions its Restricted (restriction)
        return fitted.spec, getattr(fitted, "method", None) or getattr(fitted, "restriction", None), "var"
    if callable(getattr(getattr(fitted, "spec", None), "fit", None)):
        return fitted.spec, None, "spec"
    return None, None, ""


def _marker(rows: Any, data: Any) -> pd.Series:
    """1 on ``rows`` of the data, 0 elsewhere."""
    index = data.frame.index
    keep = index.isin(pd.Index(rows))
    return pd.Series(keep.astype(float), index=index)


def _beyond(data: Any, sample: Any, where: str | None, rows: Any) -> bool:
    """Whether the rule (``sample`` and ``where``) selects rows of ``data`` that are not among ``rows``."""
    mask = data.sample_mask(sample, where=where)
    return bool(len(data.frame.index[mask].difference(pd.Index(rows))))
