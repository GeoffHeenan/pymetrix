"""``HATransition``: a perfect-foresight transition after an unexpected shock, as a pymetrix ``Solution`` (a Dataset
of the paths, in levels, with provenance)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.data import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.models.solution import Solution
from pymetrix.output import Table

from . import _provenance


def _frame(impulse: Any, steady: Any, periods: pd.PeriodIndex) -> pd.DataFrame:
    """The library's paths (deviations from the steady state) as levels, a column per aggregate."""
    cols = {}
    for name in impulse:
        dev = np.asarray(impulse[name], dtype=float)
        if dev.ndim == 1 and len(dev) == len(periods):
            cols[str(name)] = steady.values.get(str(name), 0.0) + dev
    return pd.DataFrame(cols, index=pd.PeriodIndex(periods, name="time"))


@dataclass(frozen=True, eq=False, repr=False)
class HATransition(Solution):
    """The transition's paths in levels (a column per aggregate, a row per period from the shock's date), with:

    - ``deviations()``: the same paths less the steady state;
    - ``linear``: the linear transition (a ``Solution``), beside a nonlinear one, for a check on size effects;
    - ``errors``: each Newton iteration's largest absolute error in each target (the last is below the tolerance);
    - ``steady_values``: the steady state the paths start from and return to.
    """

    linear: Any = None
    errors: tuple[dict[str, float], ...] = ()
    steady_values: Any = None
    nonlinear: bool = True

    def __repr__(self) -> str:
        span = f"{self.span[0]} to {self.span[1]}" if self.span else "?"
        kind = f"nonlinear, {self.iterations} Newton iterations" if self.nonlinear else "linear"
        return f"<HATransition {span}, {kind}>"

    def deviations(self) -> Dataset:
        """The paths less the steady state."""
        frame = self.frame.copy()
        for c in frame.columns:
            frame[c] = frame[c] - (self.steady_values or {}).get(c, 0.0)
        return Dataset.from_frame(frame)

    def summary(self) -> Table:
        """Each path: its steady state, its deviation from it on impact (period 0, the shock's date), at its largest
        (in absolute value) with the period of that, and in the last period; for a nonlinear transition, the linear
        transition's largest deviation beside it."""
        dev = self.deviations().frame
        lin = self.linear.deviations().frame if self.linear is not None else None
        columns = ["steady state", "on impact", "largest", "at period", "last period"]
        if lin is not None:
            columns.append("linear: largest")
        rows = []
        for c in dev.columns:
            path = dev[c].to_numpy(dtype=float)
            h = int(np.argmax(np.abs(path)))
            row: list[Any] = [float((self.steady_values or {}).get(c, float("nan"))), float(path[0]), float(path[h]), h,
                              float(path[-1])]
            if lin is not None:
                other = lin[c].to_numpy(dtype=float) if c in lin.columns else np.array([np.nan])
                row.append(float(other[int(np.nanargmax(np.abs(other)))]) if np.isfinite(other).any() else float("nan"))
            rows.append(row)
        prov = self.provenance
        notes = []
        if self.span:
            notes.append(f"Periods: {self.span[0]} to {self.span[1]} ({len(dev)}; period 0 is the shock's date)")
        if self.nonlinear:
            last = max(self.errors[-1].values(), default=float("nan")) if self.errors else float("nan")
            notes += [f"Newton iterations: {self.iterations}", f"Largest final error: {last:.1e}"]
        shocks = (prov.spec or {}).get("shock_paths", {}) if prov is not None else {}
        if shocks:
            notes.append("Shocks: " + "; ".join(
                f"{k}: AR(1) rho={v['rho']:g}, sd={v['sd']:g}" if v.get("process") == "AR(1)" else f"{k}: a path given"
                for k, v in shocks.items()))
        if prov is not None:
            notes.append(f"Backend: {prov.method.get('backend', '')} (Auclert, Bardóczy, Rognlie and Straub 2021)")
        kind = "Nonlinear transition" if self.nonlinear else "Linear transition"
        name = (prov.spec or {}).get("name", "") if prov is not None else ""
        return Table(columns, rows, index=[str(c) for c in dev.columns], notes=notes, index_name="variable",
                     title=f"{kind}: {name}" if name else kind)

    def plot_paths(self, variables: list[str] | None = None, periods: int = 40) -> Any:
        """A panel per variable (the shocks and the main aggregates, by default): the path as a deviation from the
        steady state, with the linear transition dashed beside a nonlinear one, over the first ``periods``."""
        from pymetrix.figures import Figure, Line, Panel, Rule

        dev = self.deviations().frame.iloc[: int(periods) + 1]
        lin = self.linear.deviations().frame.iloc[: int(periods) + 1] if self.linear is not None else None
        if variables is None:
            shocks = list((self.provenance.spec or {}).get("shock_paths", {})) if self.provenance is not None else []
            main = [v for v in ("Y", "C", "K", "pi", "r", "w", "N", "A", "B") if v in dev.columns and v not in shocks]
            variables = [v for v in shocks if v in dev.columns][:2] + main
            variables = variables[:6] or list(dev.columns[:6])
        panels = []
        for v in variables:
            layers = [Line(dev[v], "nonlinear" if self.nonlinear else "linear")]
            if lin is not None and v in lin.columns:
                layers.append(Line(lin[v], "linear", style="--"))
            panels.append(Panel((*layers, Rule(0.0)), title=v, legend=not panels))
        kind = "Nonlinear and linear transitions" if self.linear is not None else "Transition"
        return Figure(tuple(panels), title=f"{kind}: deviations from the steady state", columns=2 if len(panels) > 1 else 1)

    @classmethod
    def build(cls, model: Any, steady: Any, paths: dict[str, np.ndarray], lin: Any, nonlin: Any,
              errors: list[dict[str, float]], calls: dict[str, Any], seconds: float, start: str,
              caught: tuple[str, ...], printed: tuple[str, ...]) -> HATransition:
        T = model.horizon
        try:
            first = pd.Period(str(start))
        except (ValueError, TypeError) as exc:
            raise SpecificationError(f"start is the date of period 0, such as 2000Q1, not {start!r}") from exc
        periods = pd.period_range(first, periods=T, freq=first.freq)
        shocks = {k: (model.shocks[k].to_dict() if k in model.shocks and np.allclose(model.shocks[k].path(T), v)
                      else {"process": "path given", "first": [float(x) for x in v[:8]]}) for k, v in paths.items()}
        sample = (str(periods[0]), str(periods[-1]))
        resolved = {"T": T, "seconds": round(float(seconds), 3), "dates": "labels: period 0 is the shock's date"}
        if nonlin is not None:
            resolved["iterations"] = [{"iteration": i, **e} for i, e in enumerate(errors)]
        prov = _provenance.make(model, "nonlinear perfect-foresight transition" if nonlin is not None else "linear transition",
                                calls, caught, printed, steady=steady, resolved=resolved, spec={"shock_paths": shocks})
        prov = replace(prov, sample=sample, nobs=T)
        lin_frame = _frame(lin, steady, periods)
        lin_data = Dataset.from_frame(lin_frame)
        linear = cls(lin_data.frame, lin_data.axes, lin_data.variables, meta=lin_data.meta, model=model, converged=True,
                     iterations=0, provenance=replace(prov, method={**prov.method, "type": "linear transition"}),
                     steady_values=dict(steady.values), nonlinear=False)
        if nonlin is None:
            return linear
        data = Dataset.from_frame(_frame(nonlin, steady, periods))
        return cls(data.frame, data.axes, data.variables, meta=data.meta, model=model, converged=True,
                   iterations=max(len(errors) - 1, 0), provenance=prov, linear=linear, errors=tuple(errors),
                   steady_values=dict(steady.values), nonlinear=True)

