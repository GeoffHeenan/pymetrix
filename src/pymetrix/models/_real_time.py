"""The model layer in the real-time study (``pymetrix.real_time``): how a template, a fitted model and a state-space
system give their gap on other data.

The core's ``real_time`` holds the study and its registry (docs/design/multivariate-filter.md, section 8, item 3);
the model layer registers its own objects here, as the ``pymetrix-macro`` plugin will once the layer moves there:

- a ``Template`` (``templates.mvf()``): run at its own values (parameters held), or estimated again on each end's data
  (``reestimate=True``, ``Template.estimate``);
- a ``FittedModel`` (``template.estimate(data)``): its state-space form at the estimates run on each end's data, from
  the first period it was estimated on. Estimating it again is not offered: a fitted model does not keep every option
  it was estimated with (growth trends, regimes, the filter's start), so the template is given for that instead;
- a ``StateSpaceSystem`` (``template.system()``): run as it is.

The gap is the smoothed model variable ``gap`` (``y_gap`` by default, or the model's only variable ending in ``_gap``).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..errors import NotFoundError, SpecificationError
from ..plugins import CORE
from ..real_time_study import RealTimeRun, register_real_time

__all__: list[str] = []


def _gap_name(variables: list[str], run: RealTimeRun) -> str:
    if run.gap:
        if run.gap not in variables:
            raise NotFoundError(f"no model variable {run.gap!r}; the model's variables are {', '.join(variables)}")
        return run.gap
    if "y_gap" in variables:
        return "y_gap"
    gaps = [v for v in variables if v.endswith("_gap")]
    if len(gaps) == 1:
        return gaps[0]
    raise SpecificationError("say which model variable is the gap (gap=)" + (f": one of {', '.join(gaps)}" if gaps else ""))


def _gap(smoothed: Any, run: RealTimeRun, variables: list[str]) -> pd.Series:
    name = _gap_name(variables, run)
    frame = smoothed.frame
    return pd.Series(frame[name].to_numpy(float), index=pd.PeriodIndex(frame.index), name=name)


def _from(data: Any, start: Any) -> Any:
    """The data from ``start`` (the first period a fit used) on."""
    if start is None:
        return data
    keep = pd.PeriodIndex(data.frame.index) >= pd.Period(str(start), freq=pd.PeriodIndex(data.frame.index).freqstr)
    from ..data import Dataset

    return Dataset(data.frame[keep], data.axes, data.variables, data.flags[keep] if data.flags is not None else None, data.meta)


def _system_refilter(system: Any, data: Any, run: RealTimeRun) -> pd.Series:
    """A state-space system's smoothed gap on these data."""
    return _gap(system.filter(data), run, list(system.variables))


def _template_refilter(template: Any, data: Any, run: RealTimeRun) -> pd.Series:
    """A template estimated on these data (``reestimate``), or run at its own values."""
    if run.reestimate:
        fit = template.estimate(data, cov="none")
        return _gap(fit.system.filter(data), run, list(fit.system.variables))
    system = template.system()
    return _gap(system.filter(data), run, list(system.variables))


def _template_hold(template: Any, data: Any, run: RealTimeRun) -> Any:
    """The template's state-space form at its own values, made once and run at every end."""
    return template.system()


def _fitted_refilter(fit: Any, data: Any, run: RealTimeRun) -> pd.Series:
    """A fitted model's state-space form at its estimates, on these data from the first period it was estimated on."""
    start = fit.provenance.sample[0] if getattr(fit, "provenance", None) is not None and fit.provenance.sample else None
    return _gap(fit.system.filter(_from(data, start)), run, list(fit.system.variables))


def _describe_template(template: Any) -> str:
    return f"template {template.name}"


def _describe_fitted(fit: Any) -> str:
    return f"fitted model ({fit.method}) on {', '.join(fit.measurement.observables)}"


def _describe_system(system: Any) -> str:
    observed = getattr(system.measurement, "observables", ())
    return "state-space system" + (f" on {', '.join(observed)}" if observed else "")


def _register() -> None:
    from ..statespace import StateSpaceSystem
    from .estimation import FittedModel
    from .templates import Template

    register_real_time(Template, _template_refilter, _template_hold, describe=_describe_template,
                       held="held at the template's own values", plugin=CORE)
    register_real_time(FittedModel, _fitted_refilter, describe=_describe_fitted, held="held at the fit's estimates",
                       reestimates=False, plugin=CORE)
    register_real_time(StateSpaceSystem, _system_refilter, describe=_describe_system, held="held as in the system",
                       reestimates=False, plugin=CORE)


_register()
