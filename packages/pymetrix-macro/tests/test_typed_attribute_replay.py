"""Typed code that calls a method on an attribute of a session object (``fit.system.filter(data)``) is recorded as that
expression on the object, so the session's script and a project saved from it replay it: the state-space system it
reaches has no code of its own (its matrices would be written ``array(...)``, which the script cannot run)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.commands import Session, load_project, save_project


def _ar1_session() -> Session:
    rng = np.random.default_rng(1)
    x = np.zeros(120)
    for t in range(1, 120):
        x[t] = 0.7 * x[t - 1] + 0.5 * rng.normal()
    s = Session()
    s.objects["data"] = Dataset.from_frame(pd.DataFrame({"x": x}, index=pd.period_range("1950Q1", periods=120, freq="Q", name="time")))
    s.run_code('model = Model([Equation("x ~ rho*x[-1] + e", params=["rho"])], params={"rho": 0.3}, roles={"e": "shock"})')
    s.run_code('fit = model.estimate(data, ["x"], estimate=["rho"], shock_sd={"e": 0.5})')
    return s


def test_a_filter_on_the_fits_system_replays_in_the_script_and_the_project(tmp_path):
    s = _ar1_session()
    s.run_code("filtered = fit.system.filter(data, se=True)")
    record = s.history[-1]
    assert type(record.command).__name__ == "Call" and record.code == "filtered = fit.system.filter(data, se=True)"
    assert set(record.reads) == {"fit", "data"}
    script = s.script()
    assert "array(" not in script
    namespace = dict(s.initial)
    exec(script, namespace)
    pd.testing.assert_frame_equal(namespace["filtered"].frame, s["filtered"].frame)
    opened = load_project(save_project(s, tmp_path / "filtered.pymx"), trust=True)
    opened.compute()
    pd.testing.assert_frame_equal(opened["filtered"].frame, s["filtered"].frame)
    # the step follows the fit it names, not a copy of the system it had then
    other = s["model"].estimate(s["data"], ["x"], estimate=["rho"], shock_sd={"e": 0.9})
    again = record.command.invoke({**s.objects, "fit": other})
    pd.testing.assert_frame_equal(again.frame, other.system.filter(s["data"], se=True).frame)



def test_the_systems_names_in_a_list_keep_the_line_as_typed_code():
    """An attribute used other than as a receiver or an argument of its own (here inside a call that is not recorded) is
    not recorded as a value: the line is kept as typed code, which the script runs as typed."""
    s = _ar1_session()
    s.run_code("table = data.describe(list(fit.system.observables))")
    assert type(s.history[-1].command).__name__ == "RunCode"
    namespace = dict(s.initial)
    exec(s.script(), namespace)
    assert str(namespace["table"]) == str(s["table"])
