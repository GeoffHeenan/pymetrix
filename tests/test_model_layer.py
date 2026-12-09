"""The hook between the equation-system engine and the DSGE layer (pymetrix.models._layer): the engine's DSGE methods
find the layer through the ``model_layer`` registry, which the pymetrix-macro plugin fills; with the registry empty
(the plugin missing or disabled) they raise PluginUnavailable, and the engine itself keeps working. Runs with and
without the plugin."""

import re

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, Model, _macro
from pymetrix.errors import PluginUnavailable
from pymetrix.metadata import Role
from pymetrix.models import PerfectForesight, _layer
from pymetrix.plugins import plugin_table, registry

CAL = dict(sigma=1.0, beta=0.99, kappa=0.1, rho=0.8, phi_pi=1.5, phi_y=0.5)


def _nk():
    return Model([Equation("y ~ y[+1] - (1/sigma)*(i - pi[+1]) + ey", params=["sigma"]),
                  Equation("pi ~ beta*pi[+1] + kappa*y + epi", params=["beta", "kappa"]),
                  Equation("i ~ rho*i[-1] + (1 - rho)*(phi_pi*pi + phi_y*y) + ei", params=["rho", "phi_pi", "phi_y"])],
                 params=CAL, roles={s: Role.SHOCK for s in ("ey", "epi", "ei")})


def _economy():
    """A backward-looking model of the engine alone: c = 10 + 0.6*y; y = c + g."""
    model = Model([Equation("c ~ a + b*y", params=["a", "b"]).with_params(a=10, b=0.6), Equation("y = c + g")])
    periods = pd.period_range("2000Q1", "2002Q4", freq="Q", name="time")
    g = 20 + np.arange(len(periods), dtype=float)
    y = (10 + g) / 0.4
    return model, Dataset.from_frame(pd.DataFrame({"c": y - g, "y": y, "g": g}, index=periods))


@pytest.fixture()
def empty_layer():
    """The registry as it would be without pymetrix-macro: nothing registered."""
    reg = registry(_layer.GROUP)
    saved = dict(reg._entries)
    reg._entries.clear()
    yield
    reg._entries.update(saved)


def test_the_plugin_registers_the_layer():
    linear = pytest.importorskip("pymetrix_macro.linear")
    entries = registry("model_layer").entries()
    assert [(e.plugin.name, e.obj.package) for e in entries] == [("pymetrix-macro", "pymetrix_macro")]
    assert _layer.layer("linear") is linear
    assert _layer.layer("linear", "linearize") is linear.linearize
    assert _layer.layer("regimes", "as_regimes", "regimes_text")[1].__name__ == "regimes_text"
    assert set(_layer.MODULES) <= {p.stem for p in __import__("pathlib").Path(linear.__file__).parent.glob("*.py")}


def test_the_core_registers_no_layer_of_its_own():
    from pymetrix.plugins import _extensions_of

    counted = next(r for r in plugin_table().rows if r[0] == "pymetrix")[5]  # loads the plugins first
    own = [group for group, _ in _extensions_of("pymetrix")]
    assert "model_layer" not in own and counted == len(own)
    assert all(e.plugin.name != "pymetrix" for e in registry("model_layer").entries())


def test_with_the_registry_empty_the_dsge_methods_say_the_plugin_is_needed(empty_layer):
    model = _nk()
    for method, args in (("linearize", {"shocks": ["ey", "epi", "ei"]}), ("steady_state", {}), ("in_logs", {})):
        with pytest.raises(PluginUnavailable, match=f"^pymetrix-macro: .*{re.escape(_macro.INSTALL)}$"):
            getattr(model, method)(**args)
    with pytest.raises(PluginUnavailable, match="^pymetrix-macro: "):
        _layer.layer("regimes")


def test_with_the_registry_empty_regimes_paths_say_the_plugin_is_needed(empty_layer):
    model, data = _economy()
    with pytest.raises(PluginUnavailable, match="^pymetrix-macro: "):
        model.solve(data, span=("2001Q1", "2002Q4"), solver=PerfectForesight(), regimes="2002Q1: b=0.5")


def test_with_the_registry_empty_the_engine_still_solves(empty_layer):
    model, data = _economy()
    sol = model.solve(data, span=("2001Q1", "2002Q4"))
    assert np.allclose(sol.frame.loc["2001Q1":, "y"], data.frame.loc["2001Q1":, "y"])
    pf = model.solve(data, span=("2001Q1", "2002Q4"), solver=PerfectForesight())
    assert np.allclose(pf.frame.loc["2001Q1":, "y"], data.frame.loc["2001Q1":, "y"])
