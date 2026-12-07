"""A structural model's impulse responses and scenarios say where they came from: the IRF carries its solution's
provenance (the model and its parameter values) with the horizon and the shocks' scale (one unit, or the standard
deviations given, as Dynare's stoch_simul uses); a scenario's records what it held, which shock it freed for each
target, the value achieved and the implied shock. The QA case: the guide's New Keynesian model, the policy rate held
at 0.25 in 2025Q1-Q2 by freeing the policy shock (implied 0.4442062991 and 0.1699262391)."""

import pandas as pd
import pytest

from pymetrix import Scenario
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix import read_mod
except (ImportError, LookupError):  # the plugin is not installed
    read_mod = missing("read_mod")
from pymetrix.views import sections
from test_model_sources_in_projects import NK


@pytest.fixture(scope="module")
def nk():
    model = read_mod(NK)
    return model, model.solve()


def test_impulse_responses_carry_the_solution_and_the_shock_scale(nk):
    model, sol = nk
    dynare_style = sol.irf(19, shock_sd=model.shock_sd)
    assert dynare_style.provenance is not None
    assert dynare_style.provenance.spec == sol.provenance.spec  # the model, its parameter values and shocks
    assert dynare_style.provenance.spec["model"]["parameters"]["phi"] == 1.5
    record = dynare_style.provenance.method["irf"]
    assert record["shock scale"] == "shocks of the standard deviations given"
    assert record["shock sd"] == {"ey": 0.5, "epi": 0.3, "ei": 0.2}
    assert record["horizon"] == "0 (impact) to 19: 20 periods" and len(dynare_style.values) == 20
    assert dynare_style.provenance.method["type"] == "first-order perturbation"
    unit = sol.irf(19).provenance.method["irf"]
    assert unit["shock scale"] == "one-unit shocks" and unit["shock sd"] is None
    some = sol.irf(4, shock_sd={"ei": 0.2}, shocks=["ei"]).provenance.method["irf"]
    assert some["shocks"] == ["ei"] and some["shock scale"] == "shocks of the standard deviations given"
    assert "Provenance" in [t for t, _ in sections(dynare_style)]
    assert dynare_style.values[0, 0, 2] == pytest.approx(-0.3940324396678133, abs=1e-12)  # unchanged


def test_second_order_responses_carry_theirs(nk):
    model, _ = nk
    second = model.solve(order=2)
    record = second.irf(4).provenance.method["irf"]
    assert record["shock scale"].startswith("one-standard-deviation") and record["shock sd"]["ei"] == pytest.approx(0.2)


def test_a_scenario_records_its_holds_and_the_implied_shocks(nk):
    _, sol = nk
    held = pd.Series([0.25, 0.25], index=pd.period_range("2025Q1", periods=2, freq="Q"))
    policy = sol.solve(None, ("2025Q1", "2029Q4"), Scenario(hold={"i": held}, free=("ei",), name="Rate path"))
    spec, method = policy.provenance.spec, policy.provenance.method
    assert spec["held"] == [{"variable": "i", "freed shock": "ei", "path": {"2025Q1": 0.25, "2025Q2": 0.25}}]
    assert spec["implied shocks"]["ei"] == pytest.approx({"2025Q1": 0.4442062991, "2025Q2": 0.1699262391}, abs=1e-10)
    assert spec["model"]["parameters"]["phi"] == 1.5
    rows = method["conditions"]
    assert [(r["target"], r["period"], r["freed shock"]) for r in rows] == [("i", "2025Q1", "ei"), ("i", "2025Q2", "ei")]
    assert [r["achieved"] for r in rows] == pytest.approx([0.25, 0.25], abs=1e-12)
    assert [r["implied shock"] for r in rows] == pytest.approx(policy.frame.loc[held.index, "ei"].to_list(), abs=1e-12)
    titles = [t for t, _ in sections(policy)]
    assert titles[:2] == ["Solution", "Conditions"]
    baseline = sol.solve(None, ("2025Q1", "2029Q4"))
    assert "held" not in baseline.provenance.spec and "conditions" not in baseline.provenance.method
    assert "Conditions" not in [t for t, _ in sections(baseline)]


def test_a_least_norm_scenario_records_its_free_shocks_together(nk):
    _, sol = nk
    held = pd.Series([0.25], index=pd.period_range("2025Q1", periods=1, freq="Q"))
    plan = sol.solve(None, ("2025Q1", "2026Q4"), Scenario(hold={"i": held}, free=("ei", "ey")))
    spec = plan.provenance.spec
    assert spec["held"][0]["freed shock"] == ["ei", "ey"] and set(spec["implied shocks"]) == {"ei", "ey"}
    row = plan.provenance.method["conditions"][0]
    assert row["achieved"] == pytest.approx(0.25, abs=1e-10) and "implied shock" not in row
