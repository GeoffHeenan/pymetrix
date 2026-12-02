"""The two-asset HANK model of sequence-jacobian's two-asset notebook: the plugin's steady state, G, transitions and
decompositions checked against

- the two-asset example sequence-jacobian ships (``sequence_jacobian.examples.two_asset.dag()``: the notebook's
  model on the library's test grid, 3 x 10 x 16 states), called directly, at T = 40 so the test takes seconds;
- the numbers the notebook prints (tests/fixtures/hank_notebooks.json), at the notebook's own grid, when
  ``PYMETRIX_HA_NOTEBOOKS=1`` (minutes: the weekly job's).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pymetrix_ha.examples import hank_two_asset

T = 40
LIBRARY_GRID = {"nB": 10, "nA": 16, "nK": 4}  # sequence_jacobian.examples.two_asset's calibration
NOTEBOOKS = json.loads((Path(__file__).parent / "fixtures" / "hank_notebooks.json").read_text(encoding="utf-8"))
QUIET = {"pricing_solved": {"verbose": False}, "arbitrage_solved": {"verbose": False},
         "labor_to_investment_combined_solved": {"verbose": False}}


@pytest.fixture(scope="module")
def hank():
    return hank_two_asset(horizon=T, **LIBRARY_GRID)


@pytest.fixture(scope="module")
def ss(hank):
    return hank.steady_state()


@pytest.fixture(scope="module")
def lin(hank, ss):
    return hank.linearize(ss)


@pytest.fixture(scope="module")
def shipped():
    """The library's own example: its steady-state DAG, steady state, model, unknowns, targets and shocks."""
    from sequence_jacobian.examples import two_asset

    model_ss, ss, model, unknowns, targets, exogenous = two_asset.dag()
    G = model.solve_jacobian(ss, unknowns, targets, exogenous, T=T)
    return {"ss": ss, "model": model, "unknowns": unknowns, "targets": targets, "G": G}


def test_the_steady_state_is_the_shipped_examples(ss, shipped):
    lib = shipped["ss"]
    for k, v in ss.values.items():
        assert v == pytest.approx(float(lib[k]), abs=1e-12), k
    assert np.max(np.abs(ss.distribution() - lib.internals["hh"]["D"])) < 1e-14
    assert f"{ss['B']: 0.2f}" == " 1.04" and ss.max_residual < 1e-10  # liquid wealth hits its target Bh
    summary = ss.distribution_summary().to_frame()["value"]
    # wealth is liquid plus illiquid (the grids' means under D, the policies' to the forward iteration's tolerance)
    assert summary["mean"] == pytest.approx(ss["A"] + ss["B"], abs=1e-7)
    liquid = ss.distribution_summary(by="b").to_frame()["value"]
    assert liquid["mean"] == pytest.approx(ss["B"], abs=1e-7)
    assert summary["mass at the lowest b (0)"] == pytest.approx(float(ss.distribution()[:, 0, :].sum()), abs=1e-15)


def test_G_is_the_shipped_examples(lin, shipped):
    G = shipped["G"]
    worst = max(float(np.max(np.abs(lin.jacobian(o, i) - G[o][i]))) for o in G.outputs for i in G.inputs)
    assert worst < 1e-10
    assert set(lin.jacobians.inputs) == {"rstar", "Z", "G"}


def test_the_nonlinear_transition_is_the_librarys(hank, ss, shipped):
    shock = {"rstar": -0.0025 * 0.6 ** np.arange(T)}
    path = hank.solve(shock, steady=ss)
    lib = shipped["model"].solve_impulse_nonlinear(shipped["ss"], shipped["unknowns"], shipped["targets"], shock,
                                                   options=QUIET, verbose=False)
    dev = path.deviations().frame
    for v in ("Y", "C", "r", "w", "pi", "K", "B"):
        assert np.max(np.abs(dev[v].to_numpy() - lib[v])) < 1e-10, v
    assert all(e < 1e-8 for e in path.errors[-1].values())


def test_decompositions_add_up(lin, ss):
    d = lin.decompose("C", "rstar", periods=20)
    assert set(d.parts.columns) == {"rb", "ra", "tax", "w", "N"} and set(d.direct) == {"rb", "ra"}
    assert d.max_residual < 1e-10
    g = lin.distribution_response(shock="rstar", groups=5, periods=20)
    assert g.max_residual < 1e-10 and g.mass.to_numpy() == pytest.approx(np.full(5, 0.2), abs=1e-12)
    assert g.steady.sum() == pytest.approx(ss["C"], abs=1e-12)
    liquid = lin.distribution_response(shock="rstar", by="b", groups=4, periods=20)
    assert liquid.max_residual < 1e-10 and list(liquid.parts.columns)[0] == "b quartile 1"


@pytest.mark.skipif(not os.environ.get("PYMETRIX_HA_NOTEBOOKS"), reason="the notebook's grid takes minutes: set "
                    "PYMETRIX_HA_NOTEBOOKS=1")
def test_the_notebooks_printed_numbers():
    nb = NOTEBOOKS["hank_two_asset"]
    hank = hank_two_asset()
    ss = hank.steady_state()
    assert f"{ss['B']: 0.2f}" == nb["liquid_assets_printed"]
    assert f"{ss['goods_mkt']: 0.2e}" == nb["goods_mkt_printed"]
    for case in nb["newton"]:
        path = hank.solve({"rstar": case["sd"] * case["rho"] ** np.arange(300)}, steady=ss)
        assert [{k: f"{v:.2E}" for k, v in e.items()} for e in path.errors] == case["printed"]
