"""The one-asset HANK model of sequence-jacobian's HANK notebook: the plugin's steady state, G, impulse responses,
transitions, decompositions and distribution summaries checked against

- sequence-jacobian called directly, with the blocks the library ships (``sequence_jacobian.examples.hank``) and the
  notebook's grid, on a small grid (3 income states, 50 asset points, T = 60) so the test takes seconds;
- the numbers the notebook prints (tests/fixtures/hank_notebooks.json), at the notebook's own grid, when
  ``PYMETRIX_HA_NOTEBOOKS=1`` (half a minute: the weekly job's);
- hand computations: decompositions adding up, the groups partitioning the distribution, Gini and wealth shares
  from the distribution directly.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pymetrix.errors import SpecificationError
from pymetrix_ha import HADecomposition
from pymetrix_ha.examples import hank_one_asset

T = 60
SMALL = {"nE": 3, "nA": 50}
UNKNOWNS, TARGETS = ["pi", "w", "Y"], ["nkpc_res", "asset_mkt", "labor_mkt"]
NOTEBOOKS = json.loads((Path(__file__).parent / "fixtures" / "hank_notebooks.json").read_text(encoding="utf-8"))


def _library_model(calibration, T):
    """The notebook's calls, with the library's shipped blocks (examples.hank) and the notebook's make_grid."""
    import sequence_jacobian as sj
    from sequence_jacobian.examples import hank as ex

    def make_grid(rho_e, sd_e, nE, amin, amax, nA):
        e_grid, pi_e, Pi = sj.grids.markov_rouwenhorst(rho=rho_e, sigma=sd_e, N=nE)
        a_grid = sj.grids.agrid(amin=amin, amax=amax, n=nA)
        return e_grid, pi_e, Pi, a_grid

    hh = sj.hetblocks.hh_labor.hh.add_hetinputs([make_grid, ex.transfers, ex.wages]).add_hetoutputs([ex.labor_supply])
    common = [hh, ex.firm, ex.monetary, ex.fiscal, ex.mkt_clearing]
    model_ss = sj.create_model([*common, ex.nkpc_ss], name="One-Asset HANK SS")
    model = sj.create_model([*common, ex.nkpc], name="One-Asset HANK")
    ss0 = model_ss.solve_steady_state(calibration, {"beta": 0.986, "vphi": 0.8}, {"asset_mkt": 0, "labor_mkt": 0}, solver="hybr")
    ss = model.steady_state(ss0)
    G = model.solve_jacobian(ss, UNKNOWNS, TARGETS, ["rstar", "Z"], T=T)
    return {"hh": hh, "model": model, "ss0": ss0, "ss": ss, "G": G}


@pytest.fixture(scope="module")
def hank():
    return hank_one_asset(horizon=T, **SMALL)


@pytest.fixture(scope="module")
def ss(hank):
    return hank.steady_state()


@pytest.fixture(scope="module")
def lin(hank, ss):
    return hank.linearize(ss)


@pytest.fixture(scope="module")
def direct(hank):
    return _library_model(dict(hank.calibration), T)


# against the library ----------------------------------------------------------------------------------------------

def test_the_steady_state_is_the_librarys(ss, direct):
    for k, v in ss.values.items():
        assert v == pytest.approx(float(direct["ss"][k]), abs=1e-12), k
    D, Dd = ss.distribution(), direct["ss"].internals["hh"]["D"]
    assert np.max(np.abs(D - Dd)) < 1e-14
    assert ss.max_residual < 1e-10 and abs(ss["nkpc_res"]) < 1e-12  # the model's own Phillips curve holds at it
    assert ss["w"] == pytest.approx(1 / 1.2, abs=1e-14)  # w = Z / mu, from the steady state's blocks
    assert ss.provenance.spec["steady_blocks"] and "steady_state" in ss.provenance.options["stages"]


def test_G_and_the_impulse_responses_are_the_librarys(lin, direct):
    G = direct["G"]
    worst = max(float(np.max(np.abs(lin.jacobian(o, i) - G[o][i]))) for o in G.outputs for i in G.inputs)
    assert worst < 1e-10
    irf = lin.irf(20)
    dz = -0.0025 * 0.61 ** np.arange(T)
    k, r = irf.shocks.index("rstar"), irf.responses.index("C")
    assert np.max(np.abs(irf.values[:, r, k] - (G["C"]["rstar"] @ dz)[:21])) < 1e-12


def test_the_transitions_are_the_librarys(hank, ss, direct):
    shock = {"rstar": -0.0025 * 0.61 ** np.arange(T)}
    path = hank.solve(shock, steady=ss)
    nonlin = direct["model"].solve_impulse_nonlinear(direct["ss"], UNKNOWNS, TARGETS, shock, verbose=False)
    linear = direct["model"].solve_impulse_linear(direct["ss"], UNKNOWNS, TARGETS, shock)
    dev, ldev = path.deviations().frame, path.linear.deviations().frame
    for v in ("C", "Y", "pi", "w", "r", "A"):
        assert np.max(np.abs(dev[v].to_numpy() - nonlin[v])) < 1e-10, v
        assert np.max(np.abs(ldev[v].to_numpy() - linear[v])) < 1e-10, v
    assert path.errors[-1]["asset_mkt"] < 1e-8 and len(path.errors) <= 6


# decompositions -----------------------------------------------------------------------------------------------------

def test_consumption_by_channel_adds_up_and_is_the_household_jacobian_times_the_paths(lin, ss, direct):
    d = lin.decompose("C", "rstar", periods=30)
    assert isinstance(d, HADecomposition) and d.kind == "channel"
    assert set(d.parts.columns) == {"r", "w", "Div", "Tax"} and d.direct == ("r",)
    assert d.max_residual < 1e-10
    # by hand: the library's household Jacobian times each input's path from the library's G
    G, dz = direct["G"], -0.0025 * 0.61 ** np.arange(T)
    J = direct["hh"].jacobian(direct["ss"], inputs=["r", "w", "Div", "Tax"], outputs=["C"], T=T)
    for i in ("r", "w", "Div", "Tax"):
        assert np.max(np.abs(d.parts[i].to_numpy() - (J["C"][i] @ (G[i]["rstar"] @ dz))[:31])) < 1e-12, i
    total = sum(J["C"][i] @ (G[i]["rstar"] @ dz) for i in ("r", "w", "Div", "Tax"))
    assert np.max(np.abs(total - G["C"]["rstar"] @ dz)) < 1e-10  # G's C is the chain rule through the household
    s = d.summary().to_frame()
    assert s.loc["total", "share of the total's sum"] == pytest.approx(1.0)
    direct_share = s.loc["direct effect (r)", "share of the total's sum"]
    indirect_share = s.loc[[k for k in s.index if k.startswith("indirect effects")][0], "share of the total's sum"]
    assert direct_share + indirect_share == pytest.approx(1.0, abs=1e-10)
    assert d.provenance.method["type"] == "decomposition by channel" and d.provenance.resolved["max_residual"] < 1e-10


def test_consumption_by_wealth_decile_adds_up_to_the_aggregate(lin, ss):
    g = lin.distribution_response(shock="rstar", periods=30)
    assert g.kind == "group" and len(g.parts.columns) == 10
    assert g.max_residual < 1e-10  # the groups add up to G's response of C
    assert g.mass.to_numpy() == pytest.approx(np.full(10, 0.1), abs=1e-12)  # deciles of the households
    assert g.steady.sum() == pytest.approx(ss["C"], abs=1e-12)  # their consumption adds up to C
    rel = g.relative()
    assert np.allclose(rel.to_numpy(), 100 * g.parts.to_numpy() / g.steady.to_numpy())
    by_income = lin.distribution_response(shock="rstar", by="income", periods=30)
    assert len(by_income.parts.columns) == 3 and by_income.max_residual < 1e-10
    D = ss.distribution()
    assert by_income.mass.to_numpy() == pytest.approx(D.sum(axis=1), abs=1e-14)


def test_bad_decompositions_say_what_to_give(lin):
    with pytest.raises(SpecificationError, match="not an output of the household"):
        lin.decompose("Y", "rstar")
    with pytest.raises(SpecificationError, match="no shock"):
        lin.decompose("C", "G")
    with pytest.raises(SpecificationError, match="not a channel"):
        lin.decompose("C", "rstar", direct=["i"])
    with pytest.raises(SpecificationError, match="by is"):
        lin.distribution_response(by="b")
    with pytest.raises(SpecificationError, match="periods"):
        lin.decompose("C", periods=T)


# the distribution, by hand ------------------------------------------------------------------------------------------

def test_the_distribution_summary_is_the_distributions(ss):
    inner = ss.internals("hh")
    D, a = inner["D"], np.broadcast_to(inner["a_grid"], inner["D"].shape)
    w, m = a.ravel(), D.ravel()
    table = ss.distribution_summary().to_frame()["value"]
    assert table["mean"] == pytest.approx(float(m @ w), abs=1e-12)
    # the grid's mean wealth is A (the policy's mean) once the distribution is stationary: to the forward
    # iteration's tolerance, which stops on the change in D (1e-10), not on its mean
    assert table["mean"] == pytest.approx(ss["A"], abs=1e-7)
    # Gini by the mean absolute difference, an independent formula
    gini = float(np.sum(np.outer(m, m) * np.abs(w[:, None] - w[None, :])) / (2 * (m @ w) * m.sum() ** 2))
    assert table["Gini coefficient"] == pytest.approx(gini, abs=1e-12)
    # the top 10%'s share: the richest states taken whole until a tenth of the households, the last one in part
    order = np.argsort(-w, kind="stable")
    left, held = 0.1, 0.0
    for k in order:
        take = min(m[k], left)
        held, left = held + take * w[k], left - take
        if left <= 0:
            break
    assert table["share of the top 10%"] == pytest.approx(held / (m @ w), abs=1e-10)
    order = np.argsort(w, kind="stable")
    median = w[order][np.searchsorted(np.cumsum(m[order]), 0.5)]
    assert table["median"] == median
    assert table["mass at the lowest a (0)"] == pytest.approx(float(D[:, 0].sum()), abs=1e-15)
    lorenz = ss.lorenz()
    assert lorenz.iloc[0].tolist() == [0.0, 0.0] and lorenz.iloc[-1].to_numpy() == pytest.approx([1.0, 1.0])


def test_the_steady_state_figures_draw(ss):
    fig = ss.plot()
    assert len(fig.panels) == 2
    assert fig.data().index.is_unique  # one point per wealth level and household share, so the graph's data exports
    assert len(ss.policy_plot("c").panels[0].layers) == 3  # one line per income state
    with pytest.raises(SpecificationError, match="no policy"):
        ss.policy_plot("x")


# the notebook's own numbers, at its own grid (slow: PYMETRIX_HA_NOTEBOOKS=1) ----------------------------------------

@pytest.mark.skipif(not os.environ.get("PYMETRIX_HA_NOTEBOOKS"), reason="the notebook's grid takes half a minute: "
                    "set PYMETRIX_HA_NOTEBOOKS=1")
def test_the_notebooks_printed_numbers():
    nb = NOTEBOOKS["hank_one_asset"]
    hank = hank_one_asset()
    ss = hank.steady_state()
    assert f"{ss['goods_mkt']: 0.2e}" == nb["goods_mkt_printed"]
    assert abs(ss["asset_mkt"]) < 1e-12 and abs(ss["labor_mkt"]) < 1e-12
    for case in nb["newton"]:
        shock = {"rstar": case["sd"] * case["rho"] ** np.arange(300)}
        path = hank.solve(shock, steady=ss)
        printed = [{k: f"{v:.2E}" for k, v in e.items()} for e in path.errors]
        assert printed == case["printed"]
