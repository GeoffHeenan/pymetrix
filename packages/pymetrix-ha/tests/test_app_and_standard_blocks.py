"""The plugin in the app and its library: the Model > Heterogeneous-agent model dialog (a form that conforms, a
recorded ha:example step that replays and writes a script), the views of every result, the standard blocks and
their documented parameters, and the examples' errors. On Krusell-Smith with a small grid, so it takes seconds."""

import numpy as np
import pytest

from pymetrix.commands import COMMANDS, Session
from pymetrix.errors import SpecificationError
from pymetrix.output import Table
from pymetrix.views import view_sections
from pymetrix_ha import households, simple
from pymetrix_ha.app import HeterogeneousAgentModel, example_result, parse_calibration
from pymetrix_ha.examples import EXAMPLES, calibration, example, hank_one_asset, krusell_smith

SMALL = "nA = 40, nE = 3"


@pytest.fixture(scope="module")
def session():
    return Session()


@pytest.fixture(scope="module")
def ran(session):
    """Each thing the dialog computes, run as the app runs a step."""
    out = {}
    for compute in ("steady state", "impulse responses", "response by channel", "response by group of households",
                    "nonlinear transition"):
        name = compute.split()[-1].replace("households", "groups")
        cmd = HeterogeneousAgentModel(compute=compute, calibration=SMALL, horizon=40, periods=12, groups=5, name=name)
        assert cmd.validate(session) == []
        out[compute] = session.run(cmd)
    return out


def test_the_dialog_conforms_and_sits_under_model():
    from pymetrix.testing import check_form

    info = COMMANDS["HeterogeneousAgentModel"]
    assert HeterogeneousAgentModel.command_id == "ha:heterogeneous_agent_model" and info.plugin == "pymetrix-ha"
    assert info.menu == "Model/Heterogeneous-agent model..."
    check_form(HeterogeneousAgentModel)
    from pymetrix.commands.registry import form_spec

    labels = {s.name: s.label for s in form_spec(HeterogeneousAgentModel)}
    assert labels["model"] == "Example" and labels["horizon"] == "Sequence length (T)"  # display names, the plugin's


def test_the_dialog_checks_what_it_is_given(session):
    assert HeterogeneousAgentModel(calibration="nA 100").validate(session)
    assert HeterogeneousAgentModel(periods=50, horizon=40).validate(session)
    assert HeterogeneousAgentModel(compute="response by group of households", by="liquid assets").validate(session)
    assert parse_calibration("nA = 100, B = 5.6; beta=0.98") == {"nA": 100, "B": 5.6, "beta": 0.98}
    assert isinstance(parse_calibration("nA = 100")["nA"], int)
    with pytest.raises(SpecificationError, match="not a number"):
        parse_calibration("nA = many")


def test_each_step_gives_its_result_with_views(ran):
    kinds = {k: type(v).__name__ for k, v in ran.items()}
    assert kinds == {"steady state": "HASteadyState", "impulse responses": "IRF", "response by channel": "HADecomposition",
                     "response by group of households": "HADecomposition", "nonlinear transition": "HATransition"}
    for compute, obj in ran.items():
        titles = [t for t, _ in view_sections(obj)]
        assert titles, compute
        if type(obj).__name__.startswith("HA") and compute != "nonlinear transition":
            for title, part in view_sections(obj):
                if isinstance(part, Table):
                    assert obj.to_frame(title).shape == part.to_frame().shape, (compute, title)
        assert "<" in obj._repr_html_()
    assert [t for t, _ in view_sections(ran["steady state"])][:3] == ["Summary", "Distribution", "Distribution graph"]
    assert "Newton iterations" in [t for t, _ in view_sections(ran["nonlinear transition"])]
    assert "Relative" in [t for t, _ in view_sections(ran["response by group of households"])]


def test_the_steps_are_recorded_and_the_script_imports_the_call(session, ran):
    script = session.script()
    assert "from pymetrix_ha.app import example_result" in script
    assert "example_result(compute='groups', calibration={'nA': 40, 'nE': 3}" in script
    namespace: dict = {}
    exec(compile(script, "<script>", "exec"), namespace)  # noqa: S102 - the session's own script
    replayed = namespace["groups"]
    assert np.allclose(replayed.parts.to_numpy(), ran["response by group of households"].parts.to_numpy(), atol=1e-14)


def test_the_call_is_the_models_own_and_reuses_the_steady_state():
    ss = example_result("krusell_smith", calibration={"nA": 40, "nE": 3}, horizon=40)
    again = example_result("krusell_smith", calibration={"nA": 40, "nE": 3}, horizon=40)
    assert again is ss  # kept for the dialog's next step
    direct = krusell_smith(nA=40, nE=3, horizon=40).steady_state()
    assert ss.values == direct.values
    d = example_result("krusell_smith", compute="channels", calibration={"nA": 40, "nE": 3}, shock="Z", rho=0.5, sd=0.02,
                       horizon=40, periods=10)
    assert d.provenance.resolved["shock_path"] == "AR(1) rho=0.5, sd=0.02" and d.max_residual < 1e-10
    with pytest.raises(SpecificationError, match="no shock"):
        example_result("krusell_smith", compute="irf", shock="rstar", calibration={"nA": 40, "nE": 3}, horizon=40)
    with pytest.raises(SpecificationError, match="compute is one of"):
        example_result("krusell_smith", compute="everything")


def test_examples_by_name_and_their_errors():
    assert set(EXAMPLES) == {"krusell_smith", "hank_one_asset", "hank_two_asset"}
    assert calibration("hank_one_asset")["nA"] == 500 and calibration("hank_two_asset")["nB"] == 50
    with pytest.raises(SpecificationError, match="no calibration value 'nX'"):
        hank_one_asset(nX=3)
    with pytest.raises(SpecificationError, match="no shock 'G'"):
        hank_one_asset(shocks={"G": (0.5, 0.01)})
    with pytest.raises(SpecificationError, match="no example"):
        example("rbc")
    model = hank_one_asset(shocks={"rstar": (0.5, -0.001)}, nA=30, nE=2)
    assert list(model.shocks) == ["rstar"] and model.shocks["rstar"].rho == 0.5
    assert model.steady_blocks is not None and "nkpc_steady" in [str(b.name) for b in model.steady_blocks]


def test_the_standard_blocks_document_their_parameters():
    from pymetrix_ha import standard

    for name in standard.CATALOGUE:
        block = getattr(standard, name)
        table = standard.parameters(name)
        documented = set(table.index)
        made = {str(x) for x in block.inputs} | {str(x) for x in block.outputs}
        assert documented == made, name  # every input and output, nothing else
    for name, make in (("one_asset", households.one_asset), ("one_asset_labor", households.one_asset_labor),
                       ("two_asset", households.two_asset)):
        block = make()
        inputs = {str(x) for x in block.inputs} - {"Pi"}  # the Markov matrix comes from the grid
        assert inputs == set(households.parameters(name).index), name
    with pytest.raises(SpecificationError, match="no standard block"):
        standard.parameters("rbc")


def test_a_model_of_standard_blocks_is_krusell_smith():
    """The standard household and firm give the Krusell-Smith notebook's model (its grid differs in name only)."""
    from pymetrix_ha import HAModel, standard

    ks = krusell_smith(nA=40, nE=3, horizon=20)
    model = HAModel([households.one_asset(), standard.firm, standard.market_clearing_capital],
                    calibration={"eis": 1, "delta": 0.025, "alpha": 0.11, "rho_e": 0.966, "sd_e": 0.5, "L": 1.0,
                                 "nE": 3, "nA": 40, "amin": 0, "amax": 200},
                    steady_state={"unknowns": {"beta": 0.98, "Z": 0.85, "K": 3.0}, "targets": {"r": 0.01, "Y": 1.0, "asset_mkt": 0.0},
                                  "solver": "hybr"},
                    equilibrium={"unknowns": ["K"], "targets": ["asset_mkt"]}, horizon=20)
    a, b = model.steady_state(), ks.steady_state()
    for k in ("beta", "Z", "K", "A", "C", "w"):
        assert a[k] == pytest.approx(b[k], abs=1e-10), k


def test_steady_blocks_are_checked():
    from pymetrix_ha import HAModel, BlockError

    @simple
    def needs_x(x):
        y = 2 * x
        return y

    with pytest.raises(BlockError, match="needs 'x'"):
        HAModel([needs_x], calibration={}, steady_state={"unknowns": {}, "targets": {}},
                equilibrium={"unknowns": [], "targets": []}, steady_blocks=[needs_x])
    with pytest.raises(SpecificationError, match="at least one block"):
        HAModel([needs_x], calibration={"x": 1.0}, steady_state={"unknowns": {}, "targets": {}},
                equilibrium={"unknowns": [], "targets": []}, steady_blocks=[])


def test_the_help_topic_covers_phase_2():
    from pymetrix import help as hp

    text = hp.topic("heterogeneous-agents").text
    for words in ("Heterogeneous-agent model", "hank_one_asset", "decompose", "distribution_response", "steady_blocks",
                  "Kaplan, Moll and Violante"):
        assert words in text, words
