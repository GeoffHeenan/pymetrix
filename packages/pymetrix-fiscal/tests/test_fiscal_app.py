"""The plugin in the app: its registrations (help, dialogs, views, menu, workspace, report template, example data),
the dialogs run as steps and their recorded script replaying to the same numbers, the results' views, and a result
saved and read back."""

from __future__ import annotations

import numpy as np
import pytest

from pymetrix.commands import LoadExample, Session
from pymetrix.plugins import registry
from pymetrix.testing import check_form, check_help, check_result
from pymetrix.views import view_sections
from pymetrix_fiscal import PLUGIN, DebtPath, DebtProfile, StressTestResult
from pymetrix_fiscal.app import DebtProfileDialog, DebtStressTests, DebtSustainability, parse_scenario

MAPPING = dict(debt="debt", growth="growth", inflation="inflation", primary_balance="primary_balance",
               interest_domestic="interest_domestic", interest_foreign="interest_foreign", fx_share="fx_share",
               exchange_rate="exchange_rate", exchange_rate_avg="exchange_rate_avg", amortisation="amortisation",
               short_term_share="short_term_share", foreign_inflation="foreign_inflation")


@pytest.fixture(scope="module")
def session():
    s = Session()
    s.run(LoadExample(dataset="dsa_example", name="data"))
    s.run(DebtProfileDialog(**MAPPING))
    s.run(DebtSustainability())
    s.run(DebtSustainability(assumptions="Historical averages", years=5, style="2013 MAC DSA", name="hist"))
    s.run(DebtStressTests(scenario="other_flows[2027] += 5, growth[2028] = -1", scenario_name="Bail-out"))
    return s


def test_the_plugin_registers_through_the_extension_api():
    from pymetrix.plugins import GROUPS

    assert PLUGIN.supported and PLUGIN.version and PLUGIN.license == "BSD-3-Clause"
    groups = {g for g in GROUPS for e in registry(g).entries() if e.plugin.name == PLUGIN.name}
    assert {"commands", "views", "menus", "workspaces", "report_templates", "datasets"} <= groups
    assert registry("menus").get("fiscal").obj.entries == ["DebtProfileDialog", "DebtSustainability", "DebtStressTests", None,
                                                          "CyclicallyAdjustedBalance"]
    assert registry("report_templates").get("dsa_brief").obj.name == "dsa_brief"


@pytest.mark.parametrize("cls", [DebtProfileDialog, DebtSustainability, DebtStressTests])
def test_the_dialogs_forms_and_help(cls):
    check_form(cls)
    check_help(cls, background_required=True)
    assert cls.topics == ("debt-sustainability",)


def test_the_steps_and_their_script(session):
    script = session.script()
    assert "from pymetrix_fiscal.app import debt_profile" in script
    assert "stress_debt(profile, data=data, scenario='other_flows[2027] += 5, growth[2028] = -1', scenario_name='Bail-out')" in script
    ns = dict(session.initial)
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    for key in ("dsa", "hist"):
        np.testing.assert_allclose(ns[key].debt, session.objects[key].debt, rtol=1e-14)
    np.testing.assert_allclose(ns["stress"].indicator("debt"), session.objects["stress"].indicator("debt"), rtol=1e-14)
    assert isinstance(session.objects["profile"], DebtProfile)
    assert session.objects["hist"].style == "mac2013" and len(session.objects["hist"].debt) == 5


def test_the_views(session):
    expected = {
        "profile": ["Summary", "Profile", "Graph", "Composition", "Identity check", "Provenance"],
        "dsa": ["Summary", "Debt path", "Table", "Decomposition", "Contributions", "Contributions (2013 MAC DSA)",
                "Gross financing needs", "Financing needs", "Identity check", "Assumptions", "Provenance"],
        "stress": ["Summary", "Stress tests", "Debt", "Financing needs", "Heat map", "Largest deviations", "Tests", "Provenance"],
    }
    for key, tabs in expected.items():
        assert [t for t, _ in view_sections(session.objects[key])] == tabs, key
        check_result(session.objects[key], plugin="pymetrix-fiscal")
    assert list(session.objects["stress"].paths)[-1] == "Bail-out"


def test_a_result_saved_and_read_back(session, tmp_path):
    from pymetrix import load_result, save_result

    for key in ("dsa", "stress", "profile"):
        saved = load_result(save_result(session.objects[key], tmp_path / key))
        assert [t for t, _ in view_sections(saved)][:-1] == [t for t, _ in view_sections(session.objects[key])]


def test_the_dialogs_validate():
    s = Session()
    assert DebtProfileDialog(debt="debt", interest="i", interest_domestic="id").validate(s)
    assert DebtStressTests(first=3, last=2).validate(s)
    assert DebtStressTests(scenario="growth 2027 = 1").validate(s)
    assert DebtStressTests(preset="None").validate(s)
    assert parse_scenario("growth[2027] = -3; other_flows[2027] += 5") == ({"growth": {"2027": -3.0}}, {"other_flows": {"2027": 5.0}})


def test_result_types():
    assert DebtPath.stage == "forecast" and StressTestResult.stage == "forecast"
    assert DebtProfile.next_steps[0][1] == "DebtSustainability"
