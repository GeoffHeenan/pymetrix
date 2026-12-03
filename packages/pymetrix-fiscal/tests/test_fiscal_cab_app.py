"""The Cyclically adjusted balance dialog: its form and help, each method run as a step, the recorded script replaying
to the same numbers, the result's views, and the result saved and read back."""

from __future__ import annotations

import numpy as np
import pytest

from pymetrix.commands import LoadExample, Session
from pymetrix.testing import check_form, check_help, check_result
from pymetrix.views import view_sections
from pymetrix_fiscal import CyclicalAdjustment
from pymetrix_fiscal.app import CyclicallyAdjustedBalance

COMMON = dict(revenue="revenue", expenditure="expenditure", interest="interest", one_offs="one_offs")


@pytest.fixture(scope="module")
def session():
    s = Session()
    s.run(LoadExample(dataset="cab_example", name="data"))
    s.run(CyclicallyAdjustedBalance(gap="output_gap", **COMMON))
    s.run(CyclicallyAdjustedBalance(gap_from="Real GDP, HP filter", real_gdp="real_gdp", revenue_elasticity=1.1,
                                    scaling="GDP (Method 1)", start="2005", name="hp", **COMMON))
    s.run(CyclicallyAdjustedBalance(method="Elasticities by item (OECD)", gap_from="Real GDP, Hamilton filter",
                                    real_gdp="real_gdp", pit="pit", pit_elasticity="1.6", cit="cit", cit_elasticity="2",
                                    unemployment="unemployment", unemployment_elasticity="-3", name="oecd", **COMMON))
    s.run(CyclicallyAdjustedBalance(method="EU: semi-elasticity", balance="balance", interest="interest",
                                    one_offs="one_offs", gap="output_gap", semi_elasticity="ec2014:FR", name="eu"))
    return s


def test_the_form_and_help():
    check_form(CyclicallyAdjustedBalance)
    check_help(CyclicallyAdjustedBalance, background_required=True)
    assert CyclicallyAdjustedBalance.topics == ("cyclically-adjusted-balance",)


def test_the_steps_and_their_script(session):
    script = session.script()
    assert "cyclically_adjusted_balance(data, method='eu', balance='balance'" in script
    assert "filter=HP(lamb=None" not in script  # the default filter is written as HP()
    ns = dict(session.initial)
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    for key in ("cab", "hp", "oecd", "eu"):
        assert isinstance(session.objects[key], CyclicalAdjustment)
        np.testing.assert_allclose(ns[key].frame.to_numpy(dtype=float), session.objects[key].frame.to_numpy(dtype=float),
                                   rtol=1e-14, equal_nan=True)
    assert session.objects["hp"].scaling == "actual" and str(session.objects["hp"].frame.index[0]) == "2005"
    assert session.objects["hp"].elasticities == {"revenue": 1.1, "expenditure": 0.0}
    assert session.objects["oecd"].elasticities["cit"] == 2.0 and session.objects["oecd"].method == "oecd"
    assert session.objects["eu"].elasticities == {"semi_elasticity": 0.60}


def test_the_views(session):
    tabs = ["Summary", "Balance", "Components", "Cyclical and adjusted", "Fiscal stance", "Elasticities", "Items",
            "Provenance"]
    assert [t for t, _ in view_sections(session.objects["cab"])] == tabs
    assert [t for t, _ in view_sections(session.objects["eu"])] == [t for t in tabs if t != "Items"]
    for key in ("cab", "oecd", "eu"):
        check_result(session.objects[key], plugin="pymetrix-fiscal")
    frame = session.objects["cab"].to_frame("Components")
    assert "Cyclically adjusted balance" in frame.columns


def test_a_result_saved_and_read_back(session, tmp_path):
    from pymetrix import load_result, save_result

    saved = load_result(save_result(session.objects["oecd"], tmp_path / "oecd"))
    assert [t for t, _ in view_sections(saved)][:-1] == [t for t, _ in view_sections(session.objects["oecd"])]


def test_the_dialog_validates():
    s = Session()
    assert CyclicallyAdjustedBalance(gap="g").validate(s) == ["give revenue and expenditure"]
    assert CyclicallyAdjustedBalance(revenue="r", expenditure="e").validate(s) == ["give gap"]
    assert "give the elasticity of pit (a number)" in CyclicallyAdjustedBalance(
        method="Elasticities by item (OECD)", revenue="r", expenditure="e", gap="g", pit="p").validate(s)
    assert CyclicallyAdjustedBalance(method="EU: semi-elasticity", balance="b", gap="g", semi_elasticity="x").validate(s)
    assert not CyclicallyAdjustedBalance(method="EU: semi-elasticity", balance="b", gap="g", semi_elasticity="0.5").validate(s)
    assert CyclicallyAdjustedBalance(revenue="r", expenditure="e", gap_from="Real GDP and potential output",
                                     real_gdp="y").validate(s) == ["give potential"]
