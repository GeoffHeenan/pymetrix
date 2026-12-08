"""The Shapley (LMG) decomposition of R-squared (pymetrix.relative_importance), against R's relaimpo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, shapley_r2
from pymetrix.errors import SpecificationError

REF = json.loads((Path(__file__).parent / "fixtures" / "reference" / "relaimpo_swiss.json").read_text(encoding="utf-8"))
NAMES = {"Fertility": "fertility", "Agriculture": "agriculture", "Examination": "examination", "Education": "education",
         "Catholic": "catholic", "Infant.Mortality": "infant_mortality"}
FORMULA = "fertility ~ agriculture + examination + education + catholic + infant_mortality"


@pytest.fixture(scope="module")
def swiss() -> Dataset:
    data = REF["data"]
    frame = pd.DataFrame({"province": data["province"], **{NAMES[k]: data[k] for k in NAMES}})
    return Dataset.from_frame(frame, entity="province")


def _ours(ref: dict) -> dict[str, float]:
    return {NAMES.get(k, k): v for k, v in ref.items()}


@pytest.mark.reference("shapley_r2", ref="R relaimpo 2.2.7 calc.relimp(type='lmg'), swiss data",
                       what="LMG contributions, first and last; with a regressor always included, groups and weights", tol="1e-12")
def test_matches_relaimpo(swiss):
    fit = Equation(FORMULA).fit(swiss)
    imp = shapley_r2(fit)
    assert imp.method == "exact" and imp.regressions == 32
    assert imp.r2 == pytest.approx(REF["r2"], abs=1e-12)
    for name, value in _ours(REF["lmg"]).items():
        assert imp.frame.at[name, "contribution"] == pytest.approx(value, abs=1e-12)
    for name, value in _ours(REF["first"]).items():  # alone: with nothing held, the regressor's own R-squared
        assert imp.frame.at[name, "alone"] == pytest.approx(value, abs=1e-12)
    for name, value in _ours(REF["last"]).items():
        assert imp.frame.at[name, "last"] == pytest.approx(value, abs=1e-12)
    assert imp.frame["contribution"].sum() == pytest.approx(imp.r2, abs=1e-12) and imp.additivity_error < 1e-12
    # always = "Agriculture": held in every subset, its R-squared on its own line
    held = shapley_r2(fit, controls=["agriculture"])
    assert held.controls == ("agriculture",) and "agriculture" not in held.frame.index
    for name, value in _ours(REF["always"]["lmg"]).items():
        assert held.frame.at[name, "contribution"] == pytest.approx(value, abs=1e-12)
    assert held.frame["contribution"].sum() == pytest.approx(REF["always"]["r2_decomposed"], abs=1e-12)
    assert held.controls_r2 + REF["always"]["r2_decomposed"] == pytest.approx(REF["r2"], abs=1e-12)
    # groups
    grouped = shapley_r2(fit, groups={"G1": ["agriculture", "examination"], "G2": ["education", "catholic"]})
    for name, value in _ours(REF["groups"]["lmg"]).items():
        assert grouped.frame.at[name, "contribution"] == pytest.approx(value, abs=1e-12)
    # a weighted fit: the weighted R-squared, decomposed
    weighted = Equation("fertility ~ agriculture + examination + education + catholic").fit(swiss, weights="infant_mortality")
    w = shapley_r2(weighted)
    assert w.weighted and w.r2 == pytest.approx(REF["weighted"]["r2"], abs=1e-12)
    for name, value in _ours(REF["weighted"]["lmg"]).items():
        assert w.frame.at[name, "contribution"] == pytest.approx(value, abs=1e-12)


def test_order_does_not_matter_and_the_table_adds_up(swiss):
    a = shapley_r2(Equation(FORMULA).fit(swiss))
    b = shapley_r2(Equation("fertility ~ infant_mortality + catholic + education + examination + agriculture").fit(swiss))
    pd.testing.assert_series_equal(a.frame["contribution"].sort_index(), b.frame["contribution"].sort_index(), rtol=0, atol=1e-13)
    table = shapley_r2(Equation(FORMULA).fit(swiss), controls=["catholic"]).summary()
    assert table.index[-2:] == ["held in every subset", "R-squared"]
    values = table.to_frame()["contribution"].to_numpy()
    assert values[:-1].sum() == pytest.approx(values[-1], abs=1e-12)


def test_sampled_orderings_estimate_the_exact_values(swiss):
    fit = Equation(FORMULA).fit(swiss)
    exact = shapley_r2(fit)
    sampled = shapley_r2(fit, draws=4000, seed=7)
    assert sampled.method == "sampled" and sampled.seed == 7 and sampled.provenance.seed == 7
    assert sampled.additivity_error < 1e-12  # every ordering's gains add up exactly
    gap = (sampled.frame["contribution"] - exact.frame["contribution"]).abs()
    assert (gap <= 5 * sampled.frame["se"] + 1e-12).all()
    again = shapley_r2(fit, draws=4000, seed=7)
    np.testing.assert_array_equal(again.frame["contribution"], sampled.frame["contribution"])


def test_categoricals_go_together_and_fixed_effects_are_held():
    data = Dataset.example("grunfeld")
    by_dummies = shapley_r2(Equation("invest ~ value + capital + C(firm)").fit(data), controls=["C(firm)"])
    absorbed = shapley_r2(Equation("invest ~ value + capital + fe(firm)").fit(data))
    assert absorbed.fixed_effects == ("firm",) and "held in every subset" in absorbed.summary().index
    assert absorbed.r2 == pytest.approx(by_dummies.r2, abs=1e-10)
    assert absorbed.controls_r2 == pytest.approx(by_dummies.controls_r2, abs=1e-10)
    for name in ("value", "capital"):
        assert absorbed.frame.at[name, "contribution"] == pytest.approx(by_dummies.frame.at[name, "contribution"], abs=1e-10)
    cat = shapley_r2(Equation("invest ~ value + C(firm)").fit(data))
    assert list(cat.frame.index) == ["value", "C(firm)"] and len(cat.groups["C(firm)"]) == 10  # 11 firms


def test_refusals(swiss):
    fit = Equation(FORMULA).fit(swiss)
    with pytest.raises(SpecificationError, match="not a regressor"):
        shapley_r2(fit, controls=["rainfall"])
    with pytest.raises(SpecificationError, match="more than one group"):
        shapley_r2(fit, groups={"a": ["agriculture"], "b": ["agriculture", "education"]})
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.standard_normal((80, 18)), columns=[f"x{i}" for i in range(18)])
    frame["y"] = frame.sum(axis=1) + rng.standard_normal(80)
    frame["id"] = range(80)
    big = Equation("y ~ " + " + ".join(f"x{i}" for i in range(18))).fit(Dataset.from_frame(frame, entity="id"))
    with pytest.raises(SpecificationError, match="give draws"):
        shapley_r2(big)
    est = shapley_r2(big, draws=50, seed=1)
    assert est.method == "sampled" and est.frame["contribution"].sum() == pytest.approx(est.r2, abs=1e-12)
    assert shapley_r2(big, groups={"first": [f"x{i}" for i in range(9)]}).method == "exact"  # 10 groups
    from pymetrix.ext.sklearn import Ridge

    macro = Dataset.example("sample_macro")
    with pytest.raises(SpecificationError, match="least squares"):
        shapley_r2(Equation("dlog(c) ~ dlog(y)").fit(macro, method=Ridge(alpha=1.0)))


def test_the_dialog_records_a_call_and_replays(swiss, tmp_path):
    from pymetrix.commands import FitEquation, LoadExample, Session, ShapleyDecomposition
    from pymetrix.testing import check_project

    session = Session()
    session.run(LoadExample("mroz"))
    session.run(FitEquation("hours ~ age + educ + exper + expersq + kidslt6 + kidsge6", name="fit"))
    command = ShapleyDecomposition("fit", groups="experience: exper, expersq; children: kidslt6, kidsge6", controls="age")
    assert command.validate(session) == []
    result = session.run(command)
    code = session.history[-1].code
    assert code == ("shapley = shapley_r2(fit, groups={'experience': ('exper', 'expersq'), 'children': ('kidslt6', 'kidsge6')}, "
                    "controls=('age',))")
    assert list(result.frame.index) == ["experience", "children", "educ"]
    namespace: dict = {}
    exec(session.script(), namespace)
    np.testing.assert_allclose(namespace["shapley"].frame["contribution"], result.frame["contribution"], rtol=0, atol=1e-14)
    assert ShapleyDecomposition("fit", groups="experience exper").validate(session)
    check_project(session, ShapleyDecomposition("fit", draws=200, seed=3, name="sampled"), tmp_path)
