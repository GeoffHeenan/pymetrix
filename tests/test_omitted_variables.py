"""The omitted-variables test (EViews' testadd): ``omitted_variables`` and Test > Omitted variables.

Checks: statsmodels' ``compare_f_test``, ``compare_lr_test`` and ``compare_lm_test`` of the augmented OLS against the
restricted one on Mroz's wage equation (to 1e-10); with HC3 errors, the Wald statistic of statsmodels' ``wald_test``
on the augmented fit with ``cov_type="HC3"``; the sample is the equation's own (a lag added does not shorten it, it is
refused); logit with the likelihood ratio; the dialog, its recorded call and the project round-trip.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402

from pymetrix import OLS, Dataset, Equation, omitted_variables  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402


@pytest.fixture(scope="module")
def mroz():
    return Dataset.example("mroz")


def _sm(mroz, cols):
    frame = mroz.frame.dropna(subset=["lwage"])
    return frame["lwage"].to_numpy(), sm.add_constant(frame[cols]).to_numpy()


@pytest.mark.reference("omitted_variables", ref="statsmodels compare_f_test, compare_lr_test",
                       what="statistics and p-values", tol="1e-10 (p 1e-8)")
def test_matches_statsmodels_compare_tests(mroz):
    res = omitted_variables(Equation("lwage ~ educ + exper"), mroz, "expersq, kidslt6")
    y, X0 = _sm(mroz, ["educ", "exper"])
    _, X1 = _sm(mroz, ["educ", "exper", "expersq", "kidslt6"])
    r, u = sm.OLS(y, X0).fit(), sm.OLS(y, X1).fit()
    F, F_p, _ = u.compare_f_test(r)
    lr_stat, lr_p, _ = u.compare_lr_test(r)[:3]  # a tuple on statsmodels 0.14, a result (that also unpacks) later
    lm, lm_p, _ = u.compare_lm_test(r)
    assert res.statistic == pytest.approx(F, rel=1e-10) and res.p_value == pytest.approx(F_p, rel=1e-8)
    assert res.df == (2, 423) and res.distribution == "F"
    assert res.details["LR"] == pytest.approx(lr_stat, rel=1e-10)
    assert res.details["LR p-value"] == pytest.approx(lr_p, rel=1e-8)
    assert res.details["LM (n R-squared)"] == pytest.approx(lm, rel=1e-10)
    assert res.details["LM p-value"] == pytest.approx(lm_p, rel=1e-8)
    assert res.details["Wald (chi-squared)"] == pytest.approx(2 * F, rel=1e-10)
    assert res.details["observations"] == 428 and res.details["added"] == "expersq, kidslt6"


def test_robust_wald_uses_the_fits_covariance(mroz):
    res = omitted_variables(Equation("lwage ~ educ + exper"), mroz, ["expersq", "kidslt6"], method=OLS(cov="hc3"))
    y, X1 = _sm(mroz, ["educ", "exper", "expersq", "kidslt6"])
    ref = sm.OLS(y, X1).fit(cov_type="HC3").wald_test(np.eye(5)[3:], use_f=False, scalar=True)
    assert res.details["Wald (chi-squared)"] == pytest.approx(ref.statistic, rel=1e-10)
    assert res.statistic == pytest.approx(ref.statistic / 2, rel=1e-10)


def test_same_sample_and_refusals(ts):
    eq = Equation("y ~ x")
    res = omitted_variables(eq, ts, "z", span=("2001Q1", "2024Q4"))
    assert res.details["observations"] == 96
    # a lag inside the equation's sample: fine; one that reaches before the data's first row: refused, not shortened
    assert omitted_variables(eq, ts, "z[-1]", span=("2001Q1", "2024Q4")).details["observations"] == 96
    with pytest.raises(SpecificationError, match="missing on 1"):
        omitted_variables(eq, ts, "z[-1]")
    with pytest.raises(SpecificationError, match="repeated"):
        omitted_variables(eq, ts, "x")
    with pytest.raises(SpecificationError, match="regressors to add"):
        omitted_variables(eq, ts, " , ")
    with pytest.raises(SpecificationError, match="linear-form"):
        omitted_variables(Equation("y ~ a + b * x", params=["a", "b"]), ts, "z")


def test_logit_likelihood_ratio(mroz):
    from pymetrix import ML, Logit

    eq = Equation("inlf ~ educ + exper", family=Logit())
    res = omitted_variables(eq, mroz, "kidslt6", method=ML())
    frame = mroz.frame
    r = sm.Logit(frame["inlf"], sm.add_constant(frame[["educ", "exper"]])).fit(disp=0)
    u = sm.Logit(frame["inlf"], sm.add_constant(frame[["educ", "exper", "kidslt6"]])).fit(disp=0)
    assert res.details["LR"] == pytest.approx(2 * (u.llf - r.llf), rel=1e-6)
    assert "LM (n R-squared)" not in res.details


def test_dialog_call_and_round_trip(ts, tmp_path):
    from pymetrix.commands import OmittedVariablesTest, Session, load_project, save_project
    from pymetrix.ui.next_steps import steps_for

    from pymetrix.commands import FitEquation

    s = Session()
    s.objects["data"] = ts

    s.run(FitEquation("y ~ x", data="data", cov="white"))
    assert "Omitted variables…" in [label for label, *_ in steps_for(s["fit"])]
    step = OmittedVariablesTest("fit", add="z")
    assert step.validate(s) == []
    assert OmittedVariablesTest("fit", add="").validate(s)
    s.run(step)
    direct = omitted_variables(Equation("y ~ x"), ts, "z", method=OLS(cov="white"))
    assert s["omitted"].statistic == pytest.approx(direct.statistic, rel=1e-12)
    path = tmp_path / "p.pmx"
    again = load_project(save_project(s, path))
    assert again["omitted"].statistic == pytest.approx(direct.statistic, rel=1e-12)


def test_typed_code_records_the_same_call_and_the_menu(ts):
    from pymetrix.commands import COMMANDS, OmittedVariablesTest, Session
    from pymetrix.commands.menus import menu_order

    def start():
        s = Session()
        s.objects["data"] = ts
        s.run_code("fit = Equation('y ~ x').fit(data)")
        return s

    s = start()
    s.run(OmittedVariablesTest("fit", add="z, z^2"))
    record = s.history[-1]
    assert record.ok, record.error
    assert record.call is not None and record.code == record.call.to_code()
    other = start()
    other.run_code(record.code)
    assert other.history[-1].ok and other.history[-1].call.same_as(record.call)
    places = {info.cls.__name__: path for info, path in menu_order(list(COMMANDS.values()))}
    assert places["OmittedVariablesTest"] == "Test → Omitted variables (add regressors)…"


def test_dialog_opens(ts):
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.commands import OmittedVariablesTest, Session
    from pymetrix.ui.qt import command_dialog

    s = Session()
    s.objects["data"] = ts
    s.run_code("fit = Equation('y ~ x').fit(data)")
    form = command_dialog(OmittedVariablesTest, s)
    assert form is not None and form.on_advanced_tab("start")
