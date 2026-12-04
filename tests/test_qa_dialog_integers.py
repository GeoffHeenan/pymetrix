"""Whole-number dialog fields return numbers, from the independent desktop-dialog audit of 0.1.0a24.

Five fields were declared with a widget kind no frontend builds ("spin"), so the form showed a text box and returned
text: Season length in Theta, Seasonal ARIMA and STL forecasting ('0', which Theta's backend refused and SARIMA and STL
read as an explicit zero period), Most search paths in GETS ('0', which the API refuses: automatic is None) and Blocks
in indicator saturation ('2', converted before the call). The kind is now "number", "spin" is read as it, the automatic
value has its own words in the spin box, and steps saved with the text replay as the numbers.
"""

import json
import os
import re
import types
import typing
import warnings
import zipfile
from dataclasses import dataclass
from typing import Annotated

import numpy as np
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pymetrix import SARIMA, Dataset, Equation, STLForecast, Theta, gets  # noqa: E402
from pymetrix.commands import Session, load_project, save_project  # noqa: E402
from pymetrix.commands.arima import AUTOMATIC_SEASON, FitSARIMA, FitSTLForecast, FitTheta  # noqa: E402
from pymetrix.commands.model_selection import GeneralToSpecific, SaturateIndicators  # noqa: E402
from pymetrix.commands.registry import COMMAND_IDS, upgrade  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.forms import Widget, form_spec, whole_number  # noqa: E402


@pytest.fixture(scope="module")
def app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui.qt import main_window

    host = main_window(Session())  # plugins' commands join the registry as the window loads them
    host.hide()
    yield app
    host.state["session"].dirty = False
    host.close()


def _dialog(cls, session, initial=None):
    from pymetrix.ui.qt import command_dialog

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return command_dialog(cls, session, initial=initial)


def _values(dialog):
    return {name: editor.get() for name, editor in dialog.editors.items()}


def _whole(hint):
    """int, or int | None: a whole-number field (optional when None is allowed)."""
    if hint is int:
        return True
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        return [a for a in typing.get_args(hint) if a is not type(None)] == [int]
    return False


# -- the shared cause: every registered dialog's whole-number fields --------------------------------------------------


def test_every_dialogs_whole_number_fields_return_numbers_untouched(app):
    """Each registered dialog with a whole-number field, built offscreen and left untouched, returns an int (or None
    for an automatic ``int | None``) for it, equal to the field's default: never text."""
    session = Session()
    checked, wrong = 0, []
    for cid, info in sorted(COMMAND_IDS.items()):
        if not info.menu:
            continue
        specs = [s for s in form_spec(info.cls) if _whole(s.type)]
        if not specs:
            continue
        dialog = _dialog(info.cls, session)
        try:
            for spec in specs:
                if spec.name not in dialog.editors:
                    continue
                value = dialog.editors[spec.name].get()
                checked += 1
                if isinstance(value, bool) or not (value is None or isinstance(value, int)):
                    wrong.append(f"{cid}.{spec.name} ({spec.kind}): {value!r}")
                elif spec.kind == "number" and value != spec.default:
                    wrong.append(f"{cid}.{spec.name}: untouched {value!r}, default {spec.default!r}")
        finally:
            dialog.close()
            dialog.deleteLater()
    app.processEvents()
    assert checked > 100  # the walk reached the dialogs, Advanced fields included
    assert not wrong, "whole-number fields returning text or not their default:\n" + "\n".join(wrong)


def test_the_five_fields_the_audit_found_are_spin_boxes(app):
    session = Session()
    for cls, field in ((FitTheta, "period"), (FitSARIMA, "period"), (FitSTLForecast, "period"),
                       (GeneralToSpecific, "max_paths"), (SaturateIndicators, "blocks")):
        dialog = _dialog(cls, session)
        assert isinstance(dialog.editors[field].widget, QtWidgets.QSpinBox), (cls.__name__, field)
        dialog.close()


def test_spin_kind_is_read_as_number():
    @dataclass(frozen=True)
    class Settings:
        n: Annotated[int, Widget("spin", min=0, max=9)] = 0

    assert form_spec(Settings)[0].kind == "number"


def test_whole_number_reads_saved_text():
    assert whole_number("12") == 12 and whole_number(" 0 ") == 0 and whole_number(4) == 4 and whole_number(4.0) == 4
    assert whole_number("") == 0 and whole_number(None, None) is None
    for bad in ("x", "1.5", 2.5, True):
        with pytest.raises(SpecificationError, match="whole number"):
            whole_number(bad, field="n")


# -- Season length: Theta, Seasonal ARIMA, STL forecasting ------------------------------------------------------------


SEASONAL = [
    (FitTheta, {}, lambda **kw: Theta("ip", **kw)),
    (FitSARIMA, {"seasonal_order": "1, 0, 0"}, lambda **kw: SARIMA("ip", seasonal_order=(1, 0, 0), **kw)),
    (FitSTLForecast, {}, lambda **kw: STLForecast("ip", **kw)),
]
SPAN = ("2015-01", "2024-12")


@pytest.fixture(scope="module")
def monthly():
    data = Dataset.example("sample_monthly")
    session = Session()
    session.objects["data"] = data
    return session


@pytest.mark.parametrize("cls, kw, api", SEASONAL, ids=["theta", "sarima", "stl"])
def test_untouched_season_length_fits_as_the_python_default(app, monthly, cls, kw, api):
    dialog = _dialog(cls, monthly, initial=cls("ip", start=SPAN[0], end=SPAN[1], **kw))
    editor = dialog.editors["period"]
    assert editor.get() == 0 and editor.widget.specialValueText() == AUTOMATIC_SEASON
    assert "period" not in dialog.code_text()  # the Python default: not written
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        desktop = cls(**_values(dialog)).to_call().run(monthly)
        direct = api().fit(monthly["data"], span=SPAN)
    dialog.close()
    assert desktop.spec == direct.spec
    np.testing.assert_allclose(np.asarray(desktop.forecast(horizon=6)["forecast"], float),
                               np.asarray(direct.forecast(horizon=6)["forecast"], float))


@pytest.mark.parametrize("cls, kw, api", SEASONAL, ids=["theta", "sarima", "stl"])
@pytest.mark.parametrize("season", [4, 12])
def test_explicit_season_length(app, monthly, cls, kw, api, season):
    dialog = _dialog(cls, monthly, initial=cls("ip", start=SPAN[0], end=SPAN[1], **kw))
    dialog.editors["period"].set(season)
    values = _values(dialog)
    assert values["period"] == season and isinstance(values["period"], int)
    assert f"period={season}" in dialog.code_text()
    dialog.close()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        desktop = cls(**values).to_call().run(monthly)
        direct = api(period=season).fit(monthly["data"], span=SPAN)
    assert desktop.spec == direct.spec and desktop.spec.period == season


@pytest.mark.parametrize("cls, kw, api", SEASONAL, ids=["theta", "sarima", "stl"])
def test_invalid_season_length_is_refused(monthly, cls, kw, api):
    for bad, words in ((1, "Automatic \\(0\\) or 2 or more"), (-4, "Automatic \\(0\\) or 2 or more"), ("x", "whole number"),
                       (2.5, "whole number")):
        step = cls("ip", period=bad, **kw)
        problems = step.validate(monthly)
        assert problems and any(re.search(words, p) for p in problems), (bad, problems)
        with pytest.raises(SpecificationError):
            step.to_call()


@pytest.mark.parametrize("cls, kw, api", SEASONAL, ids=["theta", "sarima", "stl"])
def test_saved_text_season_length_replays_as_the_number(app, monthly, cls, kw, api):
    assert cls("ip", period="0", **kw).period == 0 and cls("ip", period="12", **kw).period == 12
    dialog = _dialog(cls, monthly, initial=cls("ip", period="12", **kw))  # an old step reopened in the editor
    assert dialog.editors["period"].get() == 12
    dialog.close()


def _rewrite_fields(path, edit):
    """The project at ``path`` with each step's fields passed through ``edit`` (as an older pymetrix saved them)."""
    with zipfile.ZipFile(path) as z:
        files = {name: z.read(name) for name in z.namelist()}
    steps = json.loads(files["commands.json"])
    for step in steps:
        edit(step)
    files["commands.json"] = json.dumps(steps).encode()
    files["manifest.json"] = json.dumps({k: v for k, v in json.loads(files["manifest.json"]).items() if k != "cache"}).encode()
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


@pytest.mark.parametrize("cls, kw, api", SEASONAL, ids=["theta", "sarima", "stl"])
def test_old_project_with_text_zero_replays_like_the_default(cls, kw, api, tmp_path):
    session = Session()
    session.objects["data"] = Dataset.example("sample_monthly")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.run(cls("ip", start=SPAN[0], end=SPAN[1], **kw))
        expected = api().fit(session["data"], span=SPAN)
    path = save_project(session, tmp_path / "season.pymx")

    def old(step):
        if step.get("command") == cls.__name__:
            step["fields"]["period"] = "0"  # what the text box saved

    _rewrite_fields(path, old)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reopened = load_project(path, trust=False)
    record = reopened.history[-1]
    assert record.ok and record.command.period == 0
    assert reopened[record.command.name].spec == expected.spec


# -- GETS: Most search paths ------------------------------------------------------------------------------------------


GUM = "dc ~ dc[-1] + dc[-2] + dy + dy[-1] + di + di[-1]"


@pytest.fixture(scope="module")
def gum():
    data = Dataset.example("sample_macro").derive(dc="dlog(c)", dy="dlog(y)", di="dlog(i)")
    session = Session()
    session.objects.update(data=data, fit=Equation(GUM).fit(data))
    return session


def _coefs(selection):
    return dict(zip(selection.fit.params.names, np.round(selection.fit.params.values, 10)))


def test_gets_automatic_paths_is_the_python_default(app, gum):
    dialog = _dialog(GeneralToSpecific, gum, initial=GeneralToSpecific("fit"))
    editor = dialog.editors["max_paths"]
    assert editor.get() is None and editor.widget.specialValueText().startswith("Automatic")
    assert "max_paths" not in dialog.code_text()
    values = _values(dialog)
    dialog.close()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        desktop = GeneralToSpecific(**values).to_call().run(gum)
        direct = gets(gum["fit"], gum["data"])
    assert _coefs(desktop) == _coefs(direct)


@pytest.mark.parametrize("paths", [1, 3])
def test_gets_explicit_path_limit(app, gum, paths):
    dialog = _dialog(GeneralToSpecific, gum, initial=GeneralToSpecific("fit"))
    dialog.editors["max_paths"].set(paths)
    values = _values(dialog)
    assert values["max_paths"] == paths and f"max_paths={paths}" in dialog.code_text()
    dialog.close()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        desktop = GeneralToSpecific(**values).to_call().run(gum)
        direct = gets(gum["fit"], gum["data"], max_paths=paths)
    assert _coefs(desktop) == _coefs(direct)


def test_gets_zero_paths_read_as_automatic(gum):
    """0 was the old form's automatic value and the API takes no 0 paths, so a saved 0 can only mean automatic."""
    for old in (0, "0", ""):
        assert GeneralToSpecific("fit", max_paths=old).max_paths is None
    assert GeneralToSpecific("fit", max_paths="5").max_paths == 5
    assert "max_paths" not in GeneralToSpecific("fit", max_paths="0").to_code()
    assert upgrade("pymetrix:general_to_specific", 1, {"fit": "fit"})["max_paths"] is None  # schema 1 left the default 0 out
    assert upgrade("pymetrix:general_to_specific", 1, {"fit": "fit", "max_paths": "0"})["max_paths"] is None
    assert upgrade("pymetrix:general_to_specific", 1, {"fit": "fit", "max_paths": 4})["max_paths"] == 4
    assert GeneralToSpecific("fit", max_paths=-2).validate(gum)


def test_gets_old_project_step_replays(gum, tmp_path):
    from pymetrix.commands import FitEquation

    session = Session()
    session.objects["data"] = gum["data"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.run(FitEquation(GUM, name="fit"))
        session.run(GeneralToSpecific("fit", max_paths=2))
        session.run(GeneralToSpecific("fit", name="automatic"))
        expected = {2: _coefs(gets(gum["fit"], gum["data"], max_paths=2)), None: _coefs(gets(gum["fit"], gum["data"]))}
    path = save_project(session, tmp_path / "gets.pymx")

    def schema_1(step):
        if step.get("command") == "GeneralToSpecific":
            step["version"] = 1
            if step["fields"].get("name") == "automatic":
                step["fields"]["max_paths"] = "0"  # what the text box saved for automatic

    _rewrite_fields(path, schema_1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reopened = load_project(path, trust=False)
    assert all(r.ok for r in reopened.history)
    assert _coefs(reopened["selection"]) == expected[2]
    assert _coefs(reopened["automatic"]) == expected[None]
    assert reopened.history[-1].command.max_paths is None


# -- Indicator saturation: Blocks -------------------------------------------------------------------------------------


def test_saturation_blocks_is_a_number_and_old_text_replays(app, gum):
    dialog = _dialog(SaturateIndicators, gum, initial=SaturateIndicators("fit"))
    assert dialog.editors["blocks"].get() == 2
    dialog.editors["blocks"].set(3)
    assert dialog.editors["blocks"].get() == 3 and "blocks=3" in dialog.code_text()
    dialog.close()
    assert SaturateIndicators("fit", blocks="3").blocks == 3
    assert SaturateIndicators("fit", blocks="x").validate(gum)
    reopened = _dialog(SaturateIndicators, gum, initial=SaturateIndicators("fit", blocks="4"))
    assert reopened.editors["blocks"].get() == 4
    reopened.close()

