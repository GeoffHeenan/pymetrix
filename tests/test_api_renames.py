"""The rename mechanism of docs/notes/api-conventions.md (phase 0): ``renamed_arguments`` renames a keyword, or renames
it and converts its value (``alpha=("coverage", complement)``), records what it renames in ``__renamed__``, and the
same renames carry saved settings (``codec.FIELD_ALIASES``), recorded calls (``renamed_call``) and dialog steps
(``renamed_fields``) across, silently. The renames themselves are tested per group in tests/test_convention_renames.py."""

import warnings

import pytest

from pymetrix._api import (
    _MIGRATIONS,
    API_CALLS,
    api,
    complement,
    percent_complement,
    rename_values,
    renamed_arguments,
    renamed_call,
)
from pymetrix.errors import SpecificationError


@renamed_arguments(alpha=("coverage", complement), reps="draws")
def _band(periods=20, coverage=0.95, draws=500):
    return periods, coverage, draws


def test_complement_is_exact_on_the_usual_values():
    assert [complement(a) for a in (0.05, 0.1, 0.32, 0.01)] == [0.95, 0.9, 0.68, 0.99]
    assert [complement(c) for c in (0.95, 0.9, 0.68, 0.99)] == [0.05, 0.1, 0.32, 0.01]
    assert complement(None) is None and percent_complement("95") == 0.05 and percent_complement(90) == 0.1


def test_a_converting_rename_converts_and_says_how():
    with pytest.warns(DeprecationWarning, match=r"argument 'alpha' of _band\(\) is now called 'coverage', with coverage = 1 - alpha: "
                                                 r"alpha=0\.32 is coverage=0\.68"):
        assert _band(alpha=0.32) == (20, 0.68, 500)
    with pytest.warns(DeprecationWarning, match=r"argument 'reps' of _band\(\) is now called 'draws'$"):
        assert _band(reps=99) == (20, 0.95, 99)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _band(coverage=0.68, draws=99) == (20, 0.68, 99)
    with pytest.raises(SpecificationError, match="got both 'alpha' and 'coverage'"):
        _band(alpha=0.05, coverage=0.95)
    with pytest.raises(TypeError):  # still the TypeError it was
        _band(reps=1, draws=2)


def test_renames_are_recorded_and_stack():
    assert _band.__renamed__ == {"alpha": ("coverage", complement), "reps": "draws"}
    twice = renamed_arguments(level="coverage")(_band)
    assert twice.__renamed__ == {"alpha": ("coverage", complement), "reps": "draws", "level": "coverage"}
    with pytest.raises(SpecificationError, match="a rename is 'new' or"):
        renamed_arguments(alpha=("coverage",))


def test_saved_values_are_renamed_and_converted_silently():
    renames = {"alpha": ("coverage", complement), "reps": "draws"}
    assert rename_values({"alpha": 0.1, "reps": 9, "periods": 4}, renames) == {"coverage": 0.9, "draws": 9, "periods": 4}
    assert rename_values({"alpha": 0.1, "coverage": 0.68}, renames) == {"coverage": 0.68}  # the new name wins


def test_saved_settings_convert_through_field_aliases(monkeypatch):
    from pymetrix import Bootstrap
    from pymetrix.codec import FIELD_ALIASES, decode, encode

    monkeypatch.setitem(FIELD_ALIASES, "pymetrix:Bootstrap", {**FIELD_ALIASES["pymetrix:Bootstrap"], "hundreds": ("draws", lambda x: 100 * x)})
    saved = encode(Bootstrap("wild", draws=300))
    saved["hundreds"] = saved.pop("draws") // 100
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert decode(saved) == Bootstrap("wild", draws=300)
    saved["reps"] = saved.pop("hundreds") * 100  # the older plain rename still reads
    assert decode(saved) == Bootstrap("wild", draws=300)


def test_a_recorded_call_saved_before_a_converting_rename_replays():
    from pymetrix.calls import Call
    from pymetrix.commands import Session

    cid = "pymetrix:test_api_renames.band"
    try:
        @renamed_arguments(alpha=("coverage", complement))
        @api(cid, version=2)
        def band(periods: int = 20, coverage: float = 0.95) -> tuple[int, float]:
            return periods, coverage

        renamed_call(cid, 1, alpha=("coverage", complement))
        s = Session()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            s.run(Call(cid, 1, None, {"periods": 8, "alpha": 0.32}, output="old"))
        assert s.objects["old"] == (8, 0.68)
        s.run(Call(cid, 2, None, {"periods": 8, "coverage": 0.68}, output="new"))
        assert s.objects["new"] == s.objects["old"]
    finally:
        API_CALLS.pop(cid, None)
        _MIGRATIONS.pop((cid, 1), None)


def test_a_dialog_step_saved_before_a_converting_rename_opens(monkeypatch):
    from dataclasses import fields

    import pymetrix.commands  # noqa: F401 - the built-in dialogs
    from pymetrix.commands.registry import COMMAND_IDS, MIGRATIONS, from_json, renamed_fields

    # a dialog with a numeric field, given a later schema in which that field was renamed and converted
    cid = "pymetrix:proxy_svar"
    info = COMMAND_IDS[cid]
    assert "periods" in {f.name for f in fields(info.cls)}
    monkeypatch.setattr(info.cls, "schema_version", info.cls.schema_version + 1)
    monkeypatch.setitem(MIGRATIONS, (cid, info.cls.schema_version - 1), None)
    migrate = renamed_fields(cid, info.cls.schema_version - 1, weeks=("periods", lambda w: 4 * int(w)))
    assert MIGRATIONS[(cid, info.cls.schema_version - 1)] is migrate
    step = from_json({"kind": "command", "id": cid, "version": info.cls.schema_version - 1, "fields": {"weeks": 3, "instrument": "z"}})
    assert step.periods == 12
