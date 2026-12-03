"""Extension API 1.13: what the first-party plugins took from pymetrix's inside, under public names in
``pymetrix.extension``, and ``pymetrix.disclosure`` a stable module (tests/test_plugin_imports.py keeps the plugins to
that surface). And a plugin written for a newer minor version than this pymetrix's is shown as unavailable, with the
upgrade to make, and none of its extensions is loaded."""

from __future__ import annotations

import sys
import types
import warnings

import pytest


def test_the_version_and_the_public_names():
    from pymetrix import _capture, adapters, disclosure, schema, threads, views, wording
    from pymetrix import extension as ext
    from pymetrix.io import registry
    from pymetrix.models import eviews
    from pymetrix.plugins import API

    assert tuple(map(int, API.split("."))) >= (1, 13)
    assert "pymetrix.disclosure" in ext.STABLE
    pairs = {"capture": _capture.capture, "blas_threads": threads.blas_threads, "require": adapters.require,
             "register_reader": registry.register_reader, "sniff_data_file": registry.sniff,
             "eviews_functions": eviews.FUNCTIONS, "view_sections": views.view_sections,
             "json_schema": schema.json_schema, "menu_label": wording.menu_label}
    for name, obj in pairs.items():
        assert getattr(ext, name) is obj, name
        assert name in ext.__all__
    for name in disclosure.__all__:  # the stable module's names all exist and are public
        assert hasattr(disclosure, name) and not name.startswith("_"), name


def test_the_names_work_as_a_plugin_uses_them():
    from pymetrix import OLS
    from pymetrix.extension import capture, eviews_functions, json_schema, menu_label, require

    with pytest.warns(UserWarning, match="watch"), capture() as caught:
        warnings.warn("watch this", UserWarning, stacklevel=1)
    assert caught == ["UserWarning: watch this"]
    assert require("json").dumps([1]) == "[1]"
    with pytest.raises(ImportError, match="pip install"):
        require("no_such_library_xyz")
    assert "@log" in eviews_functions and menu_label("Model/Import FRB/US XML file...") == "Import FRB/US XML file..."
    assert "cov" in json_schema(OLS)["properties"]


@pytest.fixture
def isolated(monkeypatch):
    """Load one entry point in a fresh plugin state, restored afterwards."""
    from pymetrix import plugins

    monkeypatch.setattr(plugins, "_PROBLEMS", {})
    monkeypatch.setattr(plugins, "_PLUGINS", dict(plugins._PLUGINS))
    monkeypatch.setattr(plugins, "_loaded", set())

    def load(group, value):
        ep = types.SimpleNamespace(name="probe", value=value, group=f"pymetrix.{group}", dist=None,
                                   load=lambda: getattr(sys.modules[value.split(":")[0]], value.split(":")[1]))
        monkeypatch.setattr(plugins, "_entry_points", lambda g: [ep] if g == f"pymetrix.{group}" else [])
        monkeypatch.setattr(plugins, "_admit", lambda ep: True)
        plugins.load(group)
        return plugins._PROBLEMS

    return load


def test_a_plugin_for_a_newer_minor_version_is_unavailable_with_the_upgrade(isolated, monkeypatch):
    from pymetrix.plugins import API, PluginInfo

    major, minor = map(int, API.split("."))
    newer = types.ModuleType("newer_plugin")
    newer.PLUGIN = PluginInfo("pymetrix-newer", "1.0", api=f"{major}.{minor + 1}")
    newer.ran = []
    newer.hook = lambda: newer.ran.append(True)
    monkeypatch.setitem(sys.modules, "newer_plugin", newer)
    assert newer.PLUGIN.needs_newer and not newer.PLUGIN.supported
    problems = isolated("observers", "newer_plugin:hook")
    assert problems["pymetrix-newer"] == (f"written for extension API {major}.{minor + 1}; this pymetrix has {API}: "
                                          "pip install --upgrade --pre pymetrix")
    assert newer.ran == []  # nothing of it ran


def test_older_and_current_minor_versions_and_the_default_are_supported():
    from pymetrix.plugins import API, PluginInfo

    major = API.split(".")[0]
    for api in (f"{major}", f"{major}.0", f"{major}.5", API):
        info = PluginInfo("pymetrix-probe", "1.0", api=api)
        assert info.supported and not info.needs_newer, api
    assert PluginInfo("pymetrix-probe", "1.0").api == API  # the default: the API of the pymetrix it is loaded in
