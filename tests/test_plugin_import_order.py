"""Importing a first-party plugin before pymetrix's own modules does not make pymetrix's commands, recorded calls,
registrations or help topics the plugin's.

A plugin imports its modules inside ``plugin_context(PLUGIN)``; those modules import pymetrix modules that were not
loaded yet. Before the fix, every core command loaded that way got the plugin's prefix (``fiscal:fit_equation``) and
the plugin as its owner. Each case runs in a fresh process, since the order of first imports is what matters.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = sorted(p.name for src in (ROOT / "packages").glob("*/src") for p in src.iterdir()
                  if p.is_dir() and (p / "__init__.py").exists())

_SNAPSHOT = r"""
import importlib, json, sys

plugin, prelude = sys.argv[1], json.loads(sys.argv[2])
for name in prelude:                       # the core-first run: pymetrix's modules before the plugin
    try:
        importlib.import_module(name)
    except Exception:
        pass
try:
    importlib.import_module(plugin)
except ImportError as exc:                 # an optional library the plugin needs is not installed
    print(json.dumps({"skip": str(exc)}))
    raise SystemExit(0)
import pymetrix, pymetrix.help as help
from pymetrix._api import API_CALLS
from pymetrix.commands.registry import COMMAND_IDS
from pymetrix.plugins import _REGISTRIES, _is_core_module

print(json.dumps({
    "modules": sorted(m for m in sys.modules if _is_core_module(m)),
    "commands": {cid: [i.plugin, i.cls.__module__] for cid, i in COMMAND_IDS.items()},
    "calls": {cid: [c.plugin, c.function.__module__] for cid, c in API_CALLS.items()},
    "entries": {f"{g}/{q}": e.plugin.name for g, reg in _REGISTRIES.items() for q, e in reg._entries.items()},
    "topics": {t: [help._TOPIC_PLUGINS.get(t, ""), help._TOPIC_MODULES.get(t, "")] for t in help._TOPICS},
}))
"""


def _snapshot(plugin: str, prelude: list[str]) -> dict:
    paths = [str(ROOT / "src"), *(str(p) for p in sorted((ROOT / "packages").glob("*/src")))]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*paths, os.environ.get("PYTHONPATH", "")]),
           "QT_QPA_PLATFORM": "offscreen", "MPLBACKEND": "Agg"}
    done = subprocess.run([sys.executable, "-c", _SNAPSHOT, plugin, json.dumps(prelude)], capture_output=True,
                          text=True, env=env, cwd=ROOT, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _is_core(module: str) -> bool:
    return (module == "pymetrix" or module.startswith("pymetrix.")) and not module.startswith("pymetrix.ext")


@pytest.mark.parametrize("plugin", PACKAGES)
def test_core_keeps_its_own_registrations_when_a_plugin_is_imported_first(plugin):
    first = _snapshot(plugin, [])
    if "skip" in first:
        pytest.skip(first["skip"])
    wrong_commands = {cid: owner for cid, (owner, module) in first["commands"].items()
                      if _is_core(module) and (owner != "pymetrix" or not cid.startswith("pymetrix:"))}
    assert not wrong_commands, f"core commands attributed to {plugin}: {sorted(wrong_commands)[:10]}"
    wrong_calls = {cid: owner for cid, (owner, module) in first["calls"].items()
                   if _is_core(module) and (owner != "pymetrix" or not cid.startswith("pymetrix:"))}
    assert not wrong_calls, f"core recorded calls attributed to {plugin}: {sorted(wrong_calls)[:10]}"

    # The same modules loaded before the plugin: every attribution (commands, calls, registry entries, help topics)
    # is the same, so plugin entries that hold core objects (workspaces, panels, report templates) stay the plugin's.
    second = _snapshot(plugin, first["modules"])
    for key in ("commands", "calls", "entries", "topics"):
        differ = {k: (first[key].get(k), second[key].get(k)) for k in first[key].keys() | second[key].keys()
                  if first[key].get(k) != second[key].get(k)}
        assert not differ, f"{key} depend on whether {plugin} is imported first: {dict(sorted(differ.items())[:10])}"
