"""``import pymetrix`` loads numpy, pandas and scipy (which it needs) but none of the heavy optional libraries: they
are imported where they are used, so a script that never plots, opens the interface or calls a backend never pays
for them. Run in a fresh interpreter, since the test session has imported them already.

``scipy.stats`` is checked too: it is about half of ``import pymetrix``'s time (0.4 to 0.55 s cold), and pymetrix's
modules take it through ``pymetrix._lazy`` (``from pymetrix._lazy import stats as sps``), so it loads with the first
estimate, not with ``import pymetrix``. One eager ``from scipy import stats`` brings it back (as on 29 November 2026,
in ``estimation.methods``); ``python -X importtime -c "import pymetrix"`` shows which module pulled it in."""

import os
import subprocess
import sys

OPTIONAL = ("statsmodels", "matplotlib", "linearmodels", "sklearn", "arch", "PySide6", "jpype", "sympy", "numba",
            "lightgbm", "xgboost", "shap", "jax", "mcp", "IPython", "qtconsole", "ipywidgets", "openpyxl", "docx")
LAZY_SCIPY = ("scipy.stats", "scipy.signal")  # through pymetrix._lazy


def _loaded(names: tuple[str, ...]) -> list[str]:
    """Which of ``names`` a fresh interpreter has in ``sys.modules`` after ``import pymetrix``."""
    code = ("import sys, pymetrix\n"
            f"print(','.join(m for m in {names!r} if m in sys.modules))")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    return [m for m in out.stdout.strip().split(",") if m]


def test_import_leaves_optional_libraries_unloaded():
    assert _loaded(OPTIONAL) == []


def test_import_leaves_scipy_stats_unloaded():
    loaded = _loaded(LAZY_SCIPY)
    assert loaded == [], (f"import pymetrix loaded {', '.join(loaded)}: a module imports it at the top. Use "
                          "'from pymetrix._lazy import stats as sps' (or signal); python -X importtime -c "
                          "'import pymetrix' shows which module pulled it in")
