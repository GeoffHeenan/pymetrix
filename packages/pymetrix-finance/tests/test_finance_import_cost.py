"""Loading the finance plugin does not import scipy.stats: the plugin's modules take it through ``pymetrix_finance._lazy``,
so the app's start-up, help, views and reports (which load the plugins) do not pay for it until a method needs it."""

import os
import subprocess
import sys


def _loaded_after(code: str) -> str:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    probe = code + "\nimport sys\nprint(','.join(sorted(m for m in sys.modules if m == 'scipy.stats' or m.startswith('scipy.stats.'))))"
    return subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=env).stdout.strip()


def test_importing_the_plugin_leaves_scipy_stats_unloaded():
    loaded = _loaded_after("import pymetrix, pymetrix_finance")
    assert loaded == "", (f"import pymetrix_finance loaded {loaded.split(',')[0]} ...: a module imports scipy.stats at the top; "
                          "use 'from ._lazy import stats as sps' (or norm)")


def test_the_lazy_stand_ins_are_scipy_stats_when_used():
    from scipy import stats

    from pymetrix_finance._lazy import norm, stats as lazy

    assert lazy.norm is stats.norm and norm.cdf(0.0) == 0.5 and norm.ppf(0.975) == stats.norm.ppf(0.975)
