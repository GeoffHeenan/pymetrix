"""The fiscal plugin's tests: skipped where the plugin is not installed (the core-only run), and given the core
tests' helpers (tests/_gallery.py)."""

import importlib.util
import sys
from pathlib import Path

CORE_TESTS = Path(__file__).resolve().parents[3] / "tests"
if str(CORE_TESTS) not in sys.path:
    sys.path.insert(0, str(CORE_TESTS))

collect_ignore_glob = [] if importlib.util.find_spec("pymetrix_fiscal") is not None else ["test_*.py"]
