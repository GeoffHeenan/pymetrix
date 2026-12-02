"""The R plugin's tests: skipped where the plugin is not installed or on the path (the core-only run)."""

import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("pymetrix_r") is not None else ["test_*.py"]
