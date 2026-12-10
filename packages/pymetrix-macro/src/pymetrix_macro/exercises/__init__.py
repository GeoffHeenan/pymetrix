"""The plugin's exercise packs (``pymetrix.exercises``; Help → Exercises… in the app): ``mvf-lab``, the multivariate
filter's teaching lab (docs/design/multivariate-filter.md, section 11). Its data are simulated
(``scripts/make_mvf_lab_data.py``), a fictional country's."""

from __future__ import annotations

from importlib.resources import files
from typing import Any

__all__ = ["mvf_lab"]


def mvf_lab() -> Any:
    """The folder of the multivariate filter's lab, for the entry-point group ``pymetrix.exercises``."""
    return files(__package__) / "mvf-lab"
