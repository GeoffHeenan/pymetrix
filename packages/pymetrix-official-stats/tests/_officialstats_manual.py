"""Reading the transcribed CPI Manual tables (tests/fixtures) and comparing to the digits printed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIXTURES = Path(__file__).parent / "fixtures"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul"]


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name, comment="#", dtype={"code": str, "parent": str}, keep_default_na=False,
                       na_values=[""], **kw)


def periods(labels) -> list[str]:
    """Month names as periods of one (arbitrary) year, so the engine sees periods."""
    return [f"2020-{MONTHS.index(m) + 1:02d}" for m in labels]


def assert_printed(computed, printed, decimals: int, what: str = "", inputs: int | None = None) -> None:
    """``computed`` rounds to ``printed`` at the ``decimals`` printed: within half a unit of the last digit. When
    ``computed`` is a weighted mean of inputs themselves printed to ``inputs`` decimals (the Manual computed from the
    unrounded ones), their rounding is allowed for too: half a unit of their last digit more."""
    computed, printed = np.asarray(computed, dtype=float), np.asarray(printed, dtype=float)
    half = 0.5 * 10.0 ** (-decimals) + (0.5 * 10.0 ** (-inputs) if inputs is not None else 0.0) + 1e-9
    bad = np.abs(computed - printed) > half
    assert not bad.any(), f"{what}: computed {np.round(computed, decimals + 2)} against printed {printed}"
