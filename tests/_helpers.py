"""Small assertions shared by the tests (imported as ``from _helpers import ...``, like _gallery)."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Parallel runs (workers=) draw the same random numbers as serial ones, but each process does its own floating-point
# arithmetic: on macOS (Accelerate's BLAS) a refit, likelihood or solve in another process can differ from the same
# one in this process in the last bits. 1e-9 relative is far above that rounding and far below any real difference.
ROUNDING_RTOL = 1e-9
ROUNDING_ATOL = 1e-12


def assert_close_to_rounding(actual, expected, *, rtol: float = ROUNDING_RTOL, atol: float = ROUNDING_ATOL) -> None:
    """``actual`` equals ``expected`` up to floating-point rounding: for a result computed in other processes
    (``workers=``) against the same result computed here. Arrays, numbers, Series and DataFrames (labels and shape
    exactly, values to rounding). NaNs must match NaNs."""
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=rtol, atol=atol)
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(actual, expected, check_exact=False, rtol=rtol, atol=atol)
    else:
        actual, expected = np.asarray(actual), np.asarray(expected)
        assert actual.shape == expected.shape, f"shapes differ: {actual.shape} vs {expected.shape}"
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
