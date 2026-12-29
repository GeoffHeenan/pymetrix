"""``pymetrix.estimation.quantile.quantile_lp`` (the exact quantile regression, solved by HiGHS as the primal linear
programme in 2n + k variables) against the dual programme (n variables in [0, 1], k equality constraints), whose
constraints' marginals are the coefficients: python scripts/perf/quantile_lp_check.py

Report item Q1 in docs/design/speed-report.md. Where the quantile regression's solution is not unique (ties, very
small samples), the two can return different minimisers with the same objective: compare objectives as well as
coefficients before adopting it.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import optimize

from pymetrix.estimation.quantile import quantile_lp


def dual_lp(y: np.ndarray, X: np.ndarray, q: float) -> tuple[np.ndarray, float]:
    res = optimize.linprog(-y, A_eq=X.T, b_eq=(1 - q) * X.sum(axis=0), bounds=[(0, 1)] * len(y), method="highs")
    b = -res.eqlin.marginals
    r = y - X @ b
    return b, float(np.sum(r * (q - (r < 0))))


def main() -> None:
    rng = np.random.default_rng(0)
    for n in (200, 1000, 4000, 10000):
        X = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
        y = X @ [1.0, 0.5, 0.0, 0.2] + rng.standard_t(5, n)
        for q in (0.05, 0.5):
            start = time.perf_counter()
            b0, f0 = quantile_lp(y, X, q)
            t0 = time.perf_counter() - start
            start = time.perf_counter()
            b1, f1 = dual_lp(y, X, q)
            t1 = time.perf_counter() - start
            print(f"n={n:6d} q={q}: primal {t0:7.3f} s, dual {t1:7.3f} s ({t0 / t1:5.1f}x); "
                  f"max |coef diff| {np.max(np.abs(b1 - b0)):.1e}, objective diff {abs(f1 - f0) / max(abs(f0), 1):.1e} (relative)")


if __name__ == "__main__":
    main()
