"""``pymetrix.tvpvar.ffbs`` (the forward-filter, backward-sampler behind TVPVAR and BVARSV) against two candidate
rewrites, for draws and speed: python scripts/perf/ffbs_check.py

- ``ffbs_scalar``: one state and one observation (the stochastic-volatility steps): the same recursions in Python
  floats, without 1 x 1 matrix calls; the backward pass's normals drawn in one call, which gives the same stream;
- ``ffbs_batched``: any size: the backward pass's gains and Cholesky factors, which do not depend on the draws,
  computed for all periods in one stacked call each, leaving only the mean in the loop.

Both must give exactly the draws ``ffbs`` gives from the same generator. Report item S1 in docs/design/speed-report.md.
"""

from __future__ import annotations

import math
import time

import numpy as np

from pymetrix.tvpvar import KSC_VARIANCES, ffbs


def ffbs_scalar(y, Z, H, Q, a0, P0, rng, c=None):
    T = len(y)
    y, z, h, q = y[:, 0], Z[:, 0, 0], H[:, 0, 0], float(Q[0, 0])
    cc = np.zeros(T) if c is None else np.asarray(c, float).reshape(T)
    a, P = float(a0[0]), float(P0[0, 0])
    a_f, P_f = np.empty(T), np.empty(T)
    for t in range(T):
        P = P + q
        zt = z[t]
        F = zt * P * zt + h[t]
        K = (zt * P) / F
        a = a + K * (y[t] - zt * a - cc[t])
        P = P - K * zt * P
        a_f[t], P_f[t] = a, P
    out = np.empty(T)
    out[-1] = a_f[-1] + math.sqrt(max(P_f[-1], 0)) * rng.standard_normal(1)[0]
    e = rng.standard_normal(T - 1)
    for i, t in enumerate(range(T - 2, -1, -1)):
        G = P_f[t] / (P_f[t] + q)
        out[t] = a_f[t] + G * (out[t + 1] - a_f[t]) + math.sqrt(P_f[t] - G * P_f[t] + 1e-12) * e[i]
    return out[:, None]


def ffbs_batched(y, Z, H, Q, a0, P0, rng, c=None):
    T, k = len(y), len(a0)
    a_f, P_f = np.empty((T, k)), np.empty((T, k, k))
    a, P = a0.astype(float), P0.astype(float)
    for t in range(T):
        P = P + Q
        Zt = Z[t]
        F = Zt @ P @ Zt.T + H[t]
        Kg = np.linalg.solve(F, Zt @ P).T
        a = a + Kg @ (y[t] - Zt @ a - (0.0 if c is None else c[t]))
        P = P - Kg @ Zt @ P
        P = (P + P.T) / 2
        a_f[t], P_f[t] = a, P
    out = np.empty((T, k))
    out[-1] = rng.multivariate_normal(a_f[-1], P_f[-1], method="cholesky")
    G = np.swapaxes(np.linalg.solve(P_f[:-1] + Q, P_f[:-1]), 1, 2)
    cov = P_f[:-1] - G @ P_f[:-1]
    L = np.linalg.cholesky((cov + np.swapaxes(cov, 1, 2)) / 2 + 1e-12 * np.eye(k))
    for t in range(T - 2, -1, -1):
        out[t] = a_f[t] + G[t] @ (out[t + 1] - a_f[t]) + L[t] @ rng.standard_normal(k)
    return out


def per_call(f, args, n) -> float:
    start = time.perf_counter()
    for _ in range(n):
        f(*args, np.random.default_rng(1))
    return (time.perf_counter() - start) / n * 1e3


def main() -> None:
    rng = np.random.default_rng(0)
    T = 200
    sv = (rng.normal(size=(T, 1)), np.full((T, 1, 1), 2.0), KSC_VARIANCES[rng.integers(0, 7, T)][:, None, None],
          np.array([[0.05]]), np.zeros(1), 10 * np.eye(1))
    n, k = 3, 21  # a three-variable VAR(2)'s coefficients with constants
    tvp = (rng.normal(size=(T, n)), 0.3 * rng.normal(size=(T, n, k)), np.repeat(np.eye(n)[None], T, 0), 1e-3 * np.eye(k),
           np.zeros(k), np.eye(k))
    for label, args, fast in (("one state (volatility)", sv, ffbs_scalar), ("21 states (coefficients)", tvp, ffbs_batched)):
        a, b = ffbs(*args, np.random.default_rng(5)), fast(*args, np.random.default_rng(5))
        assert np.array_equal(a, b), f"{label}: draws differ by {np.max(np.abs(a - b))}"
        print(f"{label}: ffbs {per_call(ffbs, args, 50):.2f} ms, {fast.__name__} {per_call(fast, args, 50):.2f} ms per call; "
              "draws identical")


if __name__ == "__main__":
    main()
