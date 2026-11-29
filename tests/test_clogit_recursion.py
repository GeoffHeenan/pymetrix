"""The panel (Chamberlain) logit's recursion in numpy: the same numbers as the pure-Python recursion it replaced (kept
here as the reference), to about 1e-12, on short and long groups, many groups at once, and fits that do not move."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, conditional_logit
from pymetrix.clogit import _group_terms, _recursion, conditional_loglike


def _reference(X, k, beta):
    """The recursion as it was (pymetrix 0.1): Howard's, one observation and one subset size at a time, rescaled."""
    n, p = X.shape
    eta = X @ beta
    shift = eta.max() if k == 1 else np.sort(eta)[-k:].mean()
    e = np.exp(eta - shift)
    if k == 1:
        s = e.sum()
        w = e / s
        g = w @ X
        return float(np.log(s) + shift), g, (X * w[:, None]).T @ X - np.outer(g, g)
    f = np.zeros(k + 1)
    f[0] = 1.0
    G = np.zeros((k + 1, p))
    Hh = np.zeros((k + 1, p, p))
    logscale = 0.0
    for t in range(n):
        x = X[t]
        xx = np.outer(x, x)
        for j in range(min(t + 1, k), 0, -1):
            Hh[j] = Hh[j] + e[t] * (Hh[j - 1] + np.outer(x, G[j - 1]) + np.outer(G[j - 1], x) + xx * f[j - 1])
            G[j] = G[j] + e[t] * (G[j - 1] + x * f[j - 1])
            f[j] = f[j] + e[t] * f[j - 1]
        m = np.abs(f).max()
        if m > 1e200 or m < 1e-200:
            f, G, Hh = f / m, G / m, Hh / m
            logscale += np.log(m)
    g = G[k] / f[k]
    return float(np.log(f[k]) + logscale + k * shift), g, Hh[k] / f[k] - np.outer(g, g)


def _close(a, b, tol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.max(np.abs(a - b)) <= tol * max(1.0, np.max(np.abs(b)))


@pytest.mark.parametrize("n,k", [(2, 1), (5, 2), (9, 8), (30, 15), (150, 40), (300, 150)])
def test_one_group_matches_the_old_recursion(n, k):
    rng = np.random.default_rng(n + k)
    X, beta = rng.normal(size=(n, 3)), np.array([0.6, -0.4, 0.25])
    new, old = _group_terms(X, k, beta), _reference(X, k, beta)
    for a, b in zip(new, old):
        assert _close(a, b)


def test_many_groups_of_different_lengths_at_once():
    """Groups padded to a common length and run together give each group's own numbers; a small chunk size (many
    chunks) changes nothing."""
    import pymetrix.clogit as cl

    rng = np.random.default_rng(3)
    Xs, ks = [], []
    for n in (3, 7, 60, 4, 200, 25, 2):
        Xs.append(rng.normal(size=(n, 2)) * 2)
        ks.append(int(rng.integers(2, n)) if n > 2 else 2)
    ks = np.array(ks)
    beta = np.array([0.3, -0.7])
    L, G, H = _recursion(Xs, ks, beta)
    for i, (X, k) in enumerate(zip(Xs, ks)):
        ref = _reference(X, int(k), beta)
        assert _close(L[i], ref[0]) and _close(G[i], ref[1]) and _close(H[i], ref[2])
    old = cl._RECURSION_CELLS
    try:
        cl._RECURSION_CELLS = 10
        L2, G2, H2 = _recursion(Xs, ks, beta)
    finally:
        cl._RECURSION_CELLS = old
    assert np.allclose(L2, L, rtol=0, atol=1e-13) and np.allclose(G2, G, rtol=0, atol=1e-13) and np.allclose(H2, H, rtol=0, atol=1e-13)


def test_extreme_index_values_do_not_overflow():
    rng = np.random.default_rng(0)
    X, beta = rng.normal(size=(80, 2)) * 60, np.array([0.7, -1.2])
    logden, g, H = _group_terms(X, 40, beta)
    ref = _reference(X, 40, beta)
    assert np.isfinite(logden) and np.all(np.isfinite(H))
    assert logden == pytest.approx(ref[0], rel=1e-12) and _close(g, ref[1], 1e-9)


def test_the_likelihood_and_a_fit_on_long_groups_do_not_move():
    """A panel of 25 units over 80 periods: at the fit's estimates the log likelihood, gradient and Hessian agree with
    the old recursion to about 1e-12, so the gradient is still zero there (the estimates are the old ones)."""
    rng = np.random.default_rng(11)
    units, T = 25, 80
    x = rng.normal(size=(units * T, 2))
    a = np.repeat(rng.normal(size=units), T)
    y = (rng.uniform(size=units * T) < 1 / (1 + np.exp(-(a + x @ [0.8, -0.5])))).astype(float)
    frame = pd.DataFrame({"id": np.repeat(range(units), T), "t": np.tile(range(T), units), "y": y, "x1": x[:, 0], "x2": x[:, 1]})
    fit = conditional_logit(Dataset.from_frame(frame, entity=["id", "t"]), "y", ["x1", "x2"], group="id")
    groups = [(g[["x1", "x2"]].to_numpy(), g["y"].to_numpy()) for _, g in frame.groupby("id") if 0 < g["y"].sum() < T]
    beta = np.asarray(fit.values)
    parts = [_reference(X, int(yy.sum()), beta) for X, yy in groups]
    ll_old = sum(float(yy @ X @ beta) - lg for (X, yy), (lg, _, _) in zip(groups, parts))
    grad_old = sum(yy @ X - g for (X, yy), (_, g, _) in zip(groups, parts))
    hess_old = -sum(h for _, _, h in parts)
    ll, grad, hess, _ = conditional_loglike(beta, groups)
    assert ll == pytest.approx(ll_old, rel=1e-12) and fit.loglike == pytest.approx(ll_old, rel=1e-12)
    assert _close(grad, grad_old, 1e-10) and np.max(np.abs(grad_old)) < 1e-7
    assert _close(hess, hess_old)
    assert np.allclose(fit.cov, np.linalg.inv(-hess_old), rtol=1e-10, atol=0)
