"""Weak-instrument-robust inference: the Anderson-Rubin test and set with every covariance, Moreira's conditional
likelihood ratio test and set, found without a grid (estimation.weak_iv_robust), on fits and as functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from pymetrix import (
    GMM,
    IV,
    Dataset,
    Equation,
    anderson_rubin,
    anderson_rubin_set,
    conditional_lr,
    conditional_lr_set,
)
from pymetrix.errors import SpecificationError
from pymetrix.estimation import Cluster
from pymetrix.estimation import weak_iv_robust as wr
from pymetrix.estimation.fitted import weak_instrument_cautions


def _sim(n=240, seed=11):
    """Heteroskedastic, a quarterly time series with 8-quarter clusters (g); written to CSV for R's check."""
    rng = np.random.default_rng(seed)
    z1, z2, w = rng.normal(size=(3, n))
    g = np.repeat(np.arange(n // 8), 8)
    v = rng.normal(size=n)
    u = 0.7 * v + rng.normal(size=n) * (0.5 + np.abs(z1))
    x = 0.25 * z1 + 0.15 * z2 + 0.5 * w + v
    y = 1.0 + 0.8 * x - 0.4 * w + u
    frame = pd.DataFrame({"y": y, "x": x, "w": w, "z1": z1, "z2": z2, "g": g},
                         index=pd.period_range("1960Q1", periods=n, freq="Q"))
    return Dataset.from_frame(frame)


def _cross(n=500, pi=(0.3, 0.2), seed=4, rho=0.8, direct=None, beta=1.0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, len(pi)))
    w = rng.normal(size=n)
    v = rng.normal(size=n)
    u = rho * v + np.sqrt(1 - rho**2) * rng.normal(size=n)
    x = Z @ np.asarray(pi) + 0.4 * w + v
    y = 0.5 + beta * x + 0.3 * w + (0 if direct is None else Z @ np.asarray(direct)) + u
    cols = {f"z{i + 1}": Z[:, i] for i in range(len(pi))}
    return Dataset.from_frame(pd.DataFrame({"id": range(n), "y": y, "x": x, "w": w, **cols}), entity="id")


SIM = _sim()
EQ = Equation("y ~ x + w")
Z2 = ["z1", "z2"]

# R 4 with sandwich: lm(y - b0 * x ~ w + z1 + z2) on the data of _sim() (written out with to_csv), the Wald statistic
# of z1 and z2 with vcovHC(type = "HC1"), "HC0", "HC3", vcovCL(cluster = ~g, type = "HC1") and
# NeweyWest(lag = 4, prewhite = FALSE, adjust = TRUE); classic: anova(lm(y - b0 * x ~ w), that)'s F.
R_SANDWICH = {
    0.0: {"classic": 1.749320194725, "white": 1.986104848865, "hc0": 2.019767642914, "hc3": 1.871349865990,
          "cluster": 2.193169206713, "hac": 1.923800645435},
    0.8: {"classic": 0.290651099671, "white": 0.367183566023, "hc0": 0.373407016294, "hc3": 0.346670317670,
          "cluster": 0.435474961731, "hac": 0.369277505126},
    2.0: {"classic": 2.067262988856, "white": 3.031111588307, "hc0": 3.082486360991, "hc3": 2.887783602051,
          "cluster": 3.507611645798, "hac": 3.127877660117},
}


def _cov(name):
    return Cluster("g") if name == "cluster" else name


@pytest.mark.reference("anderson_rubin", ref="R sandwich (vcovHC HC0/HC1/HC3, vcovCL, NeweyWest), recorded output",
                       what="Anderson-Rubin statistic with classic, robust, clustered and HAC covariances", tol="1e-9")
def test_the_robust_anderson_rubin_statistic_matches_r_sandwich():
    for b0, row in R_SANDWICH.items():
        for name, expected in row.items():
            ar = anderson_rubin(EQ, SIM, "x", Z2, b0, cov=_cov(name), hac_lags=4)
            assert ar.statistic == pytest.approx(expected, rel=1e-9), (b0, name)
            k = 2
            p = stats.f.sf(expected, k, 240 - 4) if name == "classic" else stats.chi2.sf(expected, k)
            assert ar.p_value == pytest.approx(p, rel=1e-8)


def _statsmodels_wald(data, b, cov):
    """The Anderson-Rubin statistic computed with statsmodels, independently of pymetrix's covariances."""
    f = data.frame
    yy = f["y"] - b * f["x"]
    R = sm.add_constant(f[["w", "z1", "z2"]])
    kw = {"classic": ("nonrobust", {}), "white": ("HC1", {}), "hc0": ("HC0", {}), "hc3": ("HC3", {}),
          "cluster": ("cluster", {"groups": f["g"].to_numpy()}), "hac": ("HAC", {"maxlags": 4, "use_correction": True})}[cov]
    res = sm.OLS(yy.to_numpy(), R.to_numpy()).fit(cov_type=kw[0], cov_kwds=kw[1] or None)
    g = res.params[2:]
    V = res.cov_params()[2:, 2:]
    wald = float(g @ np.linalg.solve(V, g))
    return wald / 2 if cov == "classic" else wald


@pytest.mark.reference("anderson_rubin_set", ref="statsmodels OLS Wald tests at the set's ends (each covariance)",
                       what="confidence set ends: the test rejects exactly there", tol="1e-7")
@pytest.mark.parametrize("cov", ["classic", "white", "hc0", "hc3", "cluster", "hac"])
def test_the_set_ends_are_where_the_test_rejects(cov):
    s = anderson_rubin_set(EQ, SIM, "x", Z2, cov=_cov(cov), hac_lags=4)
    assert s.kind == "interval" and 0.8 in s
    crit = stats.f.isf(0.05, 2, 236) if cov == "classic" else stats.chi2.isf(0.05, 2)
    for end in s.intervals[0]:
        assert _statsmodels_wald(SIM, end, cov) == pytest.approx(crit, rel=1e-7)
    lo, hi = s.intervals[0]
    for inside in np.linspace(lo, hi, 7)[1:-1]:
        assert _statsmodels_wald(SIM, inside, cov) < crit
    for outside in (lo - 0.05, hi + 0.05):
        assert _statsmodels_wald(SIM, outside, cov) > crit


def _quadratic_set(data, instruments, alpha):
    """The classic Anderson-Rubin set from first principles: F(b) <= c is (y - b x)'(P - kappa M)(y - b x) <= 0 with
    everything partialled on [1, w], kappa = k c / (n - 2 - k), a quadratic inequality in b solved by its roots."""
    f = data.frame
    n, k = len(f), len(instruments)
    W = np.column_stack([np.ones(n), f["w"]])
    Mw = np.eye(n) - W @ np.linalg.pinv(W)
    Z = Mw @ f[instruments].to_numpy()
    P = Z @ np.linalg.pinv(Z)
    M = Mw - P
    y, x = Mw @ f["y"].to_numpy(), Mw @ f["x"].to_numpy()
    kappa = k * stats.f.isf(alpha, k, n - 2 - k) / (n - 2 - k)
    A = P - kappa * M
    a, b, c = x @ A @ x, -2 * x @ A @ y, y @ A @ y  # a b^2 + b b + c <= 0
    disc = b * b - 4 * a * c
    if disc < 0:
        return "whole line" if a < 0 else "empty", ()
    r = sorted([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
    return ("interval" if a > 0 else "two rays"), tuple(r)


@pytest.mark.reference("anderson_rubin_set", ref="closed form (the classic set as a quadratic inequality, by hand)",
                       what="confidence set ends and shape", tol="1e-9")
@pytest.mark.parametrize("pi, direct, shape", [((0.3, 0.2), (0, 0), "interval"), ((0.06, 0.04), (0, 0), "two rays"),
                                               ((0.0, 0.0), (0, 0), "whole line"), ((1.0, 1.0), (0.6, -0.6), "empty")])
def test_the_four_shapes_as_by_hand(pi, direct, shape):
    data = _cross(pi=pi, direct=direct, seed=7)
    s = anderson_rubin_set(EQ, data, "x", Z2)
    kind, roots = _quadratic_set(data, Z2, 0.05)
    assert s.kind == kind == shape
    if shape == "interval":
        np.testing.assert_allclose(s.intervals[0], roots, rtol=1e-9)
    elif shape == "two rays":
        assert s.intervals[0][0] == -np.inf and s.intervals[1][1] == np.inf
        np.testing.assert_allclose([s.intervals[0][1], s.intervals[1][0]], roots, rtol=1e-9)
    elif shape == "whole line":
        assert s.intervals == ((-np.inf, np.inf),) and 1e9 in s and "whole line" in s.text()
    else:
        assert s.empty and s.text().startswith("empty") and "over-identifying" in s.describe()


def test_the_set_is_written_honestly():
    two = wr.ConfidenceSet("x", ((-np.inf, -1.5), (0.25, np.inf)), 0.95, "Anderson-Rubin")
    assert two.kind == "two rays" and not two.bounded and two.text() == "(-∞, -1.5] ∪ [0.25, ∞)"
    assert -2 in two and 0 not in two and 1e12 in two
    assert "large values" in two.describe()
    table = two.table()
    assert table.rows[0][0] == -np.inf and table.rows[1][1] == np.inf
    union = wr.ConfidenceSet("x", ((-3.0, -2.0), (1.0, 2.0)), 0.9, "Anderson-Rubin")
    assert union.kind == "union" and union.bounded


def test_one_instrument_and_a_robust_covariance_is_still_one_quadratic():
    data = _cross(pi=(0.12,), seed=2)
    for cov in ("white", "hc3", "classic"):
        s = anderson_rubin_set(EQ, data, "x", ["z1"], cov=cov)
        crit = stats.f.isf(0.05, 1, 497) if cov == "classic" else stats.chi2.isf(0.05, 1)
        for lo, hi in s.intervals:
            for end in (lo, hi):
                if np.isfinite(end):
                    assert anderson_rubin(EQ, data, "x", ["z1"], end, cov=cov).statistic == pytest.approx(crit, rel=1e-8)


@pytest.mark.reference("anderson_rubin_set", "conditional_lr_set", ref="linearmodels IVLIML (kappa and the estimate)",
                       what="the Anderson-Rubin F's minimum and where it is; the CLR set holds LIML", tol="1e-6")
def test_the_anderson_rubin_minimum_is_liml():
    pytest.importorskip("linearmodels")
    from pymetrix import LIML

    data = _cross(pi=(0.15, 0.1), seed=9, direct=(0.05, 0.0))
    fit = EQ.fit(data, method=LIML(endog=["x"], instruments=Z2))
    s = fit.extra["weak_iv_robust"]
    grid = np.linspace(fit.params["x"] - 0.3, fit.params["x"] + 0.3, 2001)
    F = np.array([wr.ar_test(s, b)[0] for b in grid])
    from scipy.optimize import minimize_scalar

    best = minimize_scalar(lambda b: wr.ar_test(s, b)[0], bracket=(grid[F.argmin() - 1], grid[F.argmin()], grid[F.argmin() + 1]))
    assert best.x == pytest.approx(fit.params["x"], rel=1e-6, abs=1e-8)
    n, L, k = 500, 4, 2
    assert best.fun == pytest.approx((fit.stats["kappa"] - 1) * (n - L) / k, rel=1e-6)
    assert fit.params["x"] in fit.weak_iv_robust().clr


@pytest.mark.reference("conditional_lr", ref="recovery from simulation (Monte Carlo of LR given T'T)",
                       what="conditional p-value", tol="0.002")
def test_the_clr_p_value_against_simulation():
    rng = np.random.default_rng(5)
    for k, qt, m in [(2, 0.5, 6.0), (3, 2.0, 5.0), (5, 10.0, 4.5)]:
        q1, qk = rng.chisquare(1, 2_000_000), rng.chisquare(k - 1, 2_000_000)
        lr = 0.5 * (q1 + qk - qt + np.sqrt((q1 + qk + qt) ** 2 - 4 * qk * qt))
        assert wr.clr_pvalue(m, qt, k) == pytest.approx((lr > m).mean(), abs=0.002)
    # the critical value runs from chi-squared(k)'s (no information) to chi-squared(1)'s (strong instruments)
    assert wr.clr_critical(0.0, 4) == pytest.approx(stats.chi2.isf(0.05, 4), rel=1e-7)
    assert wr.clr_critical(1e7, 4) == pytest.approx(stats.chi2.isf(0.05, 1), rel=1e-4)
    assert wr.clr_pvalue(3.0, 7.0, 1) == pytest.approx(stats.chi2.sf(3.0, 1))


@pytest.mark.reference("conditional_lr", "conditional_lr_set",
                       ref="hand calculation (S and T from the reduced form; Moreira's LR)",
                       what="LR, T'T and the set's ends", tol="1e-8")
def test_the_clr_statistic_and_set_by_hand():
    data = _cross(pi=(0.12, 0.08, 0.05), seed=3)
    names = ["z1", "z2", "z3"]
    f = data.frame
    n, k = len(f), 3
    W = np.column_stack([np.ones(n), f["w"]])
    Mw = np.eye(n) - W @ np.linalg.pinv(W)
    Z = Mw @ f[names].to_numpy()
    Y = Mw @ f[["y", "x"]].to_numpy()
    Pi = np.linalg.lstsq(Z, Y, rcond=None)[0]
    E = Y - Z @ Pi
    Omega = E.T @ E / (n - 2 - k)
    ZZ = Z.T @ Z
    root = np.linalg.cholesky(ZZ).T  # any square root: S'S, T'T and S'T do not depend on it

    def lr(b):
        b0, a0 = np.array([1, -b]), np.array([b, 1])
        S = root @ Pi @ b0 / np.sqrt(b0 @ Omega @ b0)
        Oi = np.linalg.inv(Omega)
        T = root @ Pi @ Oi @ a0 / np.sqrt(a0 @ Oi @ a0)
        qs, qt, qst = S @ S, T @ T, S @ T
        return 0.5 * (qs - qt + np.sqrt((qs + qt) ** 2 - 4 * (qs * qt - qst**2))), qt

    for b in (0.0, 1.0, 2.5):
        t = conditional_lr(EQ, data, "x", names, b)
        LR, QT = lr(b)
        assert t.statistic == pytest.approx(LR, rel=1e-8) and t.details["QT"] == pytest.approx(QT, rel=1e-8)
        assert t.p_value == pytest.approx(wr.clr_pvalue(LR, QT, k), rel=1e-8)
    s = conditional_lr_set(EQ, data, "x", names)
    for lo, hi in s.intervals:
        for end in (lo, hi):
            if np.isfinite(end):
                assert wr.clr_pvalue(*lr(end), k) == pytest.approx(0.05, abs=1e-7)
    probe = np.linspace(-5, 8, 131)
    inside = np.array([wr.clr_pvalue(*lr(b), k) > 0.05 for b in probe])
    assert (inside == np.array([b in s for b in probe])).all()


def test_with_one_instrument_clr_is_the_chi_squared_anderson_rubin():
    data = _cross(pi=(0.1,), seed=8)
    clr = conditional_lr_set(EQ, data, "x", ["z1"])
    t = conditional_lr(EQ, data, "x", ["z1"], 0.0)
    ar = anderson_rubin(EQ, data, "x", ["z1"], 0.0)
    assert t.details["Anderson-Rubin (S'S/k)"] == pytest.approx(t.statistic, rel=1e-10)
    # S'S uses Omega with n - c - k degrees of freedom, as the F does: the same statistic, a chi-squared reference
    assert t.statistic == pytest.approx(ar.statistic, rel=1e-10)
    assert t.p_value == pytest.approx(stats.chi2.sf(ar.statistic, 1), rel=1e-10)
    assert clr.kind in ("interval", "two rays", "whole line")


def test_anderson_rubin_and_clr_keep_their_size_with_weak_instruments():
    rejects_ar = rejects_clr = 0
    trials = 300
    for seed in range(trials):
        rng = np.random.default_rng(1000 + seed)
        n = 200
        Z = rng.normal(size=(n, 3))
        v = rng.normal(size=n)
        x = Z @ np.array([0.05, 0.03, 0.0]) + v
        y = 1.0 + 0.5 * x + 0.9 * v + np.sqrt(1 - 0.81) * rng.normal(size=n)
        s = wr.statistics(y, x, Z, np.ones((n, 1)))
        rejects_ar += wr.ar_test(s, 0.5)[1] < 0.05
        rejects_clr += wr.clr_test(s, 0.5)["p-value"] < 0.05
    assert rejects_ar / trials == pytest.approx(0.05, abs=0.03)
    assert rejects_clr / trials == pytest.approx(0.05, abs=0.03)


def test_fits_carry_the_sets_and_say_them_when_weak():
    weak = _cross(pi=(0.06, 0.04), seed=12)
    fit = EQ.fit(weak, method=IV(endog=["x"], instruments=Z2))
    assert weak_instrument_cautions(fit)
    robust = fit.weak_iv_robust()
    np.testing.assert_allclose(robust.ar.intervals, anderson_rubin_set(EQ, weak, "x", Z2).intervals, rtol=1e-10)
    np.testing.assert_allclose(robust.clr.intervals, conditional_lr_set(EQ, weak, "x", Z2).intervals, rtol=1e-8)
    notes = fit.summary().notes
    at = notes.index(next(n for n in notes if n.startswith("Weak-instrument-robust inference (95%")))
    assert notes[at + 1].startswith("  Anderson-Rubin set for x: ")
    assert any(n.startswith("  Conditional LR set (Moreira) for x: ") for n in notes)
    assert "conditional_lr_set" in notes[0] and notes[0].startswith("Weak instruments: ")
    strong = EQ.fit(_cross(pi=(1.0, 0.8), seed=12), method=IV(endog=["x"], instruments=Z2))
    assert not any("Weak-instrument-robust" in n for n in strong.summary().notes)
    assert strong.weak_iv_robust().ar.kind == "interval"  # on request, whatever the strength
    # a robust fit: Anderson-Rubin with its covariance, no CLR (homoskedastic only), said
    hac = EQ.fit(SIM, method=IV(endog=["x"], instruments=Z2, cov="hac", hac_lags=4)).weak_iv_robust(alpha=0.1)
    np.testing.assert_allclose(hac.ar.intervals, anderson_rubin_set(EQ, SIM, "x", Z2, alpha=0.1, cov="hac", hac_lags=4).intervals,
                               rtol=1e-10)
    assert hac.clr is None and any("homoskedastic errors only" in line for line in hac.lines())
    assert hac.level == pytest.approx(0.9) and "HAC" in hac.covariance
    # GMM: its excluded instruments and White S
    g = EQ.fit(weak, method=GMM(instruments=["w", *Z2])).weak_iv_robust()
    np.testing.assert_allclose(g.ar.intervals, anderson_rubin_set(EQ, weak, "x", Z2, cov="white").intervals, rtol=1e-10)


def test_several_endogenous_regressors_are_refused_with_the_reason():
    rng = np.random.default_rng(1)
    n = 300
    f = pd.DataFrame(rng.normal(size=(n, 5)), columns=["x1", "x2", "z1", "z2", "z3"])
    f["y"] = f["x1"] + f["x2"] + rng.normal(size=n)
    f["id"] = range(n)
    data = Dataset.from_frame(f, entity="id")
    fit = Equation("y ~ x1 + x2").fit(data, method=IV(endog=["x1", "x2"], instruments=["z1", "z2", "z3"]))
    with pytest.raises(SpecificationError, match="one endogenous regressor"):
        fit.weak_iv_robust()
    with pytest.raises(SpecificationError, match="unknown covariance"):
        anderson_rubin(EQ, SIM, "x", Z2, 0.0, cov="nonsense")
