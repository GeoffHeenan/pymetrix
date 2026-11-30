"""The bootstrap of single equations and local projections (pymetrix.bootstrap; docs/design/bootstrap.md, phase 2).

- Pairs, residual and wild draws of an OLS fit equal hand-written loops (1e-12); on a large sample the pairs bootstrap's
  standard errors are close to White's and the residual bootstrap's to the classic ones.
- Under heteroskedasticity the wild bootstrap's intervals cover far better than the residual bootstrap's.
- Local projections: bootstrap bands of every kind, the report on the result, its provenance, notes and view; coverage
  near nominal on a simple AR(1); the analytic bands are unchanged, bit for bit, by default.
- The dialogs record Bootstrap(...) only when asked and replay; the old pymetrix.simulation.Bootstrap is a deprecated
  alias, and settings saved with it are read."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import OLS, Bootstrap, Dataset, Equation, LocalProjection
from pymetrix.bootstrap import BootstrapReport, CoefficientBootstrap, wild_multipliers
from pymetrix.errors import PyMetrixError, SpecificationError


def _cross_section(rng, n, hetero=False):
    x = rng.standard_normal(n)
    scale = np.abs(x) ** 1.5 if hetero else 1.0
    y = 1 + 0.5 * x + scale * rng.standard_normal(n)
    return Dataset.from_frame(pd.DataFrame({"i": np.arange(n), "y": y, "x": x}), entity="i")


@pytest.fixture(scope="module")
def fit():
    return Equation("y ~ x").fit(_cross_section(np.random.default_rng(3), 60, hetero=True), method=OLS(cov="white"))


@pytest.fixture(scope="module")
def macro():
    return Dataset.example("sample_macro")


# single equations: the draws against hand loops


def _arrays(fit):
    X = fit.design.to_numpy()
    b = fit.params.values
    return X, X @ b, fit.resid.to_numpy()


@pytest.mark.parametrize("kind", ["pairs", "residual", "wild"])
def test_draws_equal_a_hand_loop(fit, kind):
    boot = fit.bootstrap(kind, draws=50, seed=11)
    X, Xb, u = _arrays(fit)
    n = len(u)
    rng = np.random.default_rng(11)
    by_hand = []
    for _ in range(50):
        if kind == "pairs":
            i = rng.integers(0, n, n)
            Xs, ys = X[i], (Xb + u)[i]
        elif kind == "residual":
            Xs, ys = X, Xb + (u - u.mean())[rng.integers(0, n, n)]
        else:
            Xs, ys = X, Xb + u * wild_multipliers(rng, n, "rademacher")
        by_hand.append(np.linalg.lstsq(Xs, ys, rcond=None)[0])
    assert np.allclose(boot.draws, np.array(by_hand), atol=1e-12, rtol=0)
    assert boot.bootstrap.requested == boot.bootstrap.succeeded == 50 and boot.bootstrap.seed == 11
    assert boot.bootstrap.design == "fixed" and boot.bootstrap.kind == kind


def test_bootstrap_standard_errors_are_near_the_analytic_ones_on_a_large_sample():
    rng = np.random.default_rng(5)
    hetero = Equation("y ~ x").fit(_cross_section(rng, 2000, hetero=True), method=OLS(cov="white"))
    pairs = hetero.bootstrap("pairs", draws=400)
    assert np.allclose(pairs.bootstrap_se, hetero.params.se, rtol=0.12)  # White's (HC1) standard errors
    wild = hetero.bootstrap("wild", draws=400)
    assert np.allclose(wild.bootstrap_se, hetero.params.se, rtol=0.12)
    plain = Equation("y ~ x").fit(_cross_section(rng, 2000))
    residual = plain.bootstrap("residual", draws=400)
    assert np.allclose(residual.bootstrap_se, plain.params.se, rtol=0.12)  # the classic ones, under iid errors


def test_wild_covers_better_than_residual_under_heteroskedasticity():
    rng = np.random.default_rng(1)
    hits = {"residual": 0, "wild": 0}
    reps = 60
    for r in range(reps):
        f = Equation("y ~ x").fit(_cross_section(rng, 40, hetero=True), method=OLS(cov="white"))
        for kind in hits:
            b = f.bootstrap(kind, draws=149, seed=r, alpha=0.1)
            hits[kind] += b.percentile[0][1] <= 0.5 <= b.percentile[1][1]
    wild, residual = hits["wild"] / reps, hits["residual"] / reps
    assert wild > residual + 0.1 and wild > 0.6 and residual < 0.75  # nominal 90%; residual ignores the heteroskedasticity


def test_the_table_has_every_interval_and_the_report(fit):
    boot = fit.bootstrap(Bootstrap("block", block_length=4), draws=99)
    assert isinstance(boot, CoefficientBootstrap) and isinstance(boot.bootstrap, BootstrapReport)
    frame = boot.to_frame()
    assert list(frame.columns) == ["coef", "std err", "bootstrap se", "percentile lower (95%)", "percentile upper", "Hall lower",
                                   "Hall upper", "bootstrap-t lower", "bootstrap-t upper"]
    assert np.allclose(frame["Hall lower"], 2 * frame["coef"] - frame["percentile upper"])
    assert boot.bootstrap.block_length == 4 and "moving block bootstrap (blocks of 4)" in boot.table().notes[0]
    assert boot.provenance.method["bootstrap"]["kind"] == "block" and boot.provenance.seed == 0
    from pymetrix.views import view_sections

    assert [name for name, _ in view_sections(boot)][:2] == ["Bootstrap intervals", "Bootstrap"]
    blocks = fit.bootstrap(Bootstrap("pairs", block_length=5, block_type="stationary"), draws=20)
    assert "stationary blocks of 5 rows" in blocks.bootstrap.procedure


def test_what_cannot_be_bootstrapped_is_refused(fit, macro):
    with pytest.raises(SpecificationError, match="pairs, residual, wild, block"):
        fit.bootstrap("parametric", draws=10)
    with pytest.raises(SpecificationError, match="Kilian"):
        fit.bootstrap(Bootstrap("residual", bias_correct=True), draws=10)
    from pymetrix import Cluster

    hac = Equation("c ~ y").fit(macro, method=OLS(cov="hac")).bootstrap("block", draws=5)  # HAC is re-estimated in each draw
    assert hac.bootstrap.succeeded == 5
    data = _cross_section(np.random.default_rng(0), 30).derive(g="x > 0")
    with pytest.raises(PyMetrixError, match="clustered"):
        Equation("y ~ x").fit(data, method=OLS(cov=Cluster("g"))).bootstrap(draws=5)
    with pytest.raises(SpecificationError, match="alpha"):
        fit.bootstrap(alpha=1.5)


def test_failed_draws_are_counted_and_redrawn():
    rng = np.random.default_rng(2)
    n = 12
    d = Dataset.from_frame(pd.DataFrame({"i": np.arange(n), "y": rng.standard_normal(n), "x": rng.standard_normal(n),
                                         "z": (np.arange(n) == 0).astype(float)}), entity="i")
    f = Equation("y ~ x + z").fit(d)  # z is one observation: many pairs draws leave it out, a collinear regressor
    boot = f.bootstrap("pairs", draws=30)
    assert boot.bootstrap.failed > 0 and "collinear" in boot.bootstrap.messages[0]
    assert boot.bootstrap.redrawn == min(boot.bootstrap.failed, 30)


# local projections


def _lp_data(rng, T=150, rho=0.6):
    s, u = rng.standard_normal(T + 50), rng.standard_normal(T + 50)
    y = np.zeros(T + 50)
    for t in range(1, T + 50):
        y[t] = rho * y[t - 1] + s[t] + u[t]
    return Dataset.from_frame(pd.DataFrame({"y": y[50:], "s": s[50:]}, index=pd.period_range("1980Q1", periods=T, freq="Q")))


def test_local_projection_defaults_are_unchanged_bit_for_bit(macro):
    from scipy import stats

    lp = LocalProjection("100*log(y)", "100*dlog(g)", horizons=6, lags=2)
    a, b = lp.fit(macro), lp.fit(macro, bootstrap=None)
    assert a.bootstrap is None and a.irf.equals(b.irf)
    assert list(a.irf.columns) == ["nobs", "response", "se", "lower68", "upper68", "lower", "upper"]
    z68, z90 = stats.norm.ppf(0.84), stats.norm.ppf(0.95)
    for h, fit in enumerate(a.fits.values()):  # the analytic bands, as they were computed before
        i = list(fit.params.names).index("100*(log(g) - log(g[-1]))")
        coef, se = fit.params.values[i], fit.params.se[i]
        row = a.irf.loc[h]
        assert (row["response"], row["se"], row["lower68"], row["upper"]) == (coef, se, coef - z68 * se, coef + z90 * se)
    assert "bootstrap" not in a.table().notes[0] and len(a.table().notes) == 1


@pytest.mark.parametrize("kind", ["wild", "block", "pairs", "residual"])
def test_local_projection_bootstrap_bands_and_report(macro, kind):
    lp = LocalProjection("100*log(y)", "100*dlog(g)", horizons=4, lags=2, cov="white")
    analytic = lp.fit(macro)
    boot = lp.fit(macro, bootstrap=Bootstrap(kind, draws=60, seed=3))
    irf = boot.irf
    assert irf["response"].equals(analytic.irf["response"]) and irf["se"].equals(analytic.irf["se"])
    assert (irf["lower"] <= irf["lower68"]).all() and (irf["lower68"] <= irf["upper68"]).all() and (irf["upper68"] <= irf["upper"]).all()
    assert not np.allclose(irf["lower"], analytic.irf["lower"]) and (irf["bootstrap se"] > 0).all()
    report = boot.bootstrap
    assert (report.kind, report.requested, report.succeeded, report.seed, report.design) == (kind, 60, 60, 3, "fixed")
    assert report.coverage == pytest.approx(0.9)
    assert (report.block_length is not None) == (kind in ("block", "pairs"))  # pairs: blocks of periods by default
    assert boot.provenance.method["bootstrap"]["kind"] == kind and boot.provenance.method["type"] == "local projection"
    assert boot.table().notes[-1] == report.line and "from the bootstrap" in boot.table().notes[0]
    from pymetrix.views import view_sections

    assert "Bootstrap" in [name for name, _ in view_sections(boot)]


def test_local_projection_intervals_and_states(macro):
    lp = LocalProjection("100*log(y)", "100*dlog(g)", horizons=3, lags=2)
    pct = lp.fit(macro, bootstrap=Bootstrap("wild", draws=80))
    hall = lp.fit(macro, bootstrap=Bootstrap("wild", draws=80, interval="hall"))
    assert np.allclose(hall.irf["lower"], 2 * pct.irf["response"] - pct.irf["upper"])
    t = lp.fit(macro, bootstrap=Bootstrap("wild", draws=80, interval="studentized"))
    assert t.bootstrap.interval == "studentized" and np.all(t.irf["lower"] < t.irf["response"])
    state = LocalProjection("100*log(y)", "100*dlog(g)", horizons=2, lags=1, state="dlog(y) > 0.005").fit(macro, bootstrap="wild")
    assert {"state bootstrap se", "other bootstrap se"} <= set(state.irf.columns) and state.bootstrap.requested == 500
    with pytest.raises(SpecificationError, match="instruments"):
        LocalProjection("100*log(y)", "100*dlog(g)", horizons=2, instruments=["dlog(g)[-1]"]).fit(macro, bootstrap="wild")
    with pytest.raises(SpecificationError, match="studentized"):
        __import__("pymetrix").VAR(["gy", "gc"], lags=1).fit(macro.derive(gy="dlog(y)", gc="dlog(c)")).irf(
            4, draws=5, bootstrap=Bootstrap(interval="studentized"))


def test_local_projection_bootstrap_coverage_on_an_ar1():
    rng = np.random.default_rng(7)
    truth = 0.6 ** np.arange(5)
    covered = np.zeros(5)
    reps = 30
    for r in range(reps):
        lp = LocalProjection("y", "s", horizons=4, lags=1, cov="white").fit(_lp_data(rng), bootstrap=Bootstrap("wild", draws=99, seed=r))
        covered += (lp.irf["lower"].to_numpy() <= truth) & (truth <= lp.irf["upper"].to_numpy())
    rate = covered / reps
    assert 0.7 <= rate.mean() <= 1.0 and rate.min() >= 0.5  # nominal 90%, loose for 30 replications


# dialogs, steps and the old class


def test_the_dialogs_record_the_bootstrap_and_replay(macro):
    from pymetrix.commands import Session
    from pymetrix.commands.builtin import BootstrapIntervals, FitEquation
    from pymetrix.commands.projections import FitLocalProjection

    s = Session()
    s.objects["data"] = macro
    s.run(FitEquation("c ~ y", name="eq"))
    s.run(BootstrapIntervals("eq", "wild", draws=99, name="boot"))
    s.run(BootstrapIntervals("eq", "block", draws=50, block_length=6, name="blocks"))
    s.run(FitLocalProjection("100*log(y)", "100*dlog(g)", horizons=3, lags=2, name="plain"))
    s.run(FitLocalProjection("100*log(y)", "100*dlog(g)", horizons=3, lags=2, bootstrap_kind="block", draws=40, band_type="hall",
                             name="lp"))
    script = s.script()
    assert "boot = eq.bootstrap('wild', draws=99)" in script
    assert "blocks = eq.bootstrap(Bootstrap('block', block_length=6), draws=50)" in script
    assert "plain = LocalProjection(response='100*log(y)', shock='100*dlog(g)', horizons=3, lags=2).fit(data)\n" in script
    assert "bootstrap=Bootstrap('block', draws=40, seed=0, interval='hall')" in script
    assert s["plain"].bootstrap is None and s["lp"].bootstrap.interval == "hall"
    ns = {"data": macro}
    exec(script, ns)  # noqa: S102
    assert np.array_equal(ns["boot"].draws, s["boot"].draws) and ns["lp"].irf.equals(s["lp"].irf)
    assert FitLocalProjection("y", "g", bootstrap_kind="wild", smooth=True).validate(s)
    assert BootstrapIntervals("nothing").validate(s)


def test_an_equation_offers_bootstrap_intervals_next(macro):
    from pymetrix.ui.next_steps import steps_for

    labels = [label for label, *_ in steps_for(Equation("c ~ y").fit(macro))]
    assert "Bootstrap intervals…" in labels


def test_the_old_settings_class_is_a_deprecated_alias():
    import pymetrix.simulation as simulation
    from pymetrix.codec import decode

    with pytest.warns(DeprecationWarning, match="draws="):
        old = simulation.Bootstrap
    assert old("wild", reps=99, seed=2) == Bootstrap("wild", draws=99, seed=2)
    assert "Bootstrap" not in simulation.__all__
    saved = {"$type": "pymetrix.simulation:Bootstrap", "kind": "block", "reps": 199, "block_length": 4, "seed": None}
    assert decode(saved) == Bootstrap("block", draws=199, block_length=4)
