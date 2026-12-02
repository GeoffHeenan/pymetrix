"""Survival analysis, the second batch: Cox survival curves at covariate profiles (Breslow's hazard against statsmodels'
baseline, the delta-method variance against a numerical derivative and loops), counting-process data for time-varying
covariates (against statsmodels' PHReg with entry=, a hand-coded partial likelihood, and the unsplit fit),
Nelson-Aalen cumulative hazards by hand, parametric duration models (the exponential as Poisson regression with an
offset in statsmodels; the Weibull, log-logistic and log-normal against scipy.stats' fits and closed forms; the
likelihood with censoring and delayed entry by hand from scipy.stats' distributions), and Aalen-Johansen cumulative
incidence (one cause is one minus Kaplan-Meier with Greenwood's variance; the causes and survival add to one; the
variance by its formula in loops)."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import (
    Dataset,
    PyMetrixError,
    SpecificationError,
    cox_ph,
    cox_survival_curves,
    cumulative_incidence,
    duration_model,
    kaplan_meier,
)


def _spells(n=200, seed=11, ties=True):
    rng = np.random.default_rng(seed)
    age = rng.normal(0, 1, n)
    treated = (rng.random(n) < 0.5) * 1.0
    t = rng.weibull(1.5, n) * 10 * np.exp(-(0.5 * age - 0.7 * treated) / 1.5) + 0.1
    c = rng.uniform(2, 25, n)
    if ties:
        t, c = np.round(t, 1), np.round(c, 1) + 0.05
    return pd.DataFrame({"id": np.arange(n), "t": np.minimum(t, c), "d": (t <= c) * 1.0, "age": age, "treated": treated})


def _data(frame, entity="id"):
    return Dataset.from_frame(frame, entity=[entity])


# -- Cox survival curves ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.reference("cox_survival_curves", ref="statsmodels PHReg baseline cumulative hazard (Breslow)",
                       what="baseline hazard and survival curves", tol="1e-12")
def test_cox_curves_baseline_is_statsmodels_breslow_hazard(ties):
    """At every regressor 0 the curve's H0 is statsmodels' baseline_cumulative_hazard, which statsmodels gives just before
    each event time (cumsum(h0) - h0): ours is right-continuous, so theirs at t_j is ours at t_(j-1)."""
    f = _spells()
    fit = cox_ph(_data(f), "t", "d", ["age", "treated"], ties=ties)
    H = fit.survival_curves(at={"age": 0, "treated": 0}).table["cumulative hazard"].to_numpy()
    sm = fit.baseline["cumulative hazard"].to_numpy()
    assert sm[0] == 0 and np.allclose(sm[1:], H[:-1], rtol=1e-12, atol=1e-15)


def test_cox_curves_variance_is_the_delta_method():
    """Tsiatis' variance by loops: the risk-set sums term, plus the gradient of H(t | x) in beta (central differences
    of the Breslow hazard recomputed from scratch) through the fit's covariance."""
    f = _spells()
    fit = cox_ph(_data(f), "t", "d", ["age", "treated"])
    curves = fit.survival_curves(at={"age": [-1, 1], "treated": [0, 1]})
    assert list(curves.profiles.index) == ["age=-1, treated=0", "age=-1, treated=1", "age=1, treated=0", "age=1, treated=1"]
    t, d, X = f["t"].to_numpy(), f["d"].to_numpy(), f[["age", "treated"]].to_numpy()
    times = np.unique(t[d == 1])
    x = np.array([1.0, 1.0])

    def H(beta):
        w = np.exp(X @ beta)
        return np.exp(x @ beta) * np.cumsum([((t == s) & (d == 1)).sum() / w[t >= s].sum() for s in times])

    b, eps = fit.values, 1e-6
    G = np.column_stack([(H(b + eps * e) - H(b - eps * e)) / (2 * eps) for e in np.eye(2)])
    w = np.exp(X @ b)
    first = np.exp(2 * x @ b) * np.cumsum([((t == s) & (d == 1)).sum() / w[t >= s].sum() ** 2 for s in times])
    se = np.sqrt(first + np.einsum("ij,jk,ik->i", G, fit.cov, G))
    got = curves.table.xs("age=1, treated=1", level="profile")
    assert np.allclose(got["cumulative hazard"], H(b), rtol=1e-12) and np.allclose(got["hazard std err"], se, rtol=1e-7)
    S = np.exp(-H(b))
    z = 1.959963984540054
    lower = S ** np.exp(z * se / np.abs(np.log(S)) / 1)  # log-log: w = z se(S) / (S |log S|), se(S) = S se(H)
    assert np.allclose(got["lower"], lower, rtol=1e-6)
    m = curves.medians()
    assert (m["median lower"] <= m["median"]).all() and len(curves.summary().rows) == 4


def test_cox_curves_at_the_means_strata_and_errors():
    f = _spells()
    f["site"] = np.arange(len(f)) % 3
    fit = cox_ph(_data(f), "t", "d", ["age", "treated"], strata="site", cov="robust")
    curves = cox_survival_curves(fit, at={"treated": [0, 1]}, interval="log")
    assert curves.table.index.get_level_values("stratum").nunique() == 3 and len(curves.profiles) == 2
    assert np.allclose(curves.profiles["age"], f["age"].mean())
    means = fit.survival_curves()
    assert list(means.profiles.index) == ["means"]
    at = curves.survival_at([0, 5])
    assert (at.xs(0.0, level="time")["survival"] == 1).all()
    figure = curves.plot()
    assert all(layer.step for layer in figure.panels[0].layers) and figure.data().index.is_unique
    with pytest.raises(SpecificationError, match="not among the regressors"):
        fit.survival_curves(at={"income": [1]})
    with pytest.raises(SpecificationError, match="interval"):
        fit.survival_curves(interval="arcsine")
    frame_profiles = fit.survival_curves(at=pd.DataFrame({"age": [0.0, 1.0]}))
    assert list(frame_profiles.profiles.index) == ["age=0", "age=1"]


# -- counting-process data ----------------------------------------------------------------------------------------------

def _split(f, cuts):
    rows = []
    for _, r in f.iterrows():
        start = 0.0
        for c in cuts:
            if r["t"] > c > start:
                rows.append((r["id"], start, c, 0.0, r["age"], r["treated"]))
                start = c
        rows.append((r["id"], start, r["t"], r["d"], r["age"], r["treated"]))
    out = pd.DataFrame(rows, columns=["id", "start", "stop", "d", "age", "treated"])
    out["row"] = np.arange(len(out))
    return out


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_splitting_spells_at_event_times_changes_nothing(ties):
    """Spells cut at event times give the unsplit fit exactly ((start, stop] risk sets). statsmodels' PHReg counts a row
    at risk at its entry time, so given the raw starts it double-counts subjects there; ours equals PHReg given the
    starts moved to the next float, and PHReg given the raw starts where no cut is at an event time."""
    from statsmodels.duration.hazard_regression import PHReg

    f = _spells()
    full = cox_ph(_data(f), "t", "d", ["age", "treated"], ties=ties, cov="robust")
    event_times = np.unique(f["t"][f["d"] == 1])
    sp = _split(f, event_times[[3, 10, 25, 40]])
    split = cox_ph(_data(sp, "row"), "stop", "d", ["age", "treated"], entry="start", id="id", ties=ties, cov="robust")
    assert np.allclose(split.values, full.values, atol=1e-10) and split.loglike == pytest.approx(full.loglike, abs=1e-9)
    assert np.allclose(split.se, full.se, rtol=1e-8) and split.subjects == len(f) and split.nobs == len(sp)
    X, stop, d = sp[["age", "treated"]].to_numpy(), sp["stop"].to_numpy(), sp["d"].to_numpy()
    shifted = PHReg(stop, X, status=d, entry=np.nextafter(sp["start"].to_numpy(), np.inf), ties=ties)
    assert split.loglike == pytest.approx(shifted.loglike(split.values), abs=1e-10)
    raw = PHReg(stop, X, status=d, entry=sp["start"].to_numpy(), ties=ties)
    assert raw.loglike(split.values) < split.loglike - 1e-3          # the double count at the cuts
    curves_full = full.survival_curves(at={"age": 0.5, "treated": [0, 1]}).table  # the means are the rows': give every value
    curves_split = split.survival_curves(at={"age": 0.5, "treated": [0, 1]}).table
    assert np.allclose(curves_full.to_numpy(), curves_split.to_numpy(), rtol=1e-9)
    off = _split(f, event_times[[3, 10, 25]] + 0.01)                 # cuts between event times: statsmodels' convention agrees
    fit = cox_ph(_data(off, "row"), "stop", "d", ["age", "treated"], entry="start", id="id", ties=ties)
    ref = PHReg(off["stop"].to_numpy(), off[["age", "treated"]].to_numpy(), status=off["d"].to_numpy(), entry=off["start"].to_numpy(),
                ties=ties).fit()
    assert np.allclose(fit.values, ref.params, atol=1e-10) and fit.loglike == pytest.approx(ref.llf, abs=1e-9)


def test_time_varying_covariate_against_the_partial_likelihood_by_hand():
    """A covariate switching on at a subject's own time: Breslow's partial likelihood coded with loops over the risk sets
    (rows with start < t_j <= stop), and robust errors clustered on the subject against PHReg with groups."""
    from scipy.optimize import minimize
    from statsmodels.duration.hazard_regression import PHReg

    rng = np.random.default_rng(4)
    n = 150
    switch = rng.uniform(0, 8, n)
    age = rng.normal(0, 1, n)
    rows = []
    for i in range(n):  # hazard 0.1 exp(0.4 age + 0.8 on) with on = 1 after switch
        t1 = rng.exponential(1 / (0.1 * np.exp(0.4 * age[i])))
        if t1 <= switch[i]:
            rows.append((i, 0.0, round(t1, 2) + 0.01, 1.0, age[i], 0.0))
        else:
            t2 = switch[i] + rng.exponential(1 / (0.1 * np.exp(0.4 * age[i] + 0.8)))
            end = min(t2, 15.0)
            rows.append((i, 0.0, round(switch[i], 2) + 0.005, 0.0, age[i], 0.0))
            rows.append((i, round(switch[i], 2) + 0.005, round(end, 2) + 0.01, float(t2 < 15), age[i], 1.0))
    sp = pd.DataFrame(rows, columns=["id", "start", "stop", "d", "age", "on"])
    sp["row"] = np.arange(len(sp))
    fit = cox_ph(_data(sp, "row"), "stop", "d", ["age", "on"], entry="start", id="id", cov="robust")
    start, stop, d, X = sp["start"].to_numpy(), sp["stop"].to_numpy(), sp["d"].to_numpy(), sp[["age", "on"]].to_numpy()

    def loglike(beta):
        eta, total = X @ beta, 0.0
        for s in np.unique(stop[d == 1]):
            dead = (stop == s) & (d == 1)
            risk = (start < s) & (stop >= s)
            total += eta[dead].sum() - dead.sum() * np.log(np.exp(eta[risk]).sum())
        return total

    hand = minimize(lambda b: -loglike(b), np.zeros(2), method="BFGS", options={"gtol": 1e-10})
    assert np.allclose(fit.values, hand.x, atol=1e-5) and fit.loglike == pytest.approx(loglike(fit.values), abs=1e-9)
    assert fit.values[1] == pytest.approx(0.8, abs=0.35)
    model = PHReg(stop, X, status=d, entry=np.nextafter(start, np.inf))
    assert np.allclose(np.sqrt(np.diag(fit.naive_cov)), model.fit().bse, rtol=1e-10)
    # Lin and Wei's sandwich by loops: each subject's score residuals over the risk sets its spells are in
    b = fit.values
    w = np.exp(X @ b)
    U = np.zeros((n, 2))
    for s in np.unique(stop[d == 1]):
        risk = (start < s) & (stop >= s)
        xbar = w[risk] @ X[risk] / w[risk].sum()
        dead = (stop == s) & (d == 1)
        for r in np.flatnonzero(risk):
            U[sp["id"][r]] += (X[r] - xbar) * (dead[r] - w[r] * dead.sum() / w[risk].sum())
    N = fit.naive_cov
    assert np.allclose(fit.cov, N @ U.T @ U @ N, rtol=1e-9)
    # statsmodels' own sandwich keeps spells in the risk set before they start, so it differs
    assert not np.allclose(fit.se, model.fit(groups=pd.factorize(sp["id"])[0]).bse, rtol=1e-4)
    assert "60" not in fit.summary().notes[0] and "spells" in fit.summary().notes[0]


def test_score_residuals_are_statsmodels_without_entry_times():
    from statsmodels.duration.hazard_regression import PHReg

    from pymetrix.survival import score_residuals

    f = _spells()
    fit = cox_ph(_data(f), "t", "d", ["age", "treated"])
    ref = PHReg(f["t"].to_numpy(), f[["age", "treated"]].to_numpy(), status=f["d"].to_numpy()).score_residuals(fit.values)
    assert np.allclose(score_residuals(fit.design, fit.values), ref, atol=1e-12)


def test_counting_process_errors():
    sp = pd.DataFrame({"row": range(3), "id": [1, 1, 2], "start": [0.0, 2.0, 0.0], "stop": [3.0, 5.0, 4.0], "d": [0.0, 1.0, 1.0],
                       "x": [0.0, 1.0, 1.0]})
    with pytest.raises(SpecificationError, match="overlap"):
        cox_ph(_data(sp, "row"), "stop", "d", ["x"], entry="start", id="id")
    with pytest.raises(SpecificationError, match="entry="):
        cox_ph(_data(sp, "row"), "stop", "d", ["x"], id="id")
    sp.loc[0, "stop"] = 0.0
    with pytest.raises(SpecificationError, match="length zero"):
        cox_ph(_data(sp, "row"), "stop", "d", ["x"], entry="start", id="id")


# -- entry times without id= (left truncation) ------------------------------------------------------------------------

def _late(seed=5):
    """_spells with entry times on the 0.1 grid, so many coincide with event times, and a firm for clusters; five subjects
    enter late and leave before the next event time, so they are at risk at no event time."""
    f = _spells()
    rng = np.random.default_rng(seed)
    e = np.round(rng.uniform(0, 3, len(f)), 1)
    f["e"] = np.where(e < f["t"], e, 0.0)
    f["firm"] = rng.integers(0, 30, len(f))
    times = np.unique(f["t"][f["d"] == 1])
    for i in range(5):
        f.loc[i, ["e", "t", "d"]] = [times[20 + 5 * i] + 0.01, times[20 + 5 * i] + 0.02, 0.0]
    return f


def _lin_wei_by_hand(f, beta, groups):
    """Each subject's score residual over the risk sets (entry < t_j <= stop), summed within groups, by loops."""
    e, t, d, X = f["e"].to_numpy(), f["t"].to_numpy(), f["d"].to_numpy(), f[["age", "treated"]].to_numpy()
    w = np.exp(X @ beta)
    U = np.zeros((len(f), 2))
    for s in np.unique(t[d == 1]):
        risk = (e < s) & (t >= s)
        xbar = w[risk] @ X[risk] / w[risk].sum()
        dead = (t == s) & (d == 1)
        for r in np.flatnonzero(risk):
            U[r] += (X[r] - xbar) * (dead[r] - w[r] * dead.sum() / w[risk].sum())
    return pd.DataFrame(U).groupby(groups).sum().to_numpy()


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_entry_times_at_risk_after_entry_and_lin_wei_errors(ties):
    """With entry= and no id=, a subject is at risk in (entry, stop], as R's coxph and Stata's stcox: the fit equals PHReg
    given the entries moved to the next float, the id= path with one spell per subject, and (Breslow) a hand-coded
    partial likelihood; robust and clustered errors are Lin and Wei's sandwich by loops. statsmodels' own sandwich
    differs: its score residuals keep the subject whose (entry, stop] holds no event time in the risk set at every
    earlier event time. PHReg given the raw entries counts subjects at risk at their entry time."""
    from statsmodels.duration.hazard_regression import PHReg

    f = _late()
    e, t, d, X = f["e"].to_numpy(), f["t"].to_numpy(), f["d"].to_numpy(), f[["age", "treated"]].to_numpy()
    assert np.isin(e, t[d == 1]).sum() > 20
    fit = cox_ph(_data(f), "t", "d", ["age", "treated"], entry="e", ties=ties, cov="robust")
    shifted = PHReg(t, X, status=d, entry=np.nextafter(e, np.inf), ties=ties)
    ref = shifted.fit()
    assert np.allclose(fit.values, ref.params, atol=1e-10) and np.allclose(fit.naive_cov, ref.cov_params(), rtol=1e-8)
    raw = PHReg(t, X, status=d, entry=e, ties=ties).fit()
    assert not np.allclose(fit.values, raw.params, atol=1e-4)         # at risk at the entry time: not R's or Stata's model
    if ties == "breslow":
        def loglike(beta):
            eta, total = X @ beta, 0.0
            for s in np.unique(t[d == 1]):
                dead, risk = (t == s) & (d == 1), (e < s) & (t >= s)
                total += eta[dead].sum() - dead.sum() * np.log(np.exp(eta[risk]).sum())
            return total
        assert fit.loglike == pytest.approx(loglike(fit.values), abs=1e-9)
    N = fit.naive_cov
    U = _lin_wei_by_hand(f, fit.values, np.arange(len(f)))
    assert np.allclose(fit.cov, N @ U.T @ U @ N, rtol=1e-9)
    assert not np.allclose(shifted.fit(groups=np.arange(len(f))).bse, fit.se, rtol=1e-4)  # statsmodels' sandwich
    spells = cox_ph(_data(f), "t", "d", ["age", "treated"], entry="e", id="id", ties=ties, cov="robust")
    assert np.allclose(spells.values, fit.values, atol=1e-12) and np.allclose(spells.cov, fit.cov, rtol=1e-10)
    clustered = cox_ph(_data(f), "t", "d", ["age", "treated"], entry="e", ties=ties, cov="cluster", cluster="firm")
    U = _lin_wei_by_hand(f, fit.values, f["firm"].to_numpy())
    assert np.allclose(clustered.values, fit.values, atol=1e-12) and np.allclose(clustered.cov, N @ U.T @ U @ N, rtol=1e-9)
    assert "(e, t]" in fit.summary().notes[0]


def test_entry_times_where_statsmodels_sandwich_is_defined():
    """With every subject at risk at some event time and no entry on an event time, statsmodels' sandwich is defined and
    equals ours (to rounding), robust and clustered, with strata."""
    from statsmodels.duration.hazard_regression import PHReg

    f = _spells()
    rng = np.random.default_rng(3)
    f["e"] = np.minimum(rng.uniform(0, 0.9, len(f)), f["t"] * 0.9)
    f["site"], f["firm"] = rng.integers(0, 3, len(f)), rng.integers(0, 40, len(f))
    X = f[["age", "treated"]].to_numpy()
    model = PHReg(f["t"].to_numpy(), X, status=f["d"].to_numpy(), entry=f["e"].to_numpy(), strata=pd.factorize(f["site"])[0])
    for cov, groups in (("robust", np.arange(len(f))), ("cluster", pd.factorize(f["firm"])[0])):
        fit = cox_ph(_data(f), "t", "d", ["age", "treated"], entry="e", strata="site", cov=cov, cluster="firm" if cov == "cluster" else None)
        ref = model.fit(groups=groups)
        assert np.allclose(fit.values, ref.params, atol=1e-12) and np.allclose(fit.cov, ref.cov_params(), rtol=1e-10, atol=0)


@pytest.mark.parametrize("cov", ["hessian", "robust", "cluster"])
def test_without_entry_times_the_fit_is_statsmodels_unchanged(cov):
    """Without entry=, coefficients and covariance are statsmodels' PHReg exactly (bit for bit), and its sandwich equals
    Lin and Wei's by loops."""
    from statsmodels.duration.hazard_regression import PHReg

    f = _spells()
    f["firm"] = np.arange(len(f)) % 25
    f["e"] = 0.0
    X = f[["age", "treated"]].to_numpy()
    fit = cox_ph(_data(f), "t", "d", ["age", "treated"], ties="efron", cov=cov, cluster="firm" if cov == "cluster" else None)
    groups = {"hessian": None, "robust": np.arange(len(f)), "cluster": pd.factorize(f["firm"])[0]}[cov]
    ref = PHReg(f["t"].to_numpy(), X, status=f["d"].to_numpy(), ties="efron").fit(groups=groups)
    assert np.array_equal(fit.values, ref.params) and np.array_equal(fit.cov, ref.cov_params())
    if cov != "hessian":
        U = _lin_wei_by_hand(f, fit.values, groups)
        assert np.allclose(fit.cov, fit.naive_cov @ U.T @ U @ fit.naive_cov, rtol=1e-9)


@pytest.mark.parametrize("cov", ["robust", "cluster"])
def test_censored_before_the_first_event_has_robust_errors(cov):
    """Without entry times, a subject censored before its stratum's first event time leaves statsmodels' sandwich NaN
    (its score residual undefined): the errors are then Lin and Wei's, where that residual is zero."""
    from statsmodels.duration.hazard_regression import PHReg

    f = _spells()
    f["firm"] = np.arange(len(f)) % 25
    f["e"] = 0.0
    first = f["t"][f["d"] == 1].min()
    f.loc[0, ["t", "d"]] = [first / 2, 0.0]
    X = f[["age", "treated"]].to_numpy()
    groups = np.arange(len(f)) if cov == "robust" else pd.factorize(f["firm"])[0]
    ref = PHReg(f["t"].to_numpy(), X, status=f["d"].to_numpy()).fit(groups=groups)
    assert not np.all(np.isfinite(ref.cov_params()))
    fit = cox_ph(_data(f), "t", "d", ["age", "treated"], cov=cov, cluster="firm" if cov == "cluster" else None)
    U = _lin_wei_by_hand(f, fit.values, groups)
    assert np.all(np.isfinite(fit.cov)) and np.allclose(fit.cov, fit.naive_cov @ U.T @ U @ fit.naive_cov, rtol=1e-9)


def test_entry_at_the_end_is_an_error():
    f = _spells()
    f["e"] = 0.0
    f.loc[3, "e"] = f.loc[3, "t"]
    with pytest.raises(SpecificationError, match="at risk in"):
        cox_ph(_data(f), "t", "d", ["age"], entry="e")


# -- Nelson-Aalen -------------------------------------------------------------------------------------------------------

def test_nelson_aalen_by_hand():
    frame = pd.DataFrame({"id": range(7), "t": [2, 3, 3, 3, 5, 6, 8], "d": [1, 1, 1, 0, 1, 0, 1]})
    km = kaplan_meier(_data(frame), "t", "d")
    na = km.cumulative_hazard("all")
    H = np.cumsum([1 / 7, 2 / 6, 1 / 3, 1 / 1])
    se = np.sqrt(np.cumsum([1 / 49, 2 / 36, 1 / 9, 1 / 1]))
    assert np.allclose(na["cumulative hazard"], H, rtol=1e-15) and np.allclose(na["std err"], se, rtol=1e-15)
    z = 1.959963984540054
    assert np.allclose(na["lower"], H * np.exp(-z * se / H)) and np.allclose(na["upper"], H * np.exp(z * se / H))
    figure = km.plot_hazard()
    assert figure.panels[0].layers[1].y.iloc[0] == 0.0 and all(layer.step for layer in figure.panels[0].layers)


def test_nelson_aalen_by_group_with_entry():
    from statsmodels.duration.survfunc import SurvfuncRight

    f = _spells()
    f["e"] = np.minimum(np.random.default_rng(1).uniform(0, 2, len(f)), f["t"] * 0.5)
    km = kaplan_meier(_data(f), "t", "d", group="treated", entry="e")
    for g in (0.0, 1.0):
        sel = f["treated"] == g
        sf = SurvfuncRight(f["t"][sel], f["d"][sel], entry=f["e"][sel])
        H = np.cumsum(sf.n_events / sf.n_risk)
        assert np.allclose(km.cumulative_hazard(g)["cumulative hazard"], H, rtol=1e-14)


# -- parametric duration models --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def aft_data():
    rng = np.random.default_rng(5)
    n = 400
    x1, x2 = rng.normal(size=n), (rng.random(n) < 0.5) * 1.0
    T = np.exp(1 + 0.5 * x1 - 0.4 * x2 + 0.7 * np.log(rng.exponential(size=n)))
    C = rng.uniform(1, 12, n)
    t = np.minimum(T, C)
    e = np.where(rng.random(n) < 0.3, t * rng.uniform(0, 0.8, n), 0.0)
    return pd.DataFrame({"id": range(n), "t": t, "d": (T <= C) * 1.0, "x1": x1, "x2": x2, "e": e, "T": T})


@pytest.mark.reference("duration_model", ref="statsmodels Poisson with a log-time offset",
                       what="coefficients and standard errors", tol="1e-8")
def test_exponential_is_poisson_with_an_offset(aft_data):
    """The exponential likelihood is the Poisson likelihood of the event indicator with log t as offset, less sum d log t;
    the Poisson coefficients are minus the AFT ones (and equal the PH ones)."""
    import statsmodels.api as sm

    f = aft_data
    fit = duration_model(_data(f), "t", "d", ["x1", "x2"], dist="exponential")
    ph = duration_model(_data(f), "t", "d", ["x1", "x2"], dist="exponential", form="ph")
    pois = sm.GLM(f["d"], sm.add_constant(f[["x1", "x2"]]), family=sm.families.Poisson(), offset=np.log(f["t"])).fit()
    assert np.allclose(fit.values, -pois.params, atol=1e-8) and np.allclose(fit.se, pois.bse, rtol=1e-6)
    assert np.allclose(ph.values, pois.params, atol=1e-8) and np.allclose(ph.se, pois.bse, rtol=1e-6)
    assert fit.loglike == pytest.approx(pois.llf - (f["d"] * np.log(f["t"])).sum(), abs=1e-8)
    assert fit.stats["aic"] == pytest.approx(-2 * fit.loglike + 6) and fit.names == ("const", "x1", "x2")


@pytest.mark.reference("duration_model", ref="scipy.stats fit and closed forms",
                       what="Weibull, log-normal, log-logistic parameters", tol="1e-9")
def test_uncensored_fits_against_scipy_stats(aft_data):
    """No censoring and no regressors: scipy.stats' weibull_min and fisk fits (location 0) and the log-normal's closed form."""
    import scipy.stats as st

    tt = aft_data["T"].to_numpy()[:200]
    g = _data(pd.DataFrame({"id": range(200), "t": tt, "d": 1.0}))
    w = duration_model(g, "t", "d", dist="weibull")
    c, _, scale = st.weibull_min.fit(tt, floc=0)
    assert w.loglike >= st.weibull_min.logpdf(tt, c, 0, scale).sum() - 1e-9
    assert w.loglike == pytest.approx(st.weibull_min.logpdf(tt, 1 / w.sigma, 0, np.exp(w.theta[0])).sum(), abs=1e-9)
    assert 1 / w.sigma == pytest.approx(c, rel=1e-4) and np.exp(w.theta[0]) == pytest.approx(scale, rel=1e-4)
    ll = duration_model(g, "t", "d", dist="loglogistic")
    c, _, scale = st.fisk.fit(tt, floc=0)
    assert 1 / ll.sigma == pytest.approx(c, rel=1e-4) and np.exp(ll.theta[0]) == pytest.approx(scale, rel=1e-4)
    assert ll.loglike == pytest.approx(st.fisk.logpdf(tt, 1 / ll.sigma, 0, np.exp(ll.theta[0])).sum(), abs=1e-9)
    ln = duration_model(g, "t", "d", dist="lognormal")
    m, s = np.log(tt).mean(), np.log(tt).std()
    assert ln.theta[0] == pytest.approx(m, abs=1e-7) and ln.sigma == pytest.approx(s, rel=1e-7)
    assert ln.loglike == pytest.approx(st.lognorm.logpdf(tt, s, 0, np.exp(m)).sum(), abs=1e-8)
    assert ln.predict(what="median").iloc[0] == pytest.approx(np.exp(m), rel=1e-7)
    assert ln.predict(what="mean").iloc[0] == pytest.approx(np.exp(m + s**2 / 2), rel=1e-6)


@pytest.mark.parametrize("dist", ["weibull", "lognormal", "loglogistic"])
def test_censored_and_delayed_entry_likelihood_by_hand(aft_data, dist):
    """sum d log f(t) + (1 - d) log S(t) - log S(e) over late entrants, from scipy.stats' distributions at the estimates;
    the gradient is zero there; predictions are the distributions' medians, means, survival and hazard."""
    import scipy.stats as st

    f = aft_data
    fit = duration_model(_data(f), "t", "d", ["x1", "x2"], dist=dist, entry="e")
    X = np.column_stack([np.ones(len(f)), f[["x1", "x2"]]])
    mu, s = X @ fit.theta[:3], fit.sigma
    D = {"weibull": st.weibull_min(1 / s, 0, np.exp(mu)), "lognormal": st.lognorm(s, 0, np.exp(mu)), "loglogistic": st.fisk(1 / s, 0, np.exp(mu))}[dist]
    t, d, e = f["t"].to_numpy(), f["d"].to_numpy(), f["e"].to_numpy()
    hand = (d * D.logpdf(t) + (1 - d) * D.logsf(t)).sum() - D.logsf(e)[e > 0].sum()
    assert fit.loglike == pytest.approx(hand, abs=1e-9) and fit.converged
    from pymetrix.parametric_survival import _loglike

    grad = _loglike(fit.theta, dist, X, np.log(t), d, np.log(np.where(e > 0, e, 1.0)), e > 0)[1]
    assert np.abs(grad).max() < 1e-4
    assert np.allclose(fit.predict(what="median"), D.median(), rtol=1e-10)
    assert np.allclose(fit.predict(what="survival", t=3.0), D.sf(3.0), rtol=1e-10)
    assert np.allclose(fit.predict(what="hazard", t=3.0), D.pdf(3.0) / D.sf(3.0), rtol=1e-8)
    if dist != "loglogistic" or s < 1:
        assert np.allclose(fit.predict(what="mean"), D.mean(), rtol=1e-8)


def test_weibull_ph_form_and_curves(aft_data):
    f = aft_data
    aft = duration_model(_data(f), "t", "d", ["x1", "x2"], dist="weibull")
    ph = duration_model(_data(f), "t", "d", ["x1", "x2"], dist="weibull", form="ph")
    assert ph.loglike == aft.loglike and ph.names[-1] == "log p"
    assert np.allclose(ph.values[:3], -aft.values[:3] / aft.sigma) and ph.values[3] == pytest.approx(-aft.theta[3])
    # the delta method by hand for b_x1 = -beta_x1 exp(-log sigma)
    J = np.array([-1 / aft.sigma, aft.values[1] / aft.sigma])
    V = aft.theta_cov[np.ix_([1, 3], [1, 3])]
    assert ph.se[1] == pytest.approx(np.sqrt(J @ V @ J), rel=1e-10)
    assert ph.hazard_ratios().columns[0] == "hazard ratio" and aft.hazard_ratios().columns[0] == "time ratio"
    anc = aft.ancillary().to_frame()
    assert anc.iloc[0, 0] == pytest.approx(aft.sigma) and anc.iloc[1, 0] == pytest.approx(1 / aft.sigma)
    curves = aft.curves(at={"x2": [0, 1]}, times=[1.0, 2.0, 4.0])
    s0 = curves.table.xs("x2=0", level="profile")
    x = np.array([[1.0, f["x1"].mean(), 0.0]])
    data0 = pd.DataFrame({"x1": [f["x1"].mean()], "x2": [0.0]})
    assert np.allclose(s0["survival"], [aft.predict(data0, "survival", t=v).iloc[0] for v in (1.0, 2.0, 4.0)])
    assert np.allclose(s0["hazard"], [aft.predict(data0, "hazard", t=v).iloc[0] for v in (1.0, 2.0, 4.0)])
    assert ((s0["lower"] < s0["survival"]) & (s0["survival"] < s0["upper"])).all() and x.shape == (1, 3)
    assert len(curves.plot().panels) == 2


def test_duration_model_errors(aft_data):
    data = _data(aft_data)
    with pytest.raises(SpecificationError, match="not a proportional-hazards model"):
        duration_model(data, "t", "d", ["x1"], dist="lognormal", form="ph")
    with pytest.raises(SpecificationError, match="dist is"):
        duration_model(data, "t", "d", ["x1"], dist="gamma")
    with pytest.raises(SpecificationError, match="positive"):
        duration_model(data.with_series(z="t * 0"), "z", "d", ["x1"])
    with pytest.raises(PyMetrixError):
        duration_model(data, "t", "d", ["x1"]).predict(what="survival")


# -- competing risks --------------------------------------------------------------------------------------------------

def _risks(n=150, seed=2):
    rng = np.random.default_rng(seed)
    t = np.round(rng.exponential(5, n), 1) + 0.1
    cause = rng.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3]).astype(float)
    return pd.DataFrame({"id": range(n), "t": t, "c": cause, "g": rng.integers(0, 2, n), "d": (cause > 0) * 1.0})


def test_cumulative_incidence_identities():
    """Every cause's incidence plus survival from every cause is 1; with one cause the incidence is 1 - Kaplan-Meier and
    its delta-method variance is exactly Greenwood's."""
    f = _risks()
    data = _data(f)
    cif = cumulative_incidence(data, "t", "c", group="g")
    km = kaplan_meier(data, "t", "d", group="g")
    for g in (0, 1):
        S = km.survival_table(g)["survival"].to_numpy()
        F = sum(cif.incidence_table(k, g)["incidence"].to_numpy() for k in (1, 2))
        assert np.allclose(S + F, 1, atol=1e-14)
    one = cumulative_incidence(data, "t", "d")
    whole = kaplan_meier(data, "t", "d")
    assert np.allclose(one.table["incidence"], 1 - whole.table["survival"], atol=1e-14)
    assert np.allclose(one.table["std err"], whole.table["std err"], rtol=1e-12)
    assert cif.causes == (1, 2) and len(cif.summary().rows) == 4 and len(cif.plot().panels) == 2


@pytest.mark.reference("cumulative_incidence", ref="the Aalen-Johansen variance formula by hand loops",
                       what="cumulative incidence and its variance", tol="1e-13")
def test_cumulative_incidence_variance_by_its_formula():
    """Marubini and Valsecchi's variance written term by term in loops, and an entry time against the risk sets."""
    f = _risks(80, 7)
    f["e"] = np.minimum(np.random.default_rng(3).uniform(0, 1, len(f)), f["t"] * 0.5)
    cif = cumulative_incidence(_data(f), "t", "c", entry="e")
    t, c, e = f["t"].to_numpy(), f["c"].to_numpy(), f["e"].to_numpy()
    times = np.unique(t[c > 0])
    n = np.array([((e < s) & (t >= s)).sum() for s in times])
    d = np.array([((t == s) & (c > 0)).sum() for s in times])
    S = np.cumprod(1 - d / n)
    lag = np.r_[1, S[:-1]]
    for k in (1, 2):
        dk = np.array([((t == s) & (c == k)).sum() for s in times])
        F = np.cumsum(lag * dk / n)
        var = []
        for m in range(len(times)):
            v = 0.0
            for j in range(m + 1):
                if n[j] > d[j]:
                    v += (F[m] - F[j]) ** 2 * d[j] / (n[j] * (n[j] - d[j]))
                v += lag[j] ** 2 * dk[j] * (n[j] - dk[j]) / n[j] ** 3
                v -= 2 * (F[m] - F[j]) * lag[j] * dk[j] / n[j] ** 2
            var.append(v)
        got = cif.incidence_table(k)
        assert np.allclose(got["incidence"], F, rtol=1e-13) and np.allclose(got["std err"], np.sqrt(var), rtol=1e-9, atol=1e-14)
        assert np.array_equal(got["at risk"], n)
    with pytest.raises(SpecificationError, match="codes the cause"):
        cumulative_incidence(_data(f.assign(c=-f["c"])), "t", "c")


# -- dialogs, scripts and projects --------------------------------------------------------------------------------------

def test_the_dialogs_record_the_calls_and_the_scripts_replay(tmp_path):
    from pymetrix.commands import COMMANDS, Session
    from pymetrix.testing import check_project
    from pymetrix.views import sections

    s = Session()
    f = _spells()
    f["cause"] = f["d"] * (1 + (f["age"] > 0))
    s.objects["spells"] = _data(f)
    s.run(COMMANDS["FitCoxPH"].cls("t", "d", "age, treated", data="spells"))
    s.run(COMMANDS["CoxCurves"].cls("cox", at="age: -1 1; treated: 0 1", interval="log"))
    assert s.history[-1].code == "curves = cox_survival_curves(cox, at={'age': [-1.0, 1.0], 'treated': [0.0, 1.0]}, interval='log')"
    assert COMMANDS["CoxCurves"].cls("cox", at="age: old").validate(s)
    s.run(COMMANDS["FitDurationModel"].cls("t", "d", "age, treated", data="spells", dist="loglogistic"))
    assert s.history[-1].code == "duration = duration_model(spells, 't', 'd', regressors=['age', 'treated'], dist='loglogistic')"
    assert COMMANDS["FitDurationModel"].cls("t", "d", dist="lognormal", form="ph").validate(s)
    s.run(COMMANDS["FitCumulativeIncidence"].cls("t", "cause", data="spells", group="treated"))
    assert s.history[-1].code == "cif = cumulative_incidence(spells, 't', 'cause', group='treated')"
    assert COMMANDS["FitCoxPH"].cls("t", "d", "age", id="id").validate(s)
    namespace = {"spells": s.objects["spells"]}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces each result
    assert np.array_equal(namespace["curves"].table.to_numpy(), s.objects["curves"].table.to_numpy())
    assert namespace["duration"].loglike == s.objects["duration"].loglike
    assert [t for t, _ in sections(s.objects["curves"])][:4] == ["Summary", "Graph", "Profiles", "Curves"]
    assert "Survival at the means" in [t for t, _ in sections(s.objects["cox"])]
    assert "Cumulative hazard" in [t for t, _ in sections(kaplan_meier(s.objects["spells"], "t", "d"))]
    check_project(s, COMMANDS["FitDurationModel"].cls("t", "d", "age", data="spells", dist="weibull", form="ph", name="weib"), tmp_path)
    check_project(s, COMMANDS["CoxCurves"].cls("cox", at="treated: 0 1", name="curves2"), tmp_path)


def test_counting_process_dialog():
    from pymetrix.commands import COMMANDS, Session

    sp = _split(_spells(), [2.05, 6.05])
    s = Session()
    s.objects["sp"] = _data(sp, "row")
    s.run(COMMANDS["FitCoxPH"].cls("stop", "d", "age, treated", data="sp", entry="start", cov="robust", id="id"))
    assert s.history[-1].code == "cox = cox_ph(sp, 'stop', 'd', ['age', 'treated'], entry='start', cov='robust', id='id')"
    assert s.objects["cox"].subjects == 200
