"""Wall-clock times of the main estimators on synthetic data of realistic size (fixed seeds): python scripts/perf/time_estimators.py

Each case is run once to warm imports and caches, then timed (best of ``--repeat``, default 1). Pass case names to
run only those (``python scripts/perf/time_estimators.py negbin var``); ``--list`` names them; ``--profile NAME``
writes NAME.prof (cProfile) in the current directory. A case that fails prints its error and the others go on.
The numbers support docs/design/speed-report.md; they depend on the machine, so compare runs on one machine only.
"""

from __future__ import annotations

import cProfile
import sys
import time
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")

import pymetrix as pm  # noqa: E402
from pymetrix import Dataset, Equation  # noqa: E402

CASES: dict[str, Callable[[], object]] = {}


def case(name: str):
    def wrap(f):
        CASES[name] = f
        return f
    return wrap


# -- data -------------------------------------------------------------------------------------------------------------

def cross_section(n: int = 5000, seed: int = 1) -> Dataset:
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.normal(size=(3, n))
    z = 0.7 * x1 + rng.normal(size=n)
    xb = 0.3 + 0.5 * x1 - 0.4 * x2 + 0.2 * x3
    mu = np.exp(0.5 + 0.3 * x1 - 0.2 * x2)
    counts = rng.negative_binomial(2, 2 / (2 + mu))
    zip_counts = np.where(rng.random(n) < 0.3, 0, rng.poisson(mu))
    latent = xb + rng.logistic(size=n)
    ordered = np.digitize(latent, [-0.5, 0.5, 1.5])
    star = xb + rng.normal(size=n)
    frame = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "z": z, "counts": counts, "zip_counts": zip_counts,
                          "binary": (latent > 0.3).astype(float), "ordered": ordered.astype(float),
                          "tobit": np.maximum(star, 0.0), "yiv": 1 + 0.5 * (x1 + 0.3 * rng.normal(size=n)) + x2 + rng.normal(size=n),
                          "select": (0.2 + 0.5 * z + rng.normal(size=n) > 0).astype(float),
                          "wage": np.where(0.2 + 0.5 * z > 0, xb + rng.normal(size=n), np.nan),
                          "g": rng.integers(0, 100, n), "obs": np.arange(n)})
    frame["wage"] = xb + rng.normal(size=n)
    frame.loc[frame["select"] == 0, "wage"] = np.nan
    return Dataset.from_frame(frame, entity="obs")


def macro(T: int = 200, seed: int = 2) -> Dataset:
    """A quarterly VAR(2) in four series, and a predictor; 1960Q1 on."""
    rng = np.random.default_rng(seed)
    A1 = np.array([[0.5, 0.1, 0.0, 0.0], [0.1, 0.6, 0.1, 0.0], [0.0, 0.2, 0.7, 0.1], [0.0, 0.0, 0.1, 0.5]])
    A2 = 0.1 * np.eye(4)
    y = np.zeros((T + 50, 4))
    for t in range(2, T + 50):
        y[t] = A1 @ y[t - 1] + A2 @ y[t - 2] + rng.normal(size=4)
    y = y[50:]
    idx = pd.period_range("1960Q1", periods=T, freq="Q")
    frame = pd.DataFrame(y, index=idx, columns=["gy", "pi", "r", "u"])
    frame["nfci"] = 0.6 * frame["u"] + rng.normal(size=T) * 0.5
    frame["level"] = 100 + np.cumsum(0.5 + frame["gy"])
    frame["ret"] = rng.standard_t(6, T) * np.sqrt(np.exp(0.3 * np.sin(np.arange(T) / 8)))
    return Dataset.from_frame(frame)


def panel(n: int = 200, T: int = 20, seed: int = 3) -> Dataset:
    rng = np.random.default_rng(seed)
    firm = np.repeat(np.arange(n), T)
    year = np.tile(np.arange(2000, 2000 + T), n)
    a = rng.normal(size=n)[firm]
    x = rng.normal(size=n * T) + 0.5 * a
    y = 1 + 0.5 * x + a + rng.normal(size=n * T)
    return Dataset.from_frame(pd.DataFrame({"firm": firm, "year": year, "x": x, "y": y}), entity="firm", time="year", freq="Y")


CS = None
MA = None


def cs() -> Dataset:
    global CS
    if CS is None:
        CS = cross_section()
    return CS


def ma() -> Dataset:
    global MA
    if MA is None:
        MA = macro()
    return MA


# -- cases ------------------------------------------------------------------------------------------------------------

@case("ols")
def _ols():
    return Equation("yiv ~ x1 + x2 + x3").fit(cs())


@case("ols_hac")
def _ols_hac():
    return Equation("gy ~ gy[-1] + pi[-1] + r[-1]").fit(ma(), method=pm.OLS(cov="hac"))


@case("iv")
def _iv():
    return Equation("yiv ~ x1 + x2").fit(cs(), method=pm.IV(["x1"], instruments=["z"]))


@case("gmm")
def _gmm():
    return Equation("yiv ~ x1 + x2").fit(cs(), method=pm.GMM(instruments=["z", "x2", "x3"]))


@case("logit")
def _logit():
    return Equation("binary ~ x1 + x2 + x3", family=pm.Logit()).fit(cs(), method=pm.ML())


@case("negbin")
def _negbin():
    return Equation("counts ~ x1 + x2 + x3", family=pm.NegativeBinomial()).fit(cs(), method=pm.ML())


@case("negbin_white")
def _negbin_white():
    return Equation("counts ~ x1 + x2 + x3", family=pm.NegativeBinomial()).fit(cs(), method=pm.ML(cov="white"))


@case("zip")
def _zip():
    return Equation("zip_counts ~ x1 + x2", family=pm.ZeroInflatedPoisson(inflate="x3")).fit(cs(), method=pm.ML())


@case("ordered_probit")
def _oprobit():
    return Equation("ordered ~ x1 + x2 + x3", family=pm.OrderedProbit()).fit(cs(), method=pm.ML())


@case("multinomial")
def _mnl():
    return Equation("ordered ~ x1 + x2 + x3", family=pm.Multinomial()).fit(cs(), method=pm.ML())


@case("tobit")
def _tobit():
    return Equation("tobit ~ x1 + x2 + x3", family=pm.Tobit(left=0)).fit(cs(), method=pm.ML())


@case("heckman")
def _heckman():
    return Equation("wage ~ x1 + x2 + x3").fit(cs(), method=pm.Heckman("select ~ z + x1"))


@case("heckman_ml")
def _heckman_ml():
    return Equation("wage ~ x1 + x2 + x3").fit(cs(), method=pm.Heckman("select ~ z + x1", estimator="ml"))


@case("arma_errors")
def _arma_errors():
    return Equation("gy ~ pi[-1] + r[-1]", errors=pm.ARMA(ar=2, ma=1)).fit(ma())


@case("quantile")
def _quantile():
    return Equation("yiv ~ x1 + x2 + x3").fit(cs(), method=pm.Quantile(0.25))


@case("panel_fe")
def _fe():
    return Equation("y ~ x").fit(panel(), method=pm.FixedEffects())


@case("arma_garch")
def _garch():
    return Equation("ret ~ 1", variance=pm.GARCH(arch=1, garch=1, dist="t")).fit(ma())


@case("sarima")
def _sarima():
    return pm.SARIMA("gy", order=(2, 0, 1)).fit(ma())


@case("markov")
def _markov():
    return pm.MarkovSwitching("gy ~ 1", regimes=2, ar=1).fit(ma())


@case("ucm_statespace")
def _ucm():
    return pm.UnobservedComponents("level", trend="local linear trend", cycle=2).fit(ma())


@case("var")
def _var():
    return pm.VAR(["gy", "pi", "r", "u"], lags=4).fit(ma())


@case("var_irf_bootstrap")
def _var_boot():
    return pm.VAR(["gy", "pi", "r", "u"], lags=4).fit(ma()).irf(20, bootstrap=pm.Bootstrap("residual", draws=499, seed=1))


@case("bvar_minnesota_opt")
def _bvar():
    return pm.VAR(["gy", "pi", "r", "u"], lags=4).fit(ma(), method=pm.Bayes(prior=pm.Minnesota(optimize=True)))


@case("bvar_sv")
def _bvarsv():
    return pm.BVARSV(["gy", "pi", "r"], lags=2).fit(ma(), draws=500, burn=250, seed=1)


@case("tvpvar")
def _tvp():
    return pm.TVPVAR(["gy", "pi", "r"], lags=2).fit(ma(), draws=300, burn=150, seed=1)


@case("msvar")
def _msvar():
    return pm.MSVAR(["gy", "pi"], lags=1, regimes=2, switching="intercept_variance").fit(ma())


@case("at_risk_skewt")
def _at_risk():
    fit = pm.at_risk(ma(), "gy", ["nfci"], horizons=(1, 4))
    fit.risk(1)
    return fit


@case("at_risk_skewt_backtest")
def _at_risk_bt():
    fit = pm.at_risk(ma(), "gy", ["nfci"], horizons=(1,))
    return fit.backtest(ma(), ("2000Q1", "2009Q4"))


@case("monte_carlo_ols")
def _mc():
    periods = pd.period_range("2000Q1", periods=100, freq="Q")

    def dgp(rng):
        x = rng.normal(size=100)
        return Dataset.from_frame(pd.DataFrame({"y": 1 + 0.5 * x + rng.normal(size=100), "x": x}, index=periods))

    return pm.MonteCarlo(dgp, lambda d: Equation("y ~ x").fit(d), reps=200, truth={"x": 0.5}, seed=1).run()


def _nowcast_data():
    q = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


@case("dfm")
def _dfm():
    q, m = _nowcast_data()
    return pm.DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"]).fit(q, m)


@case("bridge_backtest")
def _bridge_bt():
    q, m = _nowcast_data()
    return pm.nowcast_backtest(pm.Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2019Q1", "2024Q4"), step=14)


@case("quantile_bridge")
def _qbridge():
    q, m = _nowcast_data()
    qb = pm.QuantileBridge("gy ~ gr + pmi").fit(q, m)
    return qb.nowcast_quantiles(q, m)


@case("midas")
def _midas():
    q, m = _nowcast_data()
    return pm.MIDAS("gy ~ gip", lags=12, weights="exp_almon").fit(q, m)


@case("disaggregation_chow_lin")
def _td():
    rng = np.random.default_rng(4)
    n = 240
    x = 100 + np.cumsum(rng.normal(0.5, 1, n))
    y = 2 * x + np.cumsum(rng.normal(0, 1, n))
    qi = pd.period_range("1960Q1", periods=n, freq="Q")
    hi = Dataset.from_frame(pd.DataFrame({"x": x}, index=qi))
    annual = pd.Series(y, index=qi).groupby(qi.year).sum()
    lo = Dataset.from_frame(pd.DataFrame({"gdp": annual.values}, index=pd.period_range("1960", periods=len(annual), freq="Y")))
    return pm.TemporalDisaggregation("gdp ~ x", method="chow-lin").fit(lo, hi)


@case("mixed_logit")
def _mixl():
    rng = np.random.default_rng(5)
    n, J = 500, 3
    cost = rng.normal(size=(n, J))
    t = rng.normal(size=(n, J))
    beta_t = -1 + 0.5 * rng.normal(size=(n, 1))
    u = -0.8 * cost + beta_t * t + rng.gumbel(size=(n, J))
    chosen = (u == u.max(1, keepdims=True)).astype(float)
    frame = pd.DataFrame({"id": np.repeat(np.arange(n), J), "alt": np.tile(np.arange(J), n), "cost": cost.ravel(),
                          "time": t.ravel(), "chosen": chosen.ravel()})
    return pm.mixed_logit(Dataset.from_frame(frame, entity=["id", "alt"]), "chosen", ["cost", "time"], random={"time": "normal"}, draws=200, seed=1)


# -- running ----------------------------------------------------------------------------------------------------------

def main(argv: list[str]) -> None:
    if "--list" in argv:
        print("\n".join(CASES))
        return
    repeat = 1
    if "--repeat" in argv:
        repeat = int(argv[argv.index("--repeat") + 1])
    profile = argv[argv.index("--profile") + 1] if "--profile" in argv else None
    names = [a for a in argv if a in CASES] or ([profile] if profile else list(CASES))
    cs(), ma()
    print(f"pymetrix {pm.__version__}, numpy {np.__version__}")
    for name in names:
        f = CASES[name]
        try:
            if profile == name:
                f()  # warm
                prof = cProfile.Profile()
                start = time.perf_counter()
                prof.runcall(f)
                print(f"{name:28s} {time.perf_counter() - start:8.3f} s (profiled) -> {name}.prof")
                prof.dump_stats(f"{name}.prof")
                continue
            f()  # warm
            times = []
            for _ in range(repeat):
                start = time.perf_counter()
                f()
                times.append(time.perf_counter() - start)
            print(f"{name:28s} {min(times):8.3f} s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{name:28s}   failed: {type(e).__name__}: {str(e)[:150]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
