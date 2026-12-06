"""Template models: small, standard models to learn from, check and copy.

    from pymetrix.models import templates
    nk = templates.new_keynesian()               # three equations: output gap, inflation, policy rate
    nk.check()                                   # steady state and Blanchard-Kahn
    solution = nk.solve()                        # decision rules, impulse responses, simulations
    system = nk.system()                         # state-space form, with the template's measurement equations
    system.filter(data)                          # the unobserved variables, from data
    templates.new_keynesian(phi=1.2).model       # change a parameter; .model is an ordinary Model to edit

Templates are examples, not classes to inherit: each is a ``Model`` of ordinary equations with calibrated
parameters, the shocks, their sizes, a starting guess for the steady state, and measurement equations that
link the model to the kind of data it is usually fitted to. Copy the equations to start a model of your own.

- ``new_keynesian``: the textbook three-equation model (Galí 2015, chapter 3), variables in percent
  deviations from the steady state, quarterly. Observed: annualised inflation, the policy rate, GDP growth.
- ``rbc``: the stochastic growth model with log utility, full depreciation of the time endowment and a
  technology shock (King, Plosser and Rebelo 1988), as in the Dynare examples. Variables in levels.
- ``gap_model``: a small semi-structural model of the kind used in central banks' quarterly projection
  systems (Berg, Karam and Laxton 2006): output gap, inflation with forward- and backward-looking terms, a
  policy rule, and the real interest rate. Observed: inflation and the policy rate; the output gap is
  unobserved, which is what the Kalman filter estimates.
- ``qpm``: the quarterly projection model of Berg, Karam and Laxton (2006) for a small open economy, as in the
  IMF's forecasting and policy analysis systems: IS curve, Phillips curve, uncovered interest parity and a
  forward-looking policy rule in gaps, the trends behind them (potential output and growth, the equilibrium real
  interest rate and real exchange rate, the inflation target) and a foreign block. Real GDP, the CPI and the nominal
  exchange rate are levels (100*log) on a balanced growth path (``Template.growth``), observed as they are, with the
  foreign output gap, CPI and interest rate and the policy rate. ``qpm(open=False)``: the closed economy.

    q = templates.qpm()                          # BKL's calibration for Canada (their how-to guide, Table 1)
    q.steady_state().growth                      # 100*log GDP grows by g_ss/4 a quarter, the CPI by pi_ss/4
    smoothed = q.system().filter(data)           # gaps and trends from the levels
    q.solve().solve(smoothed, ("2025Q1", "2027Q4"), Scenario(shift={"e_rs": {"2025Q1": 1.0}}))   # a policy scenario

The QPM's equations, with BKL's (how-to guide, IMF WP/06/81; the overview is WP/06/80, equations 1-5), in percent
(levels 100*log, rates and inflation a year):

    IS (eq. 1; App. II.A):  y_gap = beta_ld y_gap[+1] + beta_lag y_gap[-1] - beta_rrgap rr_gap[-1] + beta_zgap z_gap[-1]
                                    + beta_rw y_gap_rw + e_y_gap
    Phillips (eq. 2):       pi = alpha_pild pi4[+4] + (1 - alpha_pild) pi4[-1] + alpha_ygap y_gap[-1]
                                 + alpha_z (z - z[-1] - dz_bar/4) + e_pi
    UIP (eqs. 3-4):         z = delta_z z[+1] + (1 - delta_z)(z[-1] + dz_bar/2) - (rr - rr_rw - prem)/4 + e_z
    policy rule (eq. 5):    rs = gamma_rslag rs[-1] + (1 - gamma_rslag)(rr_bar + pi4 + gamma_pi (pi4[+4] - pi_tar[+4])
                                 + gamma_ygap y_gap) + e_rs
    premium (App. II.B):    prem = 4 (z_bar - z_bar[+1]) + rr_bar - rr_bar_rw
    potential (App. II.B):  4 (l_gdp_bar - l_gdp_bar[-1]) = g_bar + e_l_gdp_bar; g_bar, rr_bar, pi_tar: AR(1) to their
                            steady states; z_bar = z_bar[-1] + dz_bar/4 + e_z_bar, dz_bar AR(1)
    identities (App. II.C): l_gdp = l_gdp_bar + y_gap, rr = rs - pi[+1], pi = 4 (l_cpi - l_cpi[-1]), pi4 = l_cpi - l_cpi[-4],
                            z = l_s + l_cpi_rw - l_cpi, rr_gap = rr - rr_bar, z_gap = z - z_bar
    foreign: y_gap_rw, pi_rw, rs_rw and rr_bar_rw AR(1); rr_rw = rs_rw - pi_rw[+1]

The terms in dz_bar keep the path balanced when the equilibrium real exchange rate trends (BKL's footnote 16 notes the
issue); with ``dz_ss = 0`` and no trend shock they vanish and the equations are BKL's. BKL's Appendix II has the
equilibrium real exchange rate stationary around a constant; here it is a random walk with drift, as in later QPMs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from .._api import api
from ..errors import SpecificationError
from ..estimation import Equation
from ..metadata import Param, Role
from .measurement import MeasurementMap
from .model import Model

__all__ = ["Template", "gap_model", "new_keynesian", "qpm", "rbc"]


@dataclass(frozen=True, eq=False)
class Template:
    """A template model with what it needs to be solved and taken to data."""

    name: str
    model: Model
    shocks: tuple[str, ...]
    shock_sd: Mapping[str, float]
    measurement: MeasurementMap | None = None
    guess: Mapping[str, float] = field(default_factory=dict)
    description: str = ""
    labels: Mapping[str, str] = field(default_factory=dict)  # descriptions of variables, where given
    shock_corr: Mapping[Any, float] = field(default_factory=dict)  # correlations of the shocks, {(a, b): r}; none by default
    regimes: tuple[Any, ...] = ()  # known-date regimes (pymetrix.models.regimes), which solve, estimate and forecasts follow
    growth: bool = False  # a balanced growth path rather than a constant steady state (trending levels; pymetrix.models.growth)

    def __post_init__(self) -> None:
        if self.labels and hasattr(self.model, "with_labels"):  # its descriptions on the model, for its solutions' charts
            object.__setattr__(self, "model", self.model.with_labels(self.labels))

    def check(self, data: Any = None, span: Any = None) -> Any:
        return self.model.check(data, span, shocks=self.shocks, steady=True, guess=dict(self.guess) or None, growth=self.growth)

    def steady_state(self) -> Any:
        """The steady state, or with ``growth`` the balanced growth path (levels in the reference period, growth rates)."""
        return self.model.steady_state(guess=dict(self.guess) or None, growth=self.growth)

    @api()
    def solve(self, order: int = 1) -> Any:
        """The rational-expectations solution: first order (a ``LinearSolution``), or second order with the
        template's shock sizes (a ``SecondOrderSolution``: risk corrections, quadratic terms). A first-order solution
        keeps the template's ``regimes``: its ``solve(data, span)`` follows them unless given others. ``order=3`` gives
        the third order (a ``ThirdOrderSolution``: cubic terms, risk corrections to the responses)."""
        if order == 2:
            from .perturbation import second_order

            return second_order(self.model, self.shocks, self.shock_sd, steady=self.steady_state(), shock_corr=self.shock_corr or None)
        if order == 3:
            from .third_order import third_order

            return third_order(self.model, self.shocks, self.shock_sd, steady=self.steady_state(), shock_corr=self.shock_corr or None)
        if order != 1:
            raise SpecificationError("order is 1, 2 or 3")
        sol = self.model.linearize(self.steady_state(), shocks=self.shocks).solve()
        return replace(sol, regimes=tuple(self.regimes)) if self.regimes else sol

    @api()
    def system(self, measurement: MeasurementMap | None = None, shock_sd: Mapping[str, float] | None = None,
               measurement_sd: Mapping[str, float] | None = None) -> Any:
        """The state-space form (a ``StateSpaceSystem``): the template's measurement equations and shock sizes unless
        others are given (``shock_sd`` overrides some or all of the template's), with its shocks' correlations."""
        m = measurement or self.measurement
        if m is None:
            raise SpecificationError(f"the {self.name} template has no measurement equations; give some")
        return self.solve().system(m, {**self.shock_sd, **(shock_sd or {})}, measurement_sd, shock_corr=self.shock_corr or None)

    @api()
    def identification(self, params: Any = None, lags: int = 4, at: Mapping[str, float] | None = None,
                       elasticity: bool = False, measurement: MeasurementMap | None = None, regimes: Any = None,
                       span: Any = None) -> Any:
        """Whether data on the template's observables could tell ``params`` apart, before any data exist: Iskrev's
        test at its calibration and shock sizes (or ``at``), as ``estimate(data, params).identification(lags, at)``
        gives at the same point. With a sample ``span``, through known-date ``regimes`` (default: the template's own)
        as ``Model.identification``. An ``Identification``."""
        if regimes is None and span is not None:
            regimes = self.regimes or None
        return self.model.identification(measurement or self.measurement, params, self.shocks, self.shock_sd, lags, at,
                                         elasticity, guess=dict(self.guess) or None, growth=self.growth, regimes=regimes, span=span)

    @api()
    def estimate(self, data: Any, estimate: Any = None, priors: Mapping[str, Any] | None = None, span: Any = None,
                 measurement: MeasurementMap | None = None, **kw: Any) -> Any:
        """Estimate the template's parameters and shock sizes from data (a ``FittedModel``), with its measurement
        equations and shocks; its shock sizes (and correlations, ``shock_corr``) are the starting values. Unless
        ``regimes`` are given, the template's own: those that start inside the sample are estimated with, those
        after it are kept for the fit's forecasts (``FittedModel.ahead``)."""
        kw.setdefault("shock_corr", dict(self.shock_corr) or None)
        kw.setdefault("growth", self.growth)
        ahead: tuple[Any, ...] = ()
        if "regimes" not in kw and self.regimes:
            kw["regimes"], ahead = _within(self.regimes, data, span)
        fit = self.model.estimate(data, measurement or self.measurement, self.shocks, self.shock_sd, estimate, priors,
                                  span=span, guess=dict(self.guess) or None, **kw)
        return replace(fit, ahead=ahead) if ahead else fit

    @api()
    def dsge_var(self, data: Any, lags: int = 4, lambda_: Any = 1.0, lambdas: Any = None, estimate: Any = None,
                 priors: Mapping[str, Any] | None = None, span: Any = None, measurement: MeasurementMap | None = None,
                 **kw: Any) -> Any:
        """A DSGE-VAR(lambda) with the template's measurement equations, shocks and shock sizes (a ``FittedDSGEVAR``):
        ``Model.dsge_var``; see ``pymetrix.models.dsge_var``."""
        kw.setdefault("shock_corr", dict(self.shock_corr) or None)
        return self.model.dsge_var(data, measurement or self.measurement, lags, lambda_, lambdas, self.shocks, self.shock_sd,
                                   estimate, priors, span=span, guess=dict(self.guess) or None, **kw)

    def __repr__(self) -> str:
        return f"<Template {self.name}: {len(self.model.endogenous)} equations, shocks {', '.join(self.shocks)}>"


def _within(regimes: Any, data: Any, span: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """The regimes that start by the sample's last period (estimated with), and those after it (for forecasts)."""
    import pandas as pd

    from .regimes import _period

    index = data.frame.index[data.sample_mask(span)]
    index = index if isinstance(index, pd.PeriodIndex) else pd.PeriodIndex(index)
    last = index[-1]
    inside = tuple(r for r in regimes if _period(r.start, index.freq, "the regime start") <= last)
    return inside, tuple(r for r in regimes if r not in inside)


def _bounded(name: str, low: float, high: float) -> Param:
    return Param(name, bounds=(low, high))


@api("pymetrix:templates.new_keynesian")
def new_keynesian(sigma: float = 1.0, beta: float = 0.99, kappa: float = 0.1, rho: float = 0.8, phi_pi: float = 1.5,
                  phi_y: float = 0.5, pi_ss: float = 2.0, r_ss: float = 1.0, growth: float = 2.0,
                  shock_sd: Mapping[str, float] | None = None, lower_bound: float | None = None) -> Template:
    """The three-equation New Keynesian model. ``phi_pi`` above one satisfies the Taylor principle;
    below one the solution is not unique (``check()`` says so). ``lower_bound`` (percent a year, e.g. 0) puts an
    effective lower bound on the policy rate: ``i ~ max(rule, i_floor)``, solved by ``occbin``."""
    params = {"sigma": sigma, "beta": beta, "kappa": kappa, "rho": rho, "phi_pi": phi_pi, "phi_y": phi_y}
    rule = "rho*i[-1] + (1 - rho)*(phi_pi*pi + phi_y*y) + ei"
    policy_params: list[Any] = [_bounded("rho", 0, 1), "phi_pi", "phi_y"]
    if lower_bound is not None:  # the annual rate r_ss + pi_ss + 4 i is at least lower_bound
        params["i_floor"] = (lower_bound - r_ss - pi_ss) / 4
        rule = f"max({rule}, i_floor)"
        policy_params.append("i_floor")
    model = Model([
        Equation("y ~ y[+1] - (1/sigma)*(i - pi[+1]) + ey", params=[_bounded("sigma", 0, 1e9)], name="IS"),
        Equation("pi ~ beta*pi[+1] + kappa*y + epi", params=[_bounded("beta", 0, 1), _bounded("kappa", 0, 1e9)], name="Phillips"),
        Equation(f"i ~ {rule}", params=policy_params, name="policy"),
    ], params=params, roles={"ey": Role.SHOCK, "epi": Role.SHOCK, "ei": Role.SHOCK})
    measurement = MeasurementMap(
        ["infl = pi_ss + 4*pi", "rate = r_ss + pi_ss + 4*i", "growth = g + 4*(y - y[-1])"],
        params={"pi_ss": pi_ss, "r_ss": r_ss, "g": growth},
        units={"infl": "percent a year", "rate": "percent a year", "growth": "percent a year"},
        labels={"infl": "inflation", "rate": "policy interest rate", "growth": "GDP growth"},
    )
    return Template("new_keynesian", model, ("ey", "epi", "ei"), dict(shock_sd or {"ey": 0.5, "epi": 0.3, "ei": 0.2}), measurement,
                    description="Output gap, inflation and the policy rate in percent deviations; quarterly.")


@api("pymetrix:templates.rbc")
def rbc(alpha: float = 0.33, beta: float = 0.99, delta: float = 0.025, shock_sd: Mapping[str, float] | None = None) -> Template:
    """The stochastic growth model: consumption, capital (end of period) and output, with a technology shock."""
    model = Model([
        Equation("c ~ c[+1] / (beta*(1 + alpha*k^(alpha - 1) - delta))", params=["alpha", "beta", "delta"], name="Euler"),
        Equation("y ~ exp(e)*k[-1]^alpha", params=["alpha"], name="production"),
        Equation("k ~ y + (1 - delta)*k[-1] - c", params=["delta"], name="capital"),
    ], params={"alpha": alpha, "beta": beta, "delta": delta}, roles={"e": Role.SHOCK})
    k = ((1 / beta - 1 + delta) / alpha) ** (1 / (alpha - 1))
    guess = {"k": k, "y": k**alpha, "c": k**alpha - delta * k}
    measurement = MeasurementMap(["log_y = log(y)", "log_c = log(c)"], labels={"log_y": "log output", "log_c": "log consumption"})
    return Template("rbc", model, ("e",), dict(shock_sd or {"e": 0.01}), measurement, guess,
                    description="Consumption, capital and output in levels, with a technology shock.")


@api("pymetrix:templates.gap_model")
def gap_model(a1: float = 0.75, a2: float = 0.1, a3: float = 0.1, b1: float = 0.25, b2: float = 0.2, g1: float = 0.7,
              g2: float = 1.5, g3: float = 0.5, rr_bar: float = 1.0, pi_target: float = 2.0,
              shock_sd: Mapping[str, float] | None = None) -> Template:
    """A small semi-structural projection model: output gap, inflation (percent a year), policy rate, real rate."""
    params = {"a1": a1, "a2": a2, "a3": a3, "b1": b1, "b2": b2, "g1": g1, "g2": g2, "g3": g3, "rr_bar": rr_bar, "pi_target": pi_target}
    model = Model([
        Equation("y_gap ~ a1*y_gap[-1] + a2*y_gap[+1] - a3*(rr[-1] - rr_bar) + e_y", params=["a1", "a2", "a3", "rr_bar"], name="aggregate demand"),
        Equation("pi ~ b1*pi[+1] + (1 - b1)*pi[-1] + b2*y_gap + e_pi", params=["b1", "b2"], name="Phillips"),
        Equation("i ~ g1*i[-1] + (1 - g1)*(rr_bar + pi[+1] + g2*(pi[+1] - pi_target) + g3*y_gap) + e_i",
                 params=["g1", "g2", "g3", "rr_bar", "pi_target"], name="policy"),
        Equation("rr = i - pi[+1]", name="real rate"),
    ], params=params, roles={"e_y": Role.SHOCK, "e_pi": Role.SHOCK, "e_i": Role.SHOCK})
    measurement = MeasurementMap(["infl = pi", "rate = i"], errors={"infl": 0.1},
                                 labels={"infl": "inflation, percent a year", "rate": "policy interest rate"})
    guess = {"y_gap": 0.0, "pi": pi_target, "i": rr_bar + pi_target, "rr": rr_bar}
    return Template("gap_model", model, ("e_y", "e_pi", "e_i"), dict(shock_sd or {"e_y": 0.5, "e_pi": 0.6, "e_i": 0.3}),
                    measurement, guess, description="Output gap (unobserved), inflation, policy rate and real rate.")


# The QPM's parameters: name -> (bounds, description). "BKL" is Berg, Karam and Laxton (2006b), the how-to guide, whose
# Table 1 (p. 51) gives the behavioural values for Canada; the steady-state values are close to the end of its baseline
# (Table 3, p. 52: Canadian inflation 2, GDP growth about 3, short rate 4.7; US inflation 2.5, short rate 4.8). The
# persistence of the trends and the foreign block, and the shock sizes, are pymetrix's: BKL publish none.
_QPM_PARAMS: dict[str, tuple[tuple[float, float], str]] = {
    "beta_ld": ((0, 1), "IS curve: lead of the output gap (BKL Table 1: 0.10)"),
    "beta_lag": ((0, 1), "IS curve: lag of the output gap (BKL Table 1: 0.85)"),
    "beta_rrgap": ((0, 1e9), "IS curve: lagged real interest-rate gap (BKL Table 1: 0.10)"),
    "beta_zgap": ((0, 1e9), "IS curve: lagged real exchange-rate gap (BKL Table 1: 0.05)"),
    "beta_rw": ((0, 1e9), "IS curve: foreign output gap (BKL Table 1: 0.25)"),
    "alpha_pild": ((0, 1), "Phillips curve: weight on year-on-year inflation four quarters ahead (BKL Table 1: 0.20)"),
    "alpha_ygap": ((0, 1e9), "Phillips curve: lagged output gap (BKL Table 1: 0.30)"),
    "alpha_z": ((0, 1e9), "Phillips curve: change in the real exchange rate, imported inflation (BKL Table 1: 0.10)"),
    "delta_z": ((0, 1), "UIP: weight on the model-consistent expected exchange rate (BKL Table 1: 0.50)"),
    "gamma_rslag": ((0, 1), "policy rule: lagged policy rate (BKL Table 1: 0.50)"),
    "gamma_pi": ((0, 1e9), "policy rule: inflation gap four quarters ahead, year on year (BKL Table 1: 2.0)"),
    "gamma_ygap": ((0, 1e9), "policy rule: output gap (BKL Table 1: 0.50)"),
    "pi_ss": ((-1e9, 1e9), "inflation target in the steady state, percent a year"),
    "g_ss": ((-1e9, 1e9), "potential output growth in the steady state, percent a year"),
    "rr_bar_ss": ((-1e9, 1e9), "equilibrium real interest rate in the steady state, percent a year"),
    "dz_ss": ((-1e9, 1e9), "trend real depreciation in the steady state, percent a year"),
    "rho_g": ((0, 1), "persistence of potential output growth"),
    "rho_rr_bar": ((0, 1), "persistence of the equilibrium real interest rate"),
    "rho_pi_tar": ((0, 1), "persistence of the inflation target"),
    "rho_dz_bar": ((0, 1), "persistence of the trend in the equilibrium real exchange rate"),
    "rho_y_rw": ((0, 1), "persistence of the foreign output gap (as BKL Table 2's lag of the US gap, 0.85)"),
    "rho_pi_rw": ((0, 1), "persistence of foreign inflation"),
    "rho_rs_rw": ((0, 1), "persistence of the foreign interest rate"),
    "rho_rr_bar_rw": ((0, 1), "persistence of the foreign equilibrium real interest rate"),
    "pi_rw_ss": ((-1e9, 1e9), "foreign inflation in the steady state, percent a year"),
    "rr_bar_rw_ss": ((-1e9, 1e9), "foreign equilibrium real interest rate in the steady state, percent a year"),
}
_QPM_OPEN_ONLY = ("beta_zgap", "beta_rw", "alpha_z", "delta_z", "dz_ss", "rho_dz_bar", "rho_y_rw", "rho_pi_rw", "rho_rs_rw",
                  "rho_rr_bar_rw", "pi_rw_ss", "rr_bar_rw_ss")
_QPM_SHOCKS = {  # shock -> (standard deviation, open economy only)
    "e_y_gap": (0.5, False), "e_pi": (1.0, False), "e_rs": (0.5, False), "e_z": (2.0, True),
    "e_l_gdp_bar": (0.5, False), "e_g_bar": (0.1, False), "e_rr_bar": (0.1, False), "e_pi_tar": (0.1, False),
    "e_z_bar": (0.5, True), "e_dz_bar": (0.2, True),
    "e_y_gap_rw": (0.5, True), "e_pi_rw": (1.0, True), "e_rs_rw": (0.5, True), "e_rr_bar_rw": (0.1, True),
}
_QPM_LABELS = {
    "y_gap": "output gap, percent of potential", "l_gdp": "real GDP, 100*log", "l_gdp_bar": "potential output, 100*log",
    "g_bar": "potential output growth, percent a year", "pi": "CPI inflation, quarter on quarter, percent a year",
    "pi4": "CPI inflation, year on year, percent", "l_cpi": "CPI, 100*log", "pi_tar": "inflation target, percent a year",
    "rs": "policy interest rate, percent a year", "rr": "real interest rate, percent a year",
    "rr_bar": "equilibrium real interest rate, percent a year", "rr_gap": "real interest-rate gap, percentage points",
    "z": "real exchange rate, 100*log (up: depreciation)", "z_bar": "equilibrium real exchange rate, 100*log",
    "dz_bar": "trend real depreciation, percent a year", "z_gap": "real exchange-rate gap, percent",
    "prem": "equilibrium risk premium, percent a year", "l_s": "nominal exchange rate, 100*log (domestic per foreign)",
    "y_gap_rw": "foreign output gap, percent", "pi_rw": "foreign inflation, percent a year", "l_cpi_rw": "foreign CPI, 100*log",
    "rs_rw": "foreign interest rate, percent a year", "rr_rw": "foreign real interest rate, percent a year",
    "rr_bar_rw": "foreign equilibrium real interest rate, percent a year",
    "dl_gdp": "real GDP growth, quarter on quarter, percent a year",
    "dl_s": "nominal depreciation, quarter on quarter, percent a year",
}


@api("pymetrix:templates.qpm")
def qpm(open: bool = True, beta_ld: float = 0.10, beta_lag: float = 0.85, beta_rrgap: float = 0.10, beta_zgap: float = 0.05,
        beta_rw: float = 0.25, alpha_pild: float = 0.20, alpha_ygap: float = 0.30, alpha_z: float = 0.10, delta_z: float = 0.50,
        gamma_rslag: float = 0.50, gamma_pi: float = 2.0, gamma_ygap: float = 0.50, pi_ss: float = 2.0, g_ss: float = 3.0,
        rr_bar_ss: float = 2.7, dz_ss: float = 0.0, rho_g: float = 0.9, rho_rr_bar: float = 0.9, rho_pi_tar: float = 0.9,
        rho_dz_bar: float = 0.9, rho_y_rw: float = 0.85, rho_pi_rw: float = 0.8, rho_rs_rw: float = 0.8,
        rho_rr_bar_rw: float = 0.9, pi_rw_ss: float = 2.5, rr_bar_rw_ss: float = 2.3,
        shock_sd: Mapping[str, float] | None = None) -> Template:
    """The quarterly projection model (QPM) of Berg, Karam and Laxton (2006), for a small open economy: an IS curve, a
    Phillips curve, uncovered interest parity with partly backward-looking expectations and a forward-looking policy
    rule, in gaps from the trends (potential output and its growth, the equilibrium real interest rate, the equilibrium
    real exchange rate and its trend, the inflation target), with a foreign block (output gap, inflation, interest rate).
    Real GDP, the CPI and the nominal exchange rate are levels (100*log) on a balanced growth path, observed as they are.
    ``open=False`` is the closed economy: no exchange rate and no foreign block. Defaults: BKL's calibration for Canada."""
    values = {k: v for k, v in locals().items() if k in _QPM_PARAMS}
    if not open:
        values = {k: v for k, v in values.items() if k not in _QPM_OPEN_ONLY}
    used: set[str] = set()

    def eq(text: str, name: str, *params: str) -> Equation:
        listed: list[Any] = [p if p in used else Param(p, label=_QPM_PARAMS[p][1], bounds=_QPM_PARAMS[p][0]) for p in params]
        used.update(params)  # each parameter's description given once
        return Equation(text, params=listed, name=name)

    foreign = " + beta_zgap*z_gap[-1] + beta_rw*y_gap_rw" if open else ""
    imported = " + alpha_z*(z - z[-1] - dz_bar/4)" if open else ""
    eqs = [
        eq(f"y_gap ~ beta_ld*y_gap[+1] + beta_lag*y_gap[-1] - beta_rrgap*rr_gap[-1]{foreign} + e_y_gap", "IS curve",
           "beta_ld", "beta_lag", "beta_rrgap", *(("beta_zgap", "beta_rw") if open else ())),
        eq(f"pi ~ alpha_pild*pi4[+4] + (1 - alpha_pild)*pi4[-1] + alpha_ygap*y_gap[-1]{imported} + e_pi", "Phillips curve",
           "alpha_pild", "alpha_ygap", *(("alpha_z",) if open else ())),
        eq("rs ~ gamma_rslag*rs[-1] + (1 - gamma_rslag)*(rr_bar + pi4 + gamma_pi*(pi4[+4] - pi_tar[+4]) + gamma_ygap*y_gap) + e_rs",
           "policy rule", "gamma_rslag", "gamma_pi", "gamma_ygap"),
        Equation("rr = rs - pi[+1]", name="real interest rate"),
        Equation("rr_gap = rr - rr_bar", name="real interest-rate gap"),
        Equation("l_gdp = l_gdp_bar + y_gap", name="output"),
        Equation("l_gdp_bar = l_gdp_bar[-1] + (g_bar + e_l_gdp_bar)/4", name="potential output"),
        eq("g_bar ~ rho_g*g_bar[-1] + (1 - rho_g)*g_ss + e_g_bar", "potential growth", "rho_g", "g_ss"),
        eq("rr_bar ~ rho_rr_bar*rr_bar[-1] + (1 - rho_rr_bar)*rr_bar_ss + e_rr_bar", "equilibrium real rate", "rho_rr_bar", "rr_bar_ss"),
        eq("pi_tar ~ rho_pi_tar*pi_tar[-1] + (1 - rho_pi_tar)*pi_ss + e_pi_tar", "inflation target", "rho_pi_tar", "pi_ss"),
        Equation("l_cpi = l_cpi[-1] + pi/4", name="CPI"),
        Equation("pi4 = (pi + pi[-1] + pi[-2] + pi[-3])/4", name="year-on-year inflation"),
    ]
    if open:
        eqs += [
            eq("z ~ delta_z*z[+1] + (1 - delta_z)*(z[-1] + dz_bar/2) - (rr - rr_rw - prem)/4 + e_z", "UIP", "delta_z"),
            Equation("z_gap = z - z_bar", name="real exchange-rate gap"),
            Equation("z_bar = z_bar[-1] + dz_bar/4 + e_z_bar", name="equilibrium real exchange rate"),
            eq("dz_bar ~ rho_dz_bar*dz_bar[-1] + (1 - rho_dz_bar)*dz_ss + e_dz_bar", "trend real depreciation", "rho_dz_bar", "dz_ss"),
            Equation("prem = 4*(z_bar - z_bar[+1]) + rr_bar - rr_bar_rw", name="equilibrium risk premium"),
            Equation("l_s = z + l_cpi - l_cpi_rw", name="nominal exchange rate"),
            eq("y_gap_rw ~ rho_y_rw*y_gap_rw[-1] + e_y_gap_rw", "foreign output gap", "rho_y_rw"),
            eq("pi_rw ~ rho_pi_rw*pi_rw[-1] + (1 - rho_pi_rw)*pi_rw_ss + e_pi_rw", "foreign inflation", "rho_pi_rw", "pi_rw_ss"),
            eq("rr_bar_rw ~ rho_rr_bar_rw*rr_bar_rw[-1] + (1 - rho_rr_bar_rw)*rr_bar_rw_ss + e_rr_bar_rw", "foreign equilibrium real rate",
               "rho_rr_bar_rw", "rr_bar_rw_ss"),
            eq("rs_rw ~ rho_rs_rw*rs_rw[-1] + (1 - rho_rs_rw)*(rr_bar_rw + pi_rw_ss) + e_rs_rw", "foreign interest rate", "rho_rs_rw", "pi_rw_ss"),
            Equation("rr_rw = rs_rw - pi_rw[+1]", name="foreign real interest rate"),
            Equation("l_cpi_rw = l_cpi_rw[-1] + pi_rw/4", name="foreign CPI"),
        ]
    shocks = tuple(s for s, (_, open_only) in _QPM_SHOCKS.items() if open or not open_only)
    model = Model(eqs, params=values, roles={s: Role.SHOCK for s in shocks})
    observed = {"obs_l_gdp": "l_gdp", "obs_l_cpi": "l_cpi", "obs_rs": "rs"}
    reported = {"dl_gdp": "4*(l_gdp - l_gdp[-1])"}
    if open:
        observed.update(obs_l_s="l_s", obs_y_gap_rw="y_gap_rw", obs_l_cpi_rw="l_cpi_rw", obs_rs_rw="rs_rw")
        reported["dl_s"] = "4*(l_s - l_s[-1])"
    measurement = MeasurementMap([f"{o} = {v}" for o, v in observed.items()], reported=[f"{k} = {v}" for k, v in reported.items()],
                                 labels={**{o: _QPM_LABELS[v] for o, v in observed.items()}, **{k: _QPM_LABELS[k] for k in reported}})
    rr_rw, pi_rw = values.get("rr_bar_rw_ss", 0.0), values.get("pi_rw_ss", 0.0)
    guess = {"y_gap": 0.0, "l_gdp": 0.0, "l_gdp_bar": 0.0, "g_bar": g_ss, "pi": pi_ss, "pi4": pi_ss, "l_cpi": 0.0, "pi_tar": pi_ss,
             "rs": rr_bar_ss + pi_ss, "rr": rr_bar_ss, "rr_bar": rr_bar_ss, "rr_gap": 0.0}
    if open:
        guess.update(z=0.0, z_bar=0.0, z_gap=0.0, dz_bar=dz_ss, prem=rr_bar_ss - rr_rw - dz_ss, l_s=0.0, y_gap_rw=0.0, pi_rw=pi_rw,
                     rs_rw=rr_rw + pi_rw, rr_rw=rr_rw, rr_bar_rw=rr_rw, l_cpi_rw=0.0)
    sd = {s: _QPM_SHOCKS[s][0] for s in shocks}
    sd.update(shock_sd or {})
    labels = {k: v for k, v in _QPM_LABELS.items() if k in model.endogenous}
    return Template("qpm", model, shocks, sd, measurement, guess, labels=labels, growth=True,
                    description=f"Berg, Karam and Laxton's quarterly projection model, {'open' if open else 'closed'} economy: "
                                "gaps, trends and levels; quarterly.")
