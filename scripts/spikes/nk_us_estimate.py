"""Spike: can the nk_estimation demo's steps run on US data? Each step a dialog command, as in the demo.

    python scripts/spikes/nk_us_data.py nk_us_data.csv          # once: FRED -> the three observables
    python scripts/spikes/nk_us_estimate.py nk_us_data.csv [START END [phi_y]] [--ar] [--phiy] [--draws=N] [--nuts]
                                                            [--seed=N] [--quick]

--ar: AR(1) demand and cost-push disturbances (estimates rho_y, rho_pi); --phiy: estimate phi_y too; --quick: one
optimisation start instead of three runs (calibrated start, a far start, 8 starts from the priors).

The template observes GDP growth; the US data are the CBO output gap, so the measurement gets ``gap = gap_ss + y``
(the model's y is the gap in percent) in place of growth. Steady-state constants are the sample means, so the
model fits demeaned data, as the template's own measurement (pi_ss, r_ss) does.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from pymetrix.commands import (CheckIdentification, DataContributions, EstimateModel, LoadTemplate, ModelImpulseResponses,
                               RunMCMC, Session)

path = sys.argv[1]
args = [a for a in sys.argv[2:] if not a.startswith("--")]
start, end = (args[0], args[1]) if len(args) > 1 else ("1985Q1", "2019Q4")
phi_y = args[2] if len(args) > 2 else "0.125"
frame = pd.read_csv(path, index_col=0)
frame.index = pd.PeriodIndex(frame.index, freq="Q", name="time")
frame = frame.loc[start:end]
means = frame.mean()

# Priors (mean, sd as in Dynare) and where they come from
PRIORS = {
    "kappa": ("Gamma(0.5, 0.25)", "Herbst-Schorfheide (2016), small-scale NK (after An-Schorfheide 2007)"),
    "rho": ("Beta(0.75, 0.1)", "Smets-Wouters (2007), interest-rate smoothing"),
    "phi_pi": ("Normal(1.5, 0.25)", "Smets-Wouters (2007), r_pi"),
    "sd_ey": ("InvGamma1(0.5, inf)", "loose inverse gamma, as the demo's sd_ei (SW2007 form)"),
    "sd_epi": ("InvGamma1(0.2, inf)", "loose inverse gamma, as the demo's sd_ei (SW2007 form)"),
    "sd_ei": ("InvGamma1(0.2, inf)", "loose inverse gamma, as the demo's sd_ei (SW2007 form)"),
}
AR = "--ar" in sys.argv
if AR:
    PRIORS["rho_y"] = ("Beta(0.5, 0.2)", "Smets-Wouters (2007), shock persistence")
    PRIORS["rho_pi"] = ("Beta(0.5, 0.2)", "Smets-Wouters (2007), shock persistence")
    PRIORS["sd_ey"] = ("InvGamma1(0.2, inf)", PRIORS["sd_ey"][1])
if "--phiy" in sys.argv:
    PRIORS["phi_y"] = ("Normal(0.125, 0.05)", "Smets-Wouters (2007), r_y (quarterly rate)")
ESTIMATE = ", ".join(PRIORS)
PRIOR_TEXT = "; ".join(f"{k}={v[0]}" for k, v in PRIORS.items())
clock: dict[str, float] = {}


def timed(label: str, fn: object) -> object:
    t = time.perf_counter()
    out = fn()
    clock[label] = time.perf_counter() - t
    print(f"[{label}: {clock[label]:.1f}s]", flush=True)
    return out


s = Session()
s.run(LoadTemplate("new_keynesian", params=f"phi_y={phi_y}", name="nk"))
s.run(LoadTemplate("new_keynesian", params=f"phi_y={phi_y}, kappa=0.03, rho=0.4, phi_pi=2.5",
                   shock_sd="ey=1.5, epi=0.6, ei=0.6", name="nk_alt"))
s.run_code(f'''from dataclasses import replace
from pymetrix_macro.measurement import MeasurementMap
_m = MeasurementMap(["gap = gap_ss + y", "infl = pi_ss + 4*pi", "rate = r_ss + pi_ss + 4*i"],
                    params={{"gap_ss": {means.gap:.6f}, "pi_ss": {means.infl:.6f}, "r_ss": {means.rate - means.infl:.6f}}},
                    units={{"gap": "percent of potential", "infl": "percent a year", "rate": "percent a year"}},
                    labels={{"gap": "output gap", "infl": "inflation", "rate": "policy interest rate"}})
nk = replace(nk, measurement=_m)
nk_alt = replace(nk_alt, measurement=_m)
if {AR!r}:
    from pymetrix import Model
    from pymetrix.estimation import Equation
    from pymetrix.metadata import Param, Role
    def _ar(t, start):
        params = {{**dict(t.model.params), "rho_y": start, "rho_pi": start}}
        b = lambda n, lo, hi: Param(n, bounds=(lo, hi))
        m = Model([
            Equation("y ~ y[+1] - (1/sigma)*(i - pi[+1]) + uy", params=[b("sigma", 0, 1e9)], name="IS"),
            Equation("pi ~ beta*pi[+1] + kappa*y + upi", params=[b("beta", 0, 1), b("kappa", 0, 1e9)], name="Phillips"),
            Equation("i ~ rho*i[-1] + (1 - rho)*(phi_pi*pi + phi_y*y) + ei", params=[b("rho", 0, 1), "phi_pi", "phi_y"], name="policy"),
            Equation("uy ~ rho_y*uy[-1] + ey", params=[b("rho_y", 0, 1)], name="demand"),
            Equation("upi ~ rho_pi*upi[-1] + epi", params=[b("rho_pi", 0, 1)], name="cost_push"),
        ], params=params, roles={{"ey": Role.SHOCK, "epi": Role.SHOCK, "ei": Role.SHOCK}})
        return replace(t, model=m)
    nk = _ar(nk, 0.5)
    nk_alt = _ar(nk_alt, 0.9)
import pandas as pd
from pymetrix import Dataset
_f = pd.read_csv({path!r}, index_col=0)
_f.index = pd.PeriodIndex(_f.index, freq="Q", name="time")
data = Dataset.from_frame(_f.loc["{start}":"{end}"])''')

fits = {}
MODE_RUNS = (("nk", 1), ("nk_alt", 1), ("nk", 8)) if "--quick" not in sys.argv else (("nk", 1),)
DRAWS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--draws=")), 1000))
SAMPLER = "nuts" if "--nuts" in sys.argv else "rwmh"
MCMC_SEED = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--seed=")), 1))
for src, starts in MODE_RUNS:
    label = f"mode:{src}:starts={starts}"
    name = f"est_{src}_{starts}"
    timed(label, lambda: s.run(EstimateModel(src, estimate=ESTIMATE, priors=PRIOR_TEXT, starts=starts, seed=3, name=name)))
    f = s[name]
    fits[label] = f
    print(label, {k: round(float(v), 4) for k, v in zip(f.params.names, f.params.values)},
          "logpost", round(float(f.stats.get("logpost", np.nan)), 3), "loglik", round(float(f.stats.get("loglike", np.nan)), 3))
    cov = np.asarray(f.params.cov)
    ev = np.linalg.eigvalsh((cov + cov.T) / 2)
    print("   cov eigenvalues min/max", ev.min(), ev.max(), "| se", dict(zip(f.params.names, np.sqrt(np.clip(np.diag(cov), 0, None)).round(4))))
    print("   stats", {k: v for k, v in f.stats.items()})

est = "est_nk_1"
print(s[est].summary())
timed(f"mcmc {SAMPLER} {DRAWS}x2", lambda: s.run(RunMCMC(est, draws=DRAWS, chains=2, seed=MCMC_SEED, sampler=SAMPLER, name="posterior")))
p = s["posterior"]
print(p.summary())
print("acceptance", p.acceptance)
_tab = p.summary().to_frame() if hasattr(p.summary(), "to_frame") else None
if _tab is not None:
    print("SUMMARY phi_pi mean %.3f | max R-hat %.3f | min eff draws %d" % (p.mean["phi_pi"], _tab["R-hat"].astype(float).max(), _tab["eff. draws"].astype(float).min()))
timed("identification", lambda: s.run(CheckIdentification(est)))
print(s["identification"].summary())
timed("contributions", lambda: s.run(DataContributions(est, horizon=8)))
print(s["contributions"].summary())
s.run_code(f"post_solution = {est}.solution")
timed("irf (mode, dialog)", lambda: s.run(ModelImpulseResponses("post_solution", "ei", periods=12, estimates=est, name="irf_ei")))
print("data first-order autocorrelation", {c: round(float(frame[c].autocorr()), 3) for c in frame})
irf = timed("irf (posterior bands, 200 draws)", lambda: s["posterior"].irf(periods=12))
print(type(irf).__name__, getattr(irf, "summary", lambda: "")())
print("timings", {k: round(v, 1) for k, v in clock.items()})
