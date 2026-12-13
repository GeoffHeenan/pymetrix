# Spike: the nk_estimation demo on US data

**Verdict: GO**, under three conditions: (1) observe the output gap with a measurement change, (2) keep phi_y fixed at
0.125, and (3) preferably add AR(1) demand and cost-push shocks. The estimation runs robustly on 1985Q1–2019Q4 US data.
It finds a single mode from every start, the Hessian is well behaved, MCMC converges, and the run is short. The headline
number (phi_pi) depends on the model choices below, so the demo's text has to state them.

Scripts: `nk_us_data.py` (FRED → observables) and `nk_us_estimate.py` (each step a dialog command, as in the demo).
Machine: 4 cores. Times are for this container.

## Data (FRED, read through `Dataset.read("fred://...")`)

| observable | definition | 1985–2019 mean | AR(1) |
|---|---|---|---|
| `gap` | 100·log(GDPC1/GDPPOT) | −0.49 | 0.95 |
| `infl` | 400·Δlog(PCEPI, quarterly average) | 2.15 | 0.44 |
| `rate` | FEDFUNDS, quarterly average | 3.59 | 0.99 |

**Connector bug (must fix before a live/refresh path):** FRED's CSV endpoint drops connections whose User-Agent is
`pymetrix/<version>`. That makes `read_fred` fail with `RemoteDisconnected`. curl's and Python-urllib's default UAs get
HTTP 200; `Mozilla/5.0` also fails. The spike swaps only the UA through `pymetrix.ext.connectors._get` (the seam the
tests replace). The QPM demo's `live=True` FRED read likely hits the same bug. No API key is involved: fredgraph.csv
needs none, and api.stlouisfed.org is not allowed by this environment's network policy anyway.

## 1. Mapping onto the template

The template observes `infl = pi_ss + 4*pi`, `rate = r_ss + pi_ss + 4*i` and `growth = g + 4*(y - y[-1])`. Its `y` is
already the output gap in percent, so the minimal change is to swap `growth` for **`gap = gap_ss + y`**. The constants
are the sample means: `gap_ss = mean(gap)`, `pi_ss = mean(infl)`, `r_ss = mean(rate) - mean(infl)`, which is the same
as demeaning. The spike does this as `replace(nk, measurement=MeasurementMap([...]))` in a typed step. For the demo it
belongs in the template, as an option such as `observe="gap"`. The EstimateModel dialog cannot take a measurement
override.

## 2. Settings and priors

Fixed: sigma = 1, beta = 0.99, **phi_y = 0.125**. The template's 0.5 multiplies a quarterly rate, which is 2.0 annualised.
0.125 is Taylor's 0.5 annualised and is SW2007's prior mean for r_y.

| param | prior (mean, sd) | source |
|---|---|---|
| kappa | Gamma(0.5, 0.25) | Herbst–Schorfheide (2016) small-scale NK, after An–Schorfheide (2007). *Check the exact table values before shipping.* |
| rho | Beta(0.75, 0.10) | Smets–Wouters (2007), interest-rate smoothing |
| phi_pi | Normal(1.5, 0.25) | Smets–Wouters (2007), r_π |
| sd_ey, sd_epi, sd_ei | InvGamma1(0.5 / 0.2 / 0.2, inf) | loose inverse gamma, same form as the current demo (SW2007 uses InvGamma) |
| rho_y, rho_pi (AR variant) | Beta(0.5, 0.2) | Smets–Wouters (2007), shock persistence |

## 3–6. Results, 1985Q1–2019Q4

| | A: template (i.i.d. shocks) | B: AR(1) demand and cost-push shocks |
|---|---|---|
| log likelihood at mode | −747.8 | **−445.4** |
| same mode from calibrated / far start / 8 prior draws | yes (identical to 4 d.p.) | yes |
| Hessian: covariance eigenvalues | 7e-5 … 0.046, positive definite | 3e-5 … 0.031, positive definite |
| mode time | 0.7 s (8 starts: 1.5 s) | 0.7 s (8 starts: 15 s) |
| RWMH 1000×2: time, acceptance | 6.5–7.4 s, 0.20–0.31 | 6–7 s, 0.23–0.36 |
| RWMH 1000×2: max R-hat over seeds 1, 2, 3 | 1.077 / 1.043 / 1.036; min eff. draws 47 | **1.08 / 1.15 / 1.08; min eff. 5–13: not converged** |
| RWMH 3000×2 | n/a | 15–18 s, max R-hat 1.02–1.03, min eff. 100–150 |
| NUTS 500×2 | n/a | 22–23 s, R-hat 1.00, eff. draws ~800 |
| whole script, one start (wall) | 9.4 s | 18.5 s (3000×2) |
| **phi_pi posterior mean [90% HPD]** | **1.78 [1.57, 2.04]**, prior 1.5 ± 0.25 | **2.37 [2.13, 2.63]** |
| kappa | 0.28 [0.20, 0.35] | 0.66 [0.44, 0.89] |
| rho | 0.73 | 0.85 |
| CheckIdentification | full rank 6/6; rho and phi_pi flagged "highly collinear" (pairwise 0.92) | full rank 8/8; kappa↔sd_epi (0.999), rho_y↔sd_ey, rho_pi↔kappa, rho flagged collinear; condition number 2.1e3 |
| DataContributions (h = 8), IRFs (dialog at mode; posterior bands, 200 draws) | run, under 0.3 s | run, under 0.3 s |

phi_pi's posterior is above 1 in both variants and has moved from its prior: its sd is 0.14 against the prior's 0.25.
In B the mean has moved by about 3.5 prior sds.

### Caveats that matter for the demo

* **A is badly misspecified.** With i.i.d. shocks the model has almost no persistence. Responses die within 2 quarters,
  the demand shock's sd is 3.2%, and the smoothed `y` equals the observed gap exactly, so DataContributions for y is
  trivially "all from gap". It runs, but it teaches little. B improves the log likelihood by about 300 for two
  parameters and gives sensible persistent responses.
* **phi_pi depends on phi_y.** With phi_y = 0.5 (the template default), phi_pi falls to 0.90 in A and 1.17 in B.
  Estimating phi_y with an N(0.125, 0.05) prior pushes it to about 0.32, six prior sds above its mean, with phi_pi about
  0.93–1.17 and kappa about 0.01. In B with phi_y estimated the posterior is **bimodal**:
  * phi_pi 2.33, kappa 0.77, log posterior −449.8 (the better mode)
  * phi_pi 1.12, kappa 0.009, log posterior −456.9 (a single start from the calibration lands here, and MCMC stays there)

  So **do not estimate phi_y in the demo**. Say that phi_pi is conditional on phi_y.
* With smoothing and a flat Phillips curve, phi_pi < 1 can still be determinate (the generalised Taylor principle), so
  "phi_pi > 1" is a teaching shorthand.
* The ZLB (2009–15) is in the sample and the rule is linear. On 1987Q1–2007Q4 the results are similar: A gives phi_pi
  1.57 [1.28, 1.91], B gives 2.20 [1.92, 2.49], with one mode, R-hat ≤ 1.05, and the same run times.

## Recommended settings (GO)

* Observables `gap`, `infl` and `rate` as above; sample 1985Q1–2019Q4; template measurement option `gap = gap_ss + y`.
* **Preferred: B.** A template option for AR(1) demand and cost-push shocks. Estimate kappa, rho, phi_pi, sd_ey, sd_epi,
  sd_ei, rho_y and rho_pi; fix sigma = 1, beta = 0.99, phi_y = 0.125. Use RunMCMC with **3000 draws × 2 chains** (about
  16 s, max R-hat about 1.03), or NUTS with 500 × 2 (about 22 s, R-hat 1.00). Do not use 1000 × 2 with B: it does not
  converge reliably. Headline: phi_pi ≈ 2.37 [2.13, 2.63].
* **Fallback with no template dynamics change: A.** Use the template as is plus the gap measurement and phi_y = 0.125,
  with 1000 × 2 RWMH as today (about 7 s). Headline: phi_pi ≈ 1.78 [1.57, 2.04]. Accept and explain the poor fit.

If neither the template change nor about 16 s of test time is acceptable, the ranked fallbacks are:
1. A on 1987–2007, which gives phi_pi 1.57.
2. Keep simulated data for this demo.
