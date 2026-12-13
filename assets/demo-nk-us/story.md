# Story draft: New Keynesian estimation (slug suggestion: `nk-us`)

- label: New Keynesian estimation
- title: How strongly has the Fed responded to inflation?
- demo: nk_estimation · demo_name: New Keynesian estimation
- source: FRED (BEA, CBO, Federal Reserve Board) · ALFRED vintage of 11 December 2026 · frozen snapshot (`us_macro`)
- intro
  - kicker: Bayesian DSGE estimation on real data
  - headline: A New Keynesian model of the US, 1985–2019
  - question: How strongly has the Fed responded to inflation?
  - method: The three-equation New Keynesian model (Galí 2015) with AR(1) demand and cost-push shocks, fitted by the
    Kalman filter to the CBO output gap, PCE inflation and the federal funds rate, 1985Q1–2019Q4; priors from Smets
    and Wouters (2007); the posterior mode, then random-walk Metropolis–Hastings (2 chains of 3,000 draws).
  - points:
    - The funds rate's long-run response to inflation, phi_pi, is about 2.4 (90% interval 2.13–2.61), against a prior
      centred on 1.5.
    - The data move it about 3.5 prior standard deviations, but it is conditional on fixing the response to the gap
      (phi_y = 0.125).
    - Identification checks find every parameter identified, with the Phillips curve's slope and the size of
      cost-push shocks almost collinear.

Captures (1600×1000, offscreen Qt, each result maximised): `01.png` … `06.png` beside this file.

## 1. Load the data and a model with a source for every value
**Caption:** The output gap (real GDP against the CBO's potential), PCE inflation and the federal funds rate, from
FRED's data as published on 11 December 2026. The New Keynesian template observes the gap itself and has AR(1)
demand and cost-push shocks; each value and each prior names its source.
**Image:** `01.png` — nk, Parameters. **Alt:** The template's parameters with their status and a source column:
Galí (2015) for sigma and beta, Taylor (1993) for phi_y, Smets and Wouters (2007) for the priors.

## 2. Find the posterior mode
**Caption:** Eight parameters estimated by the Kalman filter on 1985Q1–2019Q4 (140 quarters): phi_pi 2.35, a
Phillips-curve slope of 0.64 and interest-rate smoothing of 0.86. Log likelihood −445.4.
**Image:** `02.png` — estimated, Summary. **Alt:** Estimates with standard errors, priors and bounds; log
likelihood and log posterior.

## 3. Sample the posterior
**Caption:** Random-walk Metropolis–Hastings, 2 chains of 3,000 draws after 3,000 of burn-in. Acceptance rates are
0.29 and 0.25, and every R-hat is 1.02 or below. phi_pi's posterior mean is 2.37.
**Image:** `03.png` — posterior, Summary. **Alt:** Posterior table: prior, mode, mean, median, 90% HPD interval,
R-hat and effective draws for each parameter; acceptance rates and marginal density in the notes.

## 4. Compare phi_pi's posterior with its prior
**Caption:** The answer to the question: the funds rate responds about 2.4 for 1 to inflation (90% HPD 2.13–2.61),
well above the Normal(1.5, 0.25) prior. This holds with phi_y fixed at 0.125. "Above 1" is a teaching shorthand,
and the sample includes the zero lower bound of 2009–15.
**Image:** `04.png` — fed_response, Figure (the demo's opening chart). **Alt:** Prior (dashed) and posterior
densities of the eight parameters; the first panel, phi_pi, has its posterior centred near 2.4, right of the prior.

## 5. Check what the data can identify
**Caption:** The moments' Jacobian has full rank (8 of 8), so every parameter is identified. The Phillips curve's
slope and the cost-push shock's size are almost collinear (0.999): a steeper curve with smaller shocks moves
inflation much as a flatter one with larger shocks. phi_pi is clearly identified.
**Image:** `05.png` — identification, Identification. **Alt:** Iskrev identification table: sensitivity,
collinearity, the most similar parameter and the status of each.

## 6. Trace the shocks, with posterior bands
**Caption:** Impulse responses at 200 posterior draws, the median with a 90% band. A policy shock lowers the output
gap about 0.2% on impact and fades within a year. Demand and cost-push shocks persist (AR coefficients 0.96 and
0.97).
**Image:** `06.png` — posterior, Impulse responses. **Alt:** A grid of impulse responses of the output gap,
inflation, the policy rate and the two shock processes to the demand, cost-push and policy shocks, with shaded bands.

Notes for the page: phi_pi is conditional on phi_y = 0.125 (with 0.5 it is about 1.2); with smoothing, a rule can be
determinate with phi_pi below 1 (the generalised Taylor principle), so "above 1" is shorthand; the rule is linear
while the sample includes the zero lower bound (1987–2007 gives about 2.2); kappa's prior is after An and Schorfheide
(2007) and Herbst and Schorfheide (2016), not their exact values; the vintage's data are revised history.
