# Story draft: consumption (slug suggestion: `consumption-us`)

- label: Consumption
- title: How much of an extra dollar of income do US households spend?
- demo: consumption · demo_name: Consumption function
- source: FRED (BEA, Federal Reserve Board, CBO) · ALFRED vintage of 11 December 2026 · frozen snapshot (`us_macro`)
- intro
  - kicker: Lecture 1 on real data
  - headline: The US consumption function, 1960–2026
  - method: A static consumption function and its diagnostics, a dynamic one and an error-correction model with
    wealth (Davidson, Hendry, Srba and Yeo 1978), fitted on 1960Q1–2019Q4; the propensity to consume over 40-quarter
    rolling windows; a forecast of spending since 2020 from income.
  - points:
    - About 23 cents of an extra dollar are spent within the quarter, 73 cents in the long run.
    - The static fit's R² of 0.999 hides a Durbin–Watson of 0.24: every diagnostic rejects it.
    - Within-quarter spending out of income fell from 0.34 to near zero after the 2001 and 2008 rebates.

Captures (1600×1000, offscreen Qt, each result maximised), in
`/tmp/claude-0/s/699752842829/scratchpad/consumption-us/01.png` … `06.png`.

## 1. Load nine FRED series at one vintage
**Caption:** Real consumption, real disposable income, household net worth and interest rates, quarterly from 1960Q1
to 2026Q3, as published on 11 December 2026. Every series keeps its FRED source and vintage.
**Image:** `01.png` — data, Graph view. **Alt:** Small multiples of the nine US series, 1960 to 2026.

## 2. Fit the textbook consumption function
**Caption:** Log consumption on log income, 1960–2019: an elasticity of 1.04 and an R² of 0.999. The Durbin–Watson
statistic of 0.24 is the warning sign.
**Image:** `02.png` — static, Summary. **Alt:** OLS summary of c ~ y with coefficients, R² and Durbin–Watson.

## 3. Let the diagnostics reject it
**Caption:** Breusch–Godfrey and RESET reject with p < 0.0001; the demo's own test steps add White's test
(p = 0.0003) and the CUSUM test of stability (p < 0.0001). Two trending series, not yet a consumption function.
**Image:** `03.png` — static, Diagnostics. **Alt:** Diagnostics table of the static fit: serial correlation,
heteroskedasticity, normality, RESET.

## 4. Add dynamics and wealth
**Caption:** An error-correction model with real household net worth: 0.265 short-run and 0.827 long-run income
elasticities. At the mean consumption-to-income ratio (0.885), that is 23 cents spent within the quarter and 73 in
the long run, plus about 3 cents per extra dollar of wealth.
**Image:** `04.png` — ecm, Summary. **Alt:** Summary of the error-correction model with HAC standard errors.

## 5. Watch the propensity change over time
**Caption:** Spending out of an extra dollar within the quarter, over 40-quarter rolling windows: 0.34 on average
before the 2001 tax rebates, 0.05 afterwards, and below zero once pandemic payments raised income as spending fell.
**Image:** `05.png` — extra_dollar, Figure (the demo's opening chart). **Alt:** Rolling marginal propensity to
consume with its 90% band, the 2001, 2008 and 2020 payments marked, and the ECM's short- and long-run values as
reference lines.

## 6. Forecast spending since 2020 from income
**Caption:** The pre-pandemic dynamic fit, given income as it turned out: spending ran below its 95% band from 2020Q1
to 2021Q1 (12% below in 2020Q2), then came back inside it from 2021Q2.
**Image:** `06.png` — forecast, Graph. **Alt:** Dynamic forecast of log consumption with its 95% interval against
actual spending, 2020Q1 to 2026Q3.

Notes for the page: these are aggregate data, so the propensities are the average dollar's, not any household's;
the fits are in logs, so the MPCs are elasticities times the mean ratio (stated on the chart); the vintage's data
are revised history.
