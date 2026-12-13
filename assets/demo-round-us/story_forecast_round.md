# Website story draft: the forecast round demo (US)

## Title slide
- **Kicker:** Forecasting · United States
- **Headline:** A quarterly forecast round, with the judgement on the record
- **Question:** Where are US growth and inflation heading over the next two years, and what does judgement add?
- **Method:** A VAR in GDP growth, PCE inflation and the federal funds rate (estimated on 1985Q1–2019Q4) on FRED data as published by 11 December 2026. It forecasts 2026Q4–2028Q3, adds a judgement with its reason and source, and is checked against last year's round.
- **Three points:**
  1. The model sees growth of about 2.5–2.7% and PCE inflation of about 2.2% through 2028. The funds rate drifts from 3.75% to 3.6%.
  2. The judgement is an illustrative harsh winter in early 2027 (−1.0 point of growth in 2027Q1, +0.5 in Q2). It is logged with its reason and source, so the model's path is always recoverable.
  3. Last year's round missed: growth RMSE was 1.7 points, inflation was 1.1 points too low on average, and the funds rate was half a point too high.

## Step 1 — The data and the model
**Title:** Three series, one VAR
**Caption:** FRED's real GDP, PCE prices and federal funds rate as published by 11 December 2026, to 2026Q3. A VAR with two lags is fitted on 1985Q1–2019Q4, after the Volcker disinflation and before the pandemic quarters (−33% and +30% annualised growth). It is stable (largest root 0.95) and leaves little in its residuals (portmanteau p = 0.14). A larger VAR in levels forecast the rate below zero, so it was trimmed.

## Step 2 — The baseline
**Title:** Eight quarters ahead, with the uncertainty
**Caption:** The model's own forecast for 2026Q4–2028Q3: growth of 2.5% in 2026Q4, inflation of 2.1% and the funds rate at 3.75%. The 95% interval for growth is about ±4 points. It covers shocks only, not uncertainty about the coefficients.

## Step 3 — The round and the judgement
**Title:** Judgement, with its reason and source
**Caption:** The forecast becomes the "2026Q3 round". An illustrative harsh winter in January–February 2027 lowers 2027Q1 growth from 3.0% to 2.0% and raises 2027Q2 from 2.75% to 3.25%. The size is of the order estimated for the winter of 2014 (Bloesch and Gourio 2015). The Judgement view keeps the value before and after each change, the change and the reason, labelled "Illustrative, not a real event".

## Step 4 — What changed since the last round
**Title:** Revisions, explained
**Caption:** The 2025Q3 round is rebuilt from the same vintage, cut four quarters earlier. Against it, growth is revised down 0.3 points in 2026Q4, down 0.7 in 2027Q1 and up 0.5 in 2027Q2, mostly the judgement. The funds rate is 0.2–0.4 points lower after a year of cuts. The table's notes list what changed: the data, the forecast periods and the judgement with its reason.

## Step 5 — Scoring last year's round
**Title:** Held to account
**Caption:** The 2025Q3 round against the four quarters since. Growth: 3.3% forecast for 2025Q4 against 0.2% outturn, RMSE 1.73 points. Inflation: under-predicted (4.1% and 4.9% in 2026Q1–Q2), mean error +1.12. Funds rate: about half a point too high throughout, mean error −0.52. Four quarters are a record, not a test.

## Step 6 — The report
**Title:** Ready to publish, with where every number came from
**Caption:** The Report panel collects the fan charts, the judgement, the revisions, the scores and the VAR. One export writes Word, HTML, Excel or Markdown, with an appendix of data vintages, samples and methods. Every step is a dialog, so History and the exported script replay the whole round.

*Footnote on every slide:* conditional on the model and an illustrative judgement, not a forecast by any institution. The data are as published by 11 December 2026 (revised history).
