---
summary: rebuild the data as they were known on a day, estimate a dynamic factor model with global, real and survey blocks, read the GDP nowcast with its band, and see how the next figures moved it.
audience: forecasters in an institution
order: 16
---

# Nowcast GDP

Estimate this quarter's GDP growth before the official figure, from monthly indicators that come out sooner: the
data as they stood on a day, a dynamic factor model with a block structure, the nowcast with an interval around it,
and the news, how each new monthly figure moved the nowcast when the data were updated.

## Before you start

- Quarterly GDP and monthly indicators, each with its publication lag in days. This page uses the examples
  `sample_macro` (GDP, published 30 days after the quarter) and `sample_monthly`: industrial production (45 days),
  retail sales (15), employment (5) and a survey, the PMI (1 day).
- Stationary series: annualised growth rates for GDP and the hard indicators, the survey as it is. The model is
  statsmodels' `DynamicFactorMQ`, which needs stationary inputs.
- The day of the nowcast: 15 February 2025. GDP for 2024Q4 is out (30 January), so the quarter to nowcast is 2025Q1;
  retail sales, employment and the PMI are out for January, industrial production only for December.
- The blocks: which series load on which factors. Here a global factor on every series, a real factor on the hard
  data and GDP, and a soft factor on the survey alone, after the New York Fed's model.

## In the app

1. File → Load example data…, with Example dataset: sample_macro and Save as: data; again with Example dataset:
   sample_monthly and Save as: monthly.
2. Data → Derived series…, with Data: data, New series name: gy and Formula: `400*dlog(y)` (GDP growth, annualised).
   Again with Data: monthly for the indicators' growth: New series name: gr, Formula: `1200*dlog(retail)`; New series
   name: gip, Formula: `1200*dlog(ip)`; New series name: gemp, Formula: `1200*dlog(emp)`.
3. Estimate → Mixed frequency → Data as known on a day…, with On the day: 2025-02-15, Data: monthly and Save as: feb.
   Each value published after that day (its month's end plus its publication lag) is removed. Estimate → Mixed
   frequency → Ragged edge… shows where each series ends.
4. Estimate → Mixed frequency → Dynamic factor model (nowcasting)…, with Monthly series: gr, gip, gemp, pmi, Monthly
   data: feb, Quarterly series: gy, Quarterly data: data, Factor blocks: Global: gr, gip, gemp, pmi, gy; Real: gr,
   gip, gemp, gy; Soft: pmi and Save as: dfm. Each block is a factor that loads on the series listed after it.
5. In the model's window: Summary (the loadings, blank where a series is not in a block), Factors, and Nowcast: GDP
   growth for 2025Q1, its standard error and a 90% interval.
6. Estimate → Mixed frequency → Data as known on a day…, with On the day: 2025-04-15, Data: monthly and Save as: apr:
   two more months of figures.
7. In View → Immediate, type `april = dfm.update(data, apr)` and press Enter: the same model, its parameters
   unchanged, on the April data. Then type `news = april.news(dfm, "gy")`: the news window lists each new figure,
   what the model expected, and its impact on the nowcast; By series adds them up.

## In code

```python
from pymetrix import Dataset, DynamicFactor

data = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
monthly = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
feb = monthly.as_of("2025-02-15")                 # the data as known on 15 February
feb.ragged_edge("2025-02-15")                     # ip ends in December, the others in January

blocks = {"gr": ["Global", "Real"], "gip": ["Global", "Real"], "gemp": ["Global", "Real"],
          "pmi": ["Global", "Soft"], "gy": ["Global", "Real"]}
dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], factors=blocks).fit(data, feb)
band = dfm.nowcast_density("gy")                  # 2025Q1: 8.19, standard error 3.01
band.to_frame()                                   # 90% interval 3.25 to 13.13
```

```python
apr = monthly.as_of("2025-04-15")                 # two more months of figures
april = dfm.update(data, apr)                     # the same parameters, the new data
news = april.news(dfm, "gy")                      # 8.19 before, 3.85 after
news.by_series                                    # gr -1.78, gip -1.57, pmi -1.02, gemp +0.02
april.nowcast_density("gy")                       # standard error 2.66, interval -0.52 to 8.22
```

Real-time data: the pandemic months masked, and the release dates behind `as_of`.

```python
from pymetrix import ReleaseCalendar

masked = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], factors=blocks,
                       mask={"2020-03": "2021-06"}).fit(data, feb)   # those months set to missing for estimation
masked.nowcast_density("gy")                      # 2025Q1: 8.13, standard error 3.00
len(masked.masked)                                # 70 values: 16 months of each indicator, 6 quarters of GDP

cal = ReleaseCalendar.from_lags(Dataset.example("sample_monthly"))   # or ReleaseCalendar.from_table("releases.csv")
cal.release_date("ip", "2025-01")                 # 17 March 2025: January's industrial production
raw = Dataset.example("sample_monthly").as_of("2025-02-15", calendar=cal)   # the same data as the fixed lags give
```

Growth at risk now: quantile regressions on the monthly indicators, and the skewed t through their quantiles.

```python
from pymetrix import QuantileBridge, nowcast_backtest

qb = QuantileBridge("gy ~ gr + gip + pmi").fit(data, feb)   # quantile regressions at 5%, 25%, 50%, 75% and 95%
now = qb.nowcast_quantiles(data, feb)             # 2025Q1: 5% quantile 4.64, median 5.97, 95% quantile 8.40
risk = now.at_risk()                              # growth at risk 4.64, expected shortfall 4.17
bt = nowcast_backtest(QuantileBridge("gy ~ gr + gip + pmi"), data, monthly, "gy", ("2021Q3", "2024Q4"),
                      days=(-30, 0), step=30, reestimate="once")
bt.quantile_scores()                              # mean pinball loss 0.68 a month before the quarter ends, 0.45 at its end
bt.density_scores()                               # CRPS 1.48 and 1.02
```

## Check the result

- The nowcast for 2025Q1 on 15 February is 8.19 (annualised growth), with a standard error of 3.01 and a 90%
  interval from 3.25 to 13.13. The standard error is statsmodels' own variance of the smoothed prediction
  (`DynamicFactorMQ`'s `get_prediction(...).var_pred_mean`), and the interval is its `conf_int(alpha=0.1)`.
- The blocks: in the loadings, pmi has no Real loading and the hard data no Soft one. Fitted with statsmodels'
  `DynamicFactorMQ` directly, with `factors=blocks` and the data from February 2000 (the first month every
  indicator has data), the parameters are the same.
- The news adds up: 3.85 - 8.19 = -4.34, the sum of the impacts (gr -1.78, gip -1.57, pmi -1.02, gemp +0.02) and of
  revised data (none here). Weaker retail sales and industrial production in February and March account for most
  of it.
- The band narrows as the quarter's data come in: a standard error of 2.66 in April against 3.01 in February.
- With the pandemic months masked (March 2020 to June 2021, 70 values set to missing), the nowcast is 8.13 with a
  standard error of 3.00: the same parameters as `DynamicFactorMQ` fitted on the data with those values set to NaN.
  A calendar built from the fixed lags gives exactly the data `as_of` gives without one.
- Growth at risk on 15 February: the quantile regressions put 2025Q1's 5% quantile at 4.64, its median at 5.97 and
  its 95% quantile at 8.40; each quantile's coefficients are statsmodels' `QuantReg` on the quarterly averages of the
  indicators, and the months not yet out are forecast first by AR(2) models, as in a bridge equation. The skewed t
  (location 5.41, scale 1.27, shape 1.37, 6.93 degrees of freedom) passes through the 5%, 25%, 75% and 95% quantiles,
  so growth at risk is the 5% quantile, 4.64, and the expected shortfall below it 4.17. Its median, 6.21, is the
  skewed t's, not the regression's.
- Over the 14 quarters from 2021Q3, a month before each quarter ends and at its end, the mean pinball loss falls from
  0.68 to 0.45 and the CRPS from 1.48 to 1.02, as the quarter's figures come in; 7% of the outturns fell below the 5%
  quantile at the quarter's end.

## Pitfalls

- **The band leaves out the parameters' uncertainty.** It is the uncertainty of the factors given the data and the
  estimated model; the estimation error of the loadings and the VAR is not in it. Out of sample the nowcast errs by
  more: check the band's coverage over past quarters before quoting it.
- **One nowcast is not a record.** How good the model is shows only over many quarters, made each time with the data
  known on the day: `nowcast_backtest` (Estimate → Mixed frequency → Nowcast backtest by release day…) scores the
  model by days from the quarter's end against a benchmark, and `nowcast_tracking` (Track a nowcast…) follows one
  quarter's nowcast with the news of each release.
- **Values are removed, not revised.** `as_of` drops what was not yet published; it does not restore earlier
  vintages. With a FRED API key, `read_vintages("GDPC1")` reads every ALFRED vintage of GDP, `revision_analysis`
  shows how its figures were revised (news or noise), and `nowcast_backtest(..., vintages={"y": gdp})` uses on each
  day the vintage published by then: a real-time evaluation, usually with larger errors.
- **Fixed lags misdate releases.** Offices publish on set weekdays and move around holidays: give the actual dates
  as a `ReleaseCalendar` (`calendar=` in `as_of`, the backtest and tracking), which also groups series published
  together so news adds up by release.
- **The pandemic months dominate the estimates.** Mask them (`mask=`, or Masked periods under Advanced settings in
  the dialog) or set outliers to missing (`outliers=10`, ten interquartile ranges from the median).
- **The sample starts when every monthly series has data.** A series with a short history cuts everyone's. Tick Keep
  each series' full history (under Advanced settings) to start with the earliest series instead, the months before
  the others start treated as missing.
- **Growth rates, not levels.** The quarterly series enters as the average of the monthly factors' growth (Mariano
  and Murasawa), so give growth rates of the same kind on both sides, annualised alike.
- **A 5% quantile rests on few quarters.** With a hundred quarters, about five lie below it: its coefficients are
  imprecise and its coverage in a backtest of 14 quarters says little. Read growth at risk with the density's spread,
  and score it by the pinball loss and the CRPS over as many quarters as there are.

## See also

- [Nowcasting and the ragged edge](pymetrix:topic/nowcasting), in the help, and [Quantile nowcasts, targeted predictors,
  weekly data and the mixed-frequency BVAR](pymetrix:topic/nowcasting-models).
- [Check a forecast's record (backtest)](check-a-forecasts-record.md): density scores and tests of forecasts.
- [The user guide's Nowcasting tools](../../../docs/guide.md#nowcasting-tools): bridge equations, MIDAS and combining
  nowcasts, each with its band.
