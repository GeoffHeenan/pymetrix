# The debt profile and assumptions layout

One CSV or Excel file holds a country's debt history and the assumptions for its projection, one row per year, as
the IMF Debt Dynamics Tool's input sheet does. `DebtProfile.read(path)` reads the history and
`Assumptions.read(path)` reads the projection years. In the app, load the file (File → Load data…), then use
Fiscal → Debt profile… and Fiscal → Debt sustainability….

- **History** is every year with `debt` filled in.
- **Projection** is every year after the last of them, with `debt` left blank.
- **Percentages** are written as 5 for 5 per cent.
- **Columns** are matched by name, in any order and in lower or upper case.
- **Optional columns** may be left out, with the defaults below.

| Column | What it is | Unit | If left out |
| --- | --- | --- | --- |
| `year` | the calendar year | year | required |
| `debt` | gross public debt at the end of the year, to GDP; blank in projection years | % of GDP | required for history |
| `fx_share` | debt in foreign currency at the end of the year | % of debt | 0 (all in local currency); in projections, the last value |
| `short_term_share` | debt of original maturity up to one year at the end of the year | % of debt | 0; in projections, the last value |
| `growth` | real GDP growth | % | required |
| `inflation` | GDP deflator inflation | % | required |
| `interest` | effective nominal interest rate on all debt: interest paid in the year over debt at the end of the year before | % | give this or the next two |
| `interest_domestic` | effective nominal interest rate on local-currency debt | % | or `interest` |
| `interest_foreign` | effective nominal interest rate on foreign-currency debt, in foreign currency | % | or `interest` |
| `exchange_rate` | exchange rate at the end of the year, local currency per unit of foreign currency | level | constant (no depreciation) |
| `exchange_rate_avg` | the year's average exchange rate | level | the end-of-year rate (no intra-year effect) |
| `depreciation` | in projection years only, instead of `exchange_rate`: the end-of-year rate's change | % | from `exchange_rate` |
| `primary_balance` | primary balance, surplus positive | % of GDP | required |
| `other_flows` | other net debt-creating flows: recognised contingent liabilities, arrears, privatisation receipts (with a minus sign) | % of GDP | 0 |
| `amortisation` | principal of medium- and long-term debt falling due in the year (for gross financing needs) | % of GDP | 0, with a note on the result |
| `foreign_inflation` | foreign GDP deflator inflation (the real exchange rate in the SRDSF-style decomposition) | % | 0 |
| `revenue` | government revenue (debt to revenue) | % of GDP | not shown |
| `creditor_<group>` | debt held by a creditor group, one column per group: `creditor_multilateral`, `creditor_bilateral`, `creditor_commercial`, `creditor_domestic`, ... | % of debt | not shown |

The primary balance should exclude interest revenue as well as interest spending, as the SRDSF's does (its guidance
note, footnote 35). The profile records the definition used (`DebtProfile(..., balance=...)`).

Debt-office systems' exports (Meridian, DMFAS) can be arranged in this layout in a spreadsheet. Readers for their
own formats come later, if users ask for them.

## The example file

`pymetrix_fiscal.layout.example_file()` is the example: a fictional country, 2010–2025, with assumptions to 2031,
simulated by `scripts/make_datasets.py`. `Dataset.example("dsa_example")` loads the same data. It is a template to
copy. Its 2020 has 1.8 points of GDP of unrecorded arrears, which the identity's check finds. Its first rows:

```text
year,debt,fx_share,short_term_share,growth,inflation,interest_domestic,interest_foreign,exchange_rate,exchange_rate_avg,primary_balance,other_flows,amortisation,foreign_inflation,revenue,creditor_multilateral,creditor_bilateral,creditor_commercial,creditor_domestic
2010,38.00,55.57,11.93,2.66,4.82,8.60,3.36,101.12,100.56,-1.59,0.00,4.37,2.88,18.23,28.90,15.56,11.11,44.43
...
2026,,45.60,11.50,4.00,5.50,9.20,3.60,210.05,203.28,-1.80,0.50,4.60,2.00,18.80,,,,
```

No IMF or World Bank data are redistributed with the plugin. Their terms do not allow it (the design note's terms
of reuse). Read them yourself through pymetrix's connectors, or from your own sources, and keep their attribution.

## Cyclical adjustment's data

`cyclically_adjusted_balance` has no file layout of its own: it takes any time-series dataset (annual or quarterly)
and the names of its series, given by keyword. The fiscal series are in per cent of GDP, or levels in local currency
with `gdp=` (nominal GDP); the output gap is in per cent of potential output (`gap_form="log"` for 100 x log(Y/Y*)).

| Keyword | Series | Needed for |
| --- | --- | --- |
| `revenue`, `expenditure` | total revenue; total expenditure, interest included | `"imf"`, `"oecd"`; or `"eu"` without `balance` |
| `balance` | the overall balance | `"eu"`, when revenue and expenditure are not given |
| `interest` | interest paid (part of expenditure, never adjusted) | the primary balances (otherwise none) |
| `one_offs` | one-off and temporary measures' effect on the balance, positive when they improve it | the structural balance (otherwise none) |
| `revenue_parts`, `expenditure_parts` | name -> series: revenue categories, unemployment spending | `"oecd"` |
| `gap`, or `real_gdp` with `potential` or `filter` | the output gap, or real GDP and potential output or a trend filter | always |

`Dataset.example("cab_example")` is a simulated country's budget, 2000–2025: `real_gdp`, `gdp`, `output_gap`,
`revenue` and its parts (`pit`, `cit`, `social`, `indirect`, `other_revenue`), `expenditure`, `unemployment`,
`interest`, `one_offs` and `balance`. Its revenue items move with the gap at elasticities 1.6, 2.0, 0.8, 1.0 and 0,
unemployment spending at -3 (`scripts/make_datasets.py`), so the elasticities that recover its structural balance are
known.
