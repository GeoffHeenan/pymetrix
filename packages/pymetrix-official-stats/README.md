# pymetrix-official-stats

Official statistics production for [pymetrix](https://github.com/GeoffHeenan/pymetrix): compiling a consumer price
index (CPI), with every step recorded. Experimental, 0.1.0a1, not yet on PyPI. In a clone of pymetrix:

```bash
python -m pip install -e packages/pymetrix-official-stats
```

It needs nothing beyond pymetrix's own dependencies.

This is phase 1a of the plugin's design note (docs/design/official-statistics.md in the pymetrix repository): the CPI
compilation engine as a Python API. Dialogs, views and a release template come later, as do the quarterly national
accounts, supply and use balancing and survey weighting.

## What it does

- **`Classification`**: a tree of codes with labels and levels, such as COICOP 2018 or a national variant. Read it
  from a table (`Classification.read("coicop.csv")`). Without a parent column, each code's parent is the longest
  other code it starts with. Its leaves are the elementary aggregates.
- **`WeightSet`**: weights by code, with the weight reference period and the source (a household budget survey).
  `weights.price_updated(prices, to="2024-12")` price-updates them to the price reference period for a Lowe index, as
  the CPI Manual's Table 9.2 does, and records the period it updated to.
- **`ElementaryAggregate`**: how one elementary aggregate's index is computed:
  - the formula: `jevons`, `dutot`, `carli`, `laspeyres` or `geometric_laspeyres` (the last two weight the products);
  - direct, or chained month to month;
  - strata (such as urban and rural outlets) with their weights;
  - missing prices: imputed by the change of the other prices in the class (`class-mean`) or the whole aggregate
    (`overall-mean`), carried forward, or left out (`exclude`), with a limit on how long an imputed price is used;
  - an aggregate with no prices at all in a month: moved by the level above (`higher-level`), carried, or refused;
  - replacements (`quality=`): a `QualityAdjustment` links a replacement product in when the product it replaces
    (named in the quotes' `replaces` column) is gone for good: implicitly by the `overlap` (the default; without an
    overlap price, `bridged-overlap`), `bridged-overlap`, `class-mean`, `comparable` or `link-to-show-no-change`, or
    explicitly by `option-cost`, `quantity` (a `size` column) or `hedonic` (a fitted pymetrix equation of log price on
    characteristics, its coefficients, or one fitted on the quotes), as in the CPI Manual's chapter 6 and Tables
    8.6-8.8. `PriceIndex.replacements()` counts them by aggregate and method.
- **`PriceIndexSpec`**: the classification, the elementary aggregates, the higher-level aggregation (Lowe, Young or
  geometric), the link month, the price and index reference periods, and a **rule set**:
  - `rules="cpi-manual-2020"` refuses the chained Carli, and carrying prices forward except for regulated prices;
  - `rules="hicp-2024"` refuses Carli (direct or chained) and the weighted arithmetic form, estimated prices for more
    than two months (except for seasonal items), carrying prices forward for seasonal items, a link month other than
    December, and geometric aggregation.

  Each refusal cites the Manual's page. The result records which standard was claimed.
- **`price_index(spec, prices, weights)`** compiles the index from price quotes (columns period, aggregate, product,
  price, and optionally stratum and weight), or from elementary indices (`elementary=`). It returns a `PriceIndex`:
  - `levels` and `table(level=1)`: the index of every code by period;
  - `weights_used`: the weights after price-updating;
  - `imputed()`: how many prices were imputed, by aggregate and method;
  - `contributions(period, over=12)`: contributions to the all-items change, which add up to it;
  - `link(new, at="2025-12")`: a series on new weights chained on;
  - `summary()`, `to_frame()` and `provenance`.

```python
from pymetrix_official_stats import ElementaryAggregate, PriceIndexSpec, price_index
from pymetrix_official_stats.datasets import example_classification, example_quotes, example_weights

coicop = example_classification()       # a fictional country's small CPI (simulated)
spec = PriceIndexSpec(coicop, default=ElementaryAggregate(formula="jevons"), aggregation="young",
                      link_month=12, index_reference="2025", rules="cpi-manual-2020")
cpi = price_index(spec, example_quotes(), example_weights())
cpi.table(level=1)                      # the two divisions and all items
cpi.contributions("2026-11", over=12)   # contributions to 12-month inflation
cpi.imputed()                           # counts, never prices
```

## Validation

The tests check the numbers against the worked examples of the ILO/IMF *Consumer Price Index Manual: Concepts and
Methods* (2020), to the digits printed: chapter 8's Tables 8.1 to 8.5B (Jevons, Dutot and Carli, direct and chained,
with complete, missing and imputed prices), 8.9 (a weighted elementary index), 8.10 and 8.11 (aggregation), and
chapter 9's Tables 9.1 (a chain index), 9.2 (price-updating), 9.4 (Lowe and Young), 9.5 (linking factors) and 9.11
(contributions). The transcribed tables are in the package's `tests/fixtures`, each with its page. Property tests
check time reversal, Carli's upward drift, aggregation consistency and that contributions add up.

## Confidentiality

Price quotes identify outlets. A result and its provenance record which aggregates, formulas, weights and periods
were used, and how many prices were matched and imputed by which method. They never record a price, a product or an
outlet. Messages name aggregates and counts only.

## Licence and status

BSD-3-Clause. The methods follow the CPI Manual (2020) and Eurostat's HICP Methodological Manual (2024), reimplemented
here. Results are PyMetrix's implementation, not an ILO, IMF or Eurostat product.
