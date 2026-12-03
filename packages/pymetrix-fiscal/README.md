# pymetrix-fiscal

Fiscal analysis for [pymetrix](https://github.com/GeoffHeenan/pymetrix): debt sustainability analysis (DSA) first.
This is phase 1, the deterministic DSA. Experimental, 0.1.0a1, not yet on PyPI. In a clone of pymetrix:

```bash
python -m pip install -e packages/pymetrix-fiscal
```

It needs nothing beyond pymetrix's own dependencies.

## What it does

- **`DebtProfile`**: the debt ratio and its composition by year: the currency share, the short-term share and
  shares by creditor group. It also holds the drivers of debt and the data's provenance. Make one from an annual
  `Dataset` (`DebtProfile.from_data(data, "debt", growth="growth", ...)`) or from a file in the documented layout
  (`DebtProfile.read("country.csv")`).
- **`Assumptions`**: the projected drivers, each with its source and a note. They come from the same file's later
  years, a dataset, a forecast round, or the history's averages.
- **`DSA(profile, assumptions)`** has three verbs:
  - `project()`: the baseline, a `DebtPath`;
  - `decompose()`: the identity on history, with its residual;
  - `stress(StressTests.ddt2021())`: the stress tests, a `StressTestResult`.
- **Each `DebtPath`** has the debt ratio by year and two decompositions of each year's change, which add up exactly:
  - the SRDSF guidance note's Box 3: real interest rate, real growth, real exchange rate, relative inflation;
  - the 2013 MAC DSA guidance note's Figure 2: real interest rate, real growth, exchange rate.

  Both also show the primary deficit, other flows and the intra-year exchange-rate term. The path also gives gross
  financing needs and the debt-stabilising primary balance.
- **Stress tests**: the Debt Dynamics Tool's deterministic scenarios:
  - the historical scenario;
  - the constant primary balance;
  - shocks to the primary balance, growth, the interest rates and depreciation.

  You can add your own (`Shock`, `Custom`).
- **In the app**: the Fiscal menu (Debt profile…, Debt sustainability…, Stress tests…), a Fiscal workspace and a
  `dsa_brief` report template. Each result has its views, among them Debt path, Decomposition, Gross financing needs,
  Stress tests, Heat map, Identity check, Assumptions and Provenance.

```python
from pymetrix_fiscal import DSA, Assumptions, DebtProfile, StressTests, layout

path = layout.example_file()                    # a fictional country, in the documented layout
dsa = DSA(DebtProfile.read(path), Assumptions.read(path))
baseline = dsa.project()
baseline.decomposition()                        # each year's change, by component
dsa.stress(StressTests.ddt2021()).summary()
```

## PyMetrix's implementation

The methods follow the published guidance:
- the IMF's Debt Dynamics Tool manual (Acosta-Ormaechea and Martinez 2021);
- the SRDSF staff guidance note (2022);
- the 2013 MAC DSA staff guidance note.

They are reimplemented from those documents. Nothing is taken from the institutions' Excel templates. Every result
is labelled as PyMetrix's implementation and is not an IMF or World Bank product. The plugin ships no IMF or World
Bank data. Its example is simulated.

## The data layout

`docs/data-layout.md` in this folder describes the layout. `pymetrix_fiscal.layout.layout_table()` lists the same
columns, and `pymetrix_fiscal.layout.example_file()` is an example file.

## Checks

The tests check:
- small examples worked by hand, and the special cases' closed forms;
- that the decompositions add up (1e-12);
- an independent calculation in levels (1e-12);
- the Debt Dynamics Tool manual's own example, to its printed decimals (its p. 15 inputs and p. 22 outputs);
- each stress test, input by input, against the history's moments.

pymetrix's `docs/validation.md` has the details.

## Next

The LIC DSF (2018 guidance note) module comes next (phase 3a), then the stochastic DSA with fan charts (phase 2);
see pymetrix's `docs/design/debt-sustainability.md`.

BSD-3-Clause, like pymetrix.
