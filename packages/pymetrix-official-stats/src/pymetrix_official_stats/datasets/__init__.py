"""The official-statistics plugin's example data, registered so that ``Dataset.example("cpi_quotes_example")`` finds
it, with the classification and weights that go with it:

    from pymetrix import Dataset
    from pymetrix_official_stats.datasets import example_classification, example_weights
    quotes = Dataset.example("cpi_quotes_example")       # period, aggregate, product, stratum, price
    coicop = example_classification()                    # two divisions, three groups, seven elementary aggregates
    weights = example_weights()                          # expenditure weights, weight reference period 2023
    round = example_qna_round()                          # five expenditure aggregates adding up to GDP
    qna = compile_qna(round, Dataset.example("qna_annual_example"), Dataset.example("qna_quarterly_example"))

Made by ``packages/pymetrix-official-stats/scripts/make_datasets.py``: a fictional country, simulated with a fixed
seed (no statistics office's data).
"""

from __future__ import annotations

from pathlib import Path

from pymetrix.extension import ExampleDataset, register

from .. import PLUGIN

HERE = Path(__file__).parent
DESCRIPTIONS = {
    "cpi_quotes_example": "simulated: monthly price quotes of a fictional country's small CPI, December 2024 to "
                          "December 2026, seven elementary aggregates in two strata, with stock-outs and a seasonal "
                          "item; price index compilation (pymetrix-official-stats)",
    "cpi_classification_example": "simulated: the classification of the CPI quotes example, two divisions, three "
                                  "groups and seven elementary aggregates (code, label); price index compilation "
                                  "(pymetrix-official-stats)",
    "cpi_weights_example": "simulated: expenditure weights of the CPI quotes example's seven elementary aggregates, "
                           "weight reference period 2023; price index compilation (pymetrix-official-stats)",
    "qna_quarterly_example": "simulated: a fictional country's quarterly indicators and price indices for five "
                             "expenditure aggregates, 2015Q1 to 2025Q4; quarterly national accounts compilation "
                             "(pymetrix-official-stats)",
    "qna_annual_example": "simulated: the same country's annual current-price expenditure aggregates, 2015 to 2024; "
                          "quarterly national accounts compilation (pymetrix-official-stats)",
}

for _name, _description in DESCRIPTIONS.items():
    register("datasets", ExampleDataset(_name, _description, HERE / f"{_name}.parquet"), name=_name, plugin=PLUGIN)


def example_classification():
    """The example's classification (``cpi_classification_example.csv``): COICOP-like codes and labels."""
    from ..classification import Classification

    return Classification.read(HERE / "cpi_classification_example.csv", name="example CPI classification",
                               level_names=("division", "group", "class"))


def example_weights():
    """The example's expenditure weights by elementary aggregate, weight reference period 2023 (a simulated
    household budget survey)."""
    from ..weights import WeightSet

    return WeightSet.read(HERE / "cpi_weights_example.csv", weight_period="2023", source="simulated HBS 2023")


def example_quotes():
    """The example's price quotes as a DataFrame (period, aggregate, product, stratum, price)."""
    from pymetrix import Dataset

    return Dataset.example("cpi_quotes_example").frame.reset_index()


# the QNA example's aggregates: name -> (indicator, deflator, indicator kind)
QNA_AGGREGATES = {"consumption": ("retail_sales", "cpi", "value"),
                  "government": ("public_employment", "government_prices", "volume"),
                  "investment": ("construction", "capital_prices", "value"),
                  "exports": ("customs_exports", "export_prices", "value"),
                  "imports": ("customs_imports", "import_prices", "value")}


def example_qna_round(seasonal: str = "stl", **settings):
    """The QNA example's round: five expenditure aggregates benchmarked by proportional Denton, imports subtracted,
    adding up to GDP, each seasonally adjusted by ``seasonal`` (empty: none), chain-linked by the annual overlap."""
    from ..qna import QNAAggregate, QNARound

    aggregates = [QNAAggregate(name, indicator=indicator, deflator=deflator, kind=kind,
                               seasonal=seasonal if name != "government" else "", aggregation=("GDP",),
                               sign=-1 if name == "imports" else 1)
                  for name, (indicator, deflator, kind) in QNA_AGGREGATES.items()]
    return QNARound(aggregates, name="example", **settings)
