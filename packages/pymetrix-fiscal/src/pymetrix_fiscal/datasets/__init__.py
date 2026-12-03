"""The fiscal plugin's example data, registered so that ``Dataset.example("dsa_example")`` and
``Dataset.example("cab_example")`` find it.

Made by ``packages/pymetrix-fiscal/scripts/make_datasets.py``: a fictional country, simulated with a fixed seed (no
IMF, World Bank or national data). ``dsa_example.csv`` is the same data as the layout's example file
(``pymetrix_fiscal.layout.example_file()``).
"""

from __future__ import annotations

from pathlib import Path

from pymetrix.extension import ExampleDataset, register

from .. import PLUGIN

HERE = Path(__file__).parent
DESCRIPTIONS = {
    "dsa_example": "simulated: a fictional country's public debt and its drivers, 2010-2025, with assumptions to 2031 "
                   "(debt blank there), in pymetrix-fiscal's layout; debt sustainability analysis",
    "cab_example": "simulated: a fictional country's budget by item (revenue categories, unemployment spending, "
                   "interest, one-offs), real and nominal GDP and the output gap, 2000-2025; cyclically adjusted balances",
}

for _name, _description in DESCRIPTIONS.items():
    register("datasets", ExampleDataset(_name, _description, HERE / f"{_name}.parquet"), name=_name, plugin=PLUGIN)
