"""First-party plugin: official statistics production (``pymetrix-official-stats``; in a clone,
``pip install -e packages/pymetrix-official-stats``).

Phase 1a of docs/design/official-statistics.md is consumer price index compilation as a Python API: a
``Classification`` (a tree of codes with labels and levels), a ``WeightSet`` (weights by code with their weight
reference period and source, price-updated for a Lowe index), ``ElementaryAggregate`` settings (Jevons, Dutot, Carli,
Laspeyres and geometric Laspeyres, direct or chained, strata, imputation of missing prices), a ``PriceIndexSpec`` (the
classification, the aggregates, Lowe, Young or geometric aggregation, the reference periods and a rule set) and
``price_index``, which returns a ``PriceIndex`` (indices by code and period, the weights used, the imputations counted,
contributions that add up, linking, provenance). Replacements for permanently missing products are linked in by a
``QualityAdjustment`` (overlap, bridged overlap, class mean, comparable, link to show no change; option cost,
quantity, hedonic). In the app: the Compile menu (Classification, Weights, Quality adjustment, Price index, Link
price indices) and the Official statistics workspace.

    from pymetrix_official_stats import Classification, ElementaryAggregate, PriceIndexSpec, WeightSet, price_index
    coicop = Classification.read("coicop.csv")
    spec = PriceIndexSpec(coicop, default=ElementaryAggregate(formula="jevons"), aggregation="lowe",
                          link_month=12, rules="cpi-manual-2020")
    weights = WeightSet.read("weights.csv", weight_period="2023").price_updated(old_indices, to="2024-12")
    cpi = price_index(spec, quotes, weights)
    cpi.contributions("2025-11", over=12)

The methods follow the ILO/IMF Consumer Price Index Manual (2020) and, under ``rules="hicp-2024"``, Eurostat's HICP
Methodological Manual (2024), reimplemented here: results are PyMetrix's implementation, not an ILO, IMF or Eurostat
product. Prices and product or outlet identifiers never enter a result's provenance or messages: counts and aggregate
codes only.
"""

from __future__ import annotations

from pymetrix.extension import PluginInfo, plugin_context

from ._version import __version__

PLUGIN = PluginInfo(
    name="pymetrix-official-stats",
    version=__version__,
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="Official statistics production: consumer price index compilation (classifications, weight sets and "
                "price-updating, elementary aggregates, Lowe and Young aggregation, imputation, replacements and "
                "quality adjustment, linking and contributions) with the CPI Manual 2020 and HICP 2024 rule sets",
    install="pip install -e packages/pymetrix-official-stats",
)

with plugin_context(PLUGIN):  # the recorded calls (@api) register under the plugin
    from .classification import Classification  # noqa: E402
    from .elementary import ELEMENTARY_FORMULAS, IMPUTATIONS, ElementaryAggregate, elementary_index  # noqa: E402
    from .priceindex import PriceIndex, price_index  # noqa: E402
    from .quality import QUALITY_METHODS, QualityAdjustment  # noqa: E402
    from .rules import RULE_SETS  # noqa: E402
    from .spec import AGGREGATIONS, PriceIndexSpec  # noqa: E402
    from .weights import WeightSet  # noqa: E402

_registered = False


def register() -> None:
    """The entry point: the help topic, recorded calls, dialogs, views, menu, workspace, report template and example
    datasets. Importing the package registers them too; a second call does nothing."""
    global _registered
    if _registered:
        return
    _registered = True
    with plugin_context(PLUGIN):
        from . import app  # noqa: F401
        from . import datasets  # noqa: F401


register()

__all__ = ["AGGREGATIONS", "ELEMENTARY_FORMULAS", "IMPUTATIONS", "PLUGIN", "QUALITY_METHODS", "RULE_SETS",
           "Classification", "ElementaryAggregate", "PriceIndex", "PriceIndexSpec", "QualityAdjustment", "WeightSet",
           "__version__", "elementary_index", "price_index", "register"]
