"""The Index numbers dialog: rebase, splice, deflate, index formulas, chain-linking and contributions to growth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command, existing_series

if TYPE_CHECKING:
    from .session import Session

_FORMULA_OPS = ("rebase", "splice", "deflate", "implicit-deflator")  # written as a derived series' formula
_ITEMS = ("index", "chain-link", "contributions")  # from a series per item or component
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
           "december")


def _names(text: str) -> list[str]:
    return [s for s in text.replace(",", " ").split() if s]


def _period(text: str) -> Any:
    """A base as typed: a year as a number (2020), anything else as text ("2020Q1", "2019:2021"); None if empty."""
    text = text.strip()
    if not text:
        return None
    return int(text) if text.isdigit() else text


def _quoted(text: str) -> str:
    """A base in a formula: a year as it is, a period or span in quotes."""
    text = text.strip()
    return text if text.isdigit() else f'"{text}"'


@command(menu="Data/Index numbers...")
@dataclass(frozen=True)
class IndexNumbers(Command):
    """Rebase, splice and deflate series; build price and quantity indices, chain-linked volumes and contributions.

    Rebase scales an index to 100 (or another value) on average over a base: a year (2020, its quarters or months
    averaged), a period (2020Q1) or a span (2019:2021). Splice joins a discontinued series and its replacement at
    their overlap (the first period both have, or the period or span given): the old series' growth is carried back
    on the new level (by the ratio of the two at the overlap, or their difference), or the new series' growth
    forward on the old level. Deflate divides a current-price series by a price index (rebased to the base first,
    when one is given), so it is in the prices of that base; the implicit deflator is the price index a current-price
    series and its volume imply. These three are written as derived series (rebase(cpi, 2020)), so they stay up to
    date.

    Price or quantity index: Laspeyres, Paasche, Fisher or Törnqvist, from a price and a quantity (or value) series
    for each item, each period compared with the base or chained period to period. Chain-link: the volume of an
    aggregate from its components at the previous year's prices, linked by the annual overlap, one-quarter overlap or
    over-the-year technique (IMF Quarterly National Accounts Manual, chapter 8), scaled to the reference year's
    current-price value; chain-linked components do not add up to the total, and the gap is added as
    name_discrepancy. Under Advanced, the year's first month links on fiscal years instead of calendar years (April
    for April-March); such a year is named by the calendar year it ends in, the reference year too (2021, or
    2020/21, is April 2020 to March 2021). On a panel, each entity is indexed, chain-linked or decomposed on its own. Contributions: each component's contribution, in percentage points, to the aggregate's growth
    (name), for a chained Fisher index or the annual-overlap chain-linked volume, adding up exactly. Components'
    values at current prices go with their prices (price indices or deflators will do), or with their values at
    previous-year prices.
    """

    topics: ClassVar[tuple[str, ...]] = ("index-numbers", "derived-series")
    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
    import numpy as np
    import pandas as pd
    from pymetrix import Dataset, chain_link, contributions_to_growth

    quarters = pd.period_range("2019Q1", periods=12, freq="Q")
    q = pd.DataFrame({"a": np.linspace(10, 13, 12), "b": np.linspace(20, 18, 12)}, index=quarters)
    p = pd.DataFrame({"a": np.linspace(1.0, 1.3, 12), "b": np.linspace(1.0, 1.1, 12)}, index=quarters)
    data = Dataset.from_frame(pd.concat([q * p, p.add_prefix("p_")], axis=1))
    data = data.derive(pa20="rebase(p_a, 2020)", real_a="deflate(a, p_a, 2020)")
    cl = chain_link(q * p, p, method="annual-overlap", reference=2020)   # a, b, total and the discrepancy
    pp = contributions_to_growth(q * p, p, method="annual-overlap")      # percentage points, adding up
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Series", "the new series, added to the dataset: rebased, spliced or deflated (kept up to date), or the index"),
        ("Chain-linked volume", "the total, its discrepancy from the sum of the components (name_discrepancy) and, if asked, "
                                "each component (name_component)"),
        ("Contributions", "the aggregate's percentage change (name) and each component's contribution (name_component)"),
    )

    series_name: Annotated[str, Widget("text", help="name of the new series, e.g. cpi_2020 (with Chain-link and Contributions, "
                                                    "also the start of the components' series)")]
    operation: Annotated[Literal["rebase", "splice", "deflate", "implicit-deflator", "index", "chain-link", "contributions"],
                         Widget("choice", help="what to make: a rebased, spliced or deflated series, an implicit deflator, a "
                                               "price or quantity index, a chain-linked volume, or contributions to growth")] = "rebase"
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    series: Annotated[str, Widget("series", depends_on="data", show_if=("operation", ("rebase", "deflate", "implicit-deflator")),
                                  help="rebase: the index; deflate and implicit deflator: the series at current prices")] = ""
    old: Annotated[str, Widget("series", depends_on="data", show_if=("operation", ("splice",)),
                               help="the discontinued series (the older base or definition)")] = ""
    new: Annotated[str, Widget("series", depends_on="data", show_if=("operation", ("splice",)),
                               help="the series that replaces it")] = ""
    price: Annotated[str, Widget("series", depends_on="data", show_if=("operation", ("deflate",)),
                                 help="the price index or deflator to divide by")] = ""
    real: Annotated[str, Widget("series", depends_on="data", show_if=("operation", ("implicit-deflator",)),
                                help="the same series at constant prices (or chain-linked)")] = ""
    base: Annotated[str, Widget("text", show_if=("operation", ("rebase", "deflate", "index")),
                                help="the base: a year (2020: its periods averaged), a period (2020Q1) or a span (2019:2021); "
                                     "empty for deflate = the price index as it is; for an index = the first period")] = ""
    value: Annotated[float, Widget("number", step=1, show_if=("operation", ("rebase", "deflate", "implicit-deflator", "index")),
                                   help="the index's value at the base (100, or 1 for a ratio)")] = 100.0
    at: Annotated[str, Widget("text", show_if=("operation", ("splice",)),
                              help="the overlap: a period (2015Q1) or a span averaged (2015); empty = the first period both have")] = ""
    splice_method: Annotated[Literal["ratio", "difference"], Widget("choice", show_if=("operation", ("splice",)),
                                                                    help="ratio for levels and indices; difference for rates and "
                                                                         "balances")] = "ratio"
    backcast: Annotated[bool, Widget("checkbox", show_if=("operation", ("splice",)),
                                     help="keep the new series' level and carry the old one's growth back; untick to keep the "
                                          "old level and carry the new growth forward")] = True
    values: Annotated[str, Widget("series", depends_on="data", multiple=True, show_if=("operation", _ITEMS),
                                  help="each item's or component's value at current prices (or give quantities instead)")] = ""
    prices: Annotated[str, Widget("series", depends_on="data", multiple=True, show_if=("operation", _ITEMS),
                                  help="each one's price, price index or deflator, in the same order")] = ""
    quantities: Annotated[str, Widget("series", depends_on="data", multiple=True, show_if=("operation", _ITEMS),
                                      help="each one's quantity or volume, in the same order (instead of the values)")] = ""
    previous_year_prices: Annotated[str, Widget("series", depends_on="data", multiple=True,
                                                show_if=("operation", ("chain-link", "contributions")),
                                                help="instead of prices: each component's values at the previous year's prices "
                                                     "(annual overlap only)")] = ""
    kind: Annotated[Literal["price", "quantity"], Widget("choice", show_if=("operation", ("index",)),
                                                         help="a price index, or a quantity (volume) index")] = "price"
    formula: Annotated[Literal["laspeyres", "paasche", "fisher", "tornqvist"],
                       Widget("choice", show_if=("operation", ("index",)),
                              help="Laspeyres (base weights), Paasche (current weights), Fisher (their geometric mean) or "
                                   "Törnqvist (average value shares)")] = "fisher"
    chained: Annotated[bool, Widget("checkbox", show_if=("operation", ("index",)),
                                    help="chain the index period to period instead of comparing every period with the base")] = False
    linking: Annotated[Literal["annual-overlap", "one-quarter-overlap", "over-the-year"],
                       Widget("choice", show_if=("operation", ("chain-link",)),
                              help="annual overlap: quarters add up to the annual chain-linked volume; one-quarter overlap and "
                                   "over the year: keep the growth across the link")] = "annual-overlap"
    reference: Annotated[str, Widget("text", show_if=("operation", ("chain-link",)),
                                     help="the reference year, whose sum equals its current-price value; empty = the first "
                                          "complete year")] = ""
    components: Annotated[bool, Widget("checkbox", show_if=("operation", ("chain-link",)),
                                       help="add each component's chain-linked volume too (name_component)")] = False
    contribution_method: Annotated[Literal["fisher", "annual-overlap", "laspeyres"],
                                   Widget("choice", show_if=("operation", ("contributions",)),
                                          help="chained Fisher (the BEA's), annual-overlap chain-linked Laspeyres, or Laspeyres "
                                               "chained period to period")] = "fisher"
    year_start: Annotated[Literal["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                  "october", "november", "december"],
                          Widget("choice", advanced=True, show_if=("operation", ("chain-link", "contributions")),
                                 help="the first month of the years linked on, for quarterly and monthly data: April for an "
                                      "April-March fiscal year (then named by the year it ends in: 2021 is April 2020 to "
                                      "March 2021, also as the reference year); January = calendar years")] = "january"
    replace: Annotated[bool, Widget("checkbox", help="replace a series of the same name, if there is one")] = False

    def _formula(self) -> str:
        op = self.operation
        if op == "rebase":
            extra = f", {self.value:g}" if self.value != 100 else ""
            return f"rebase({self.series}, {_quoted(self.base)}{extra})"
        if op == "splice":
            args = [self.old, self.new]
            if self.at.strip():
                args.append(_quoted(self.at))
            if self.splice_method != "ratio":
                args.append(f'"{self.splice_method}"')
            if not self.backcast:
                args.append('"forward"')
            return f"splice({', '.join(args)})"
        if op == "deflate":
            if not self.base.strip():
                return f"deflate({self.series}, {self.price})" if self.value == 100 else f"{self.value:g} * {self.series} / {self.price}"
            extra = f", {self.value:g}" if self.value != 100 else ""
            return f"deflate({self.series}, {self.price}, {_quoted(self.base)}{extra})"
        return f"{self.value:g} * {self.series} / {self.real}"

    def _new_names(self) -> list[str]:
        if self.operation in _FORMULA_OPS or self.operation == "index":
            return [self.series_name]
        if self.operation == "chain-link":
            parts = _names(self.values) or _names(self.quantities)
            return [self.series_name, f"{self.series_name}_discrepancy"] + ([f"{self.series_name}_{c}" for c in parts] if self.components else [])
        return [self.series_name] + [f"{self.series_name}_{c}" for c in (_names(self.values) or _names(self.quantities))]

    def validate(self, session: Session) -> list[str]:
        if not self.series_name.isidentifier():
            return [f"{self.series_name!r} is not a valid series name"]
        if self.data not in session.objects:
            return [f"no dataset named {self.data!r}"]
        needed = {"rebase": ("series", "base"), "splice": ("old", "new"), "deflate": ("series", "price"),
                  "implicit-deflator": ("series", "real"), "index": ("prices",), "chain-link": (), "contributions": ()}[self.operation]
        problems = [f"give the {n.replace('_', ' ')}" for n in needed if not str(getattr(self, n)).strip()]
        if self.operation in ("chain-link", "contributions") and not (_names(self.values) or _names(self.quantities)):
            problems.append("give the components' values at current prices (or their quantities)")
        if self.operation in ("chain-link", "contributions") and not (_names(self.prices) or _names(self.previous_year_prices)):
            problems.append("give the components' prices (or their values at previous-year prices)")
        if self.operation == "contributions" and self.year_start != "january" and self.contribution_method != "annual-overlap":
            problems.append("the year's first month is for contributions to the annual-overlap volume only")
        if self.operation == "index" and not (_names(self.values) or _names(self.quantities)):
            problems.append("give the items' quantities or values")
        have = set(getattr(session.objects[self.data], "names", []))
        for field in ("series", "old", "new", "price", "real", "values", "prices", "quantities", "previous_year_prices"):
            for n in _names(getattr(self, field)):
                if have and n not in have:
                    problems.append(f"no series {n!r} in {self.data}")
        return problems or existing_series(session, self.data, self._new_names(), self.replace)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        if self.operation in _FORMULA_OPS:
            return make_call("pymetrix:dataset.derive", Ref(self.data), output=self.data, recorded_by=self.command_id,
                             **{self.series_name: self._formula()})
        common: dict[str, Any] = dict(output=self.data, recorded_by=self.command_id, data=Ref(self.data), name=self.series_name)
        if self.operation == "index":
            return make_call("pymetrix:with_index", **common, prices=_names(self.prices), quantities=_names(self.quantities),
                             values=_names(self.values), kind=self.kind, formula=self.formula, chained=self.chained,
                             base=_period(self.base), value=self.value)
        items: dict[str, Any] = dict(values=_names(self.values), prices=_names(self.prices), quantities=_names(self.quantities),
                                     previous_year_prices=_names(self.previous_year_prices))
        if self.year_start != "january":  # written only when set, so steps saved before replay as they were
            items["year_start"] = _MONTHS.index(self.year_start) + 1
        if self.operation == "chain-link":
            return make_call("pymetrix:with_chain_linked", **common, **items, method=self.linking,
                             reference=_period(self.reference), components=self.components)
        return make_call("pymetrix:with_contributions", **common, **items, method=self.contribution_method)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
