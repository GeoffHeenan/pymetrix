"""The specification of a price index: what is compiled, and how.

    spec = PriceIndexSpec(coicop, aggregates=[ElementaryAggregate("01.1.1.1", formula="dutot")],
                          default=ElementaryAggregate(formula="jevons"), aggregation="lowe",
                          link_month=12, index_reference="2025", rules="cpi-manual-2020")

``classification`` is the tree (its leaves are the elementary aggregates); ``aggregates`` say how particular
elementary aggregates are computed and ``default`` how the rest are; ``aggregation`` is the higher-level formula:

    lowe       sum_j w_j(b,0) I_j(0:t) / sum_j w_j(b,0)   the weights price-updated from b to 0 (WeightSet.price_updated)
    young      sum_j w_j(b) I_j(0:t) / sum_j w_j(b)       the weight reference period's shares as they are
    geometric  prod_j I_j(0:t) ** (w_j / sum w)           a weighted geometric mean (CPI Manual 2020, Table 8.10)

(CPI Manual 2020, equations 8.29, 9.8 and 9.9.) ``link_month`` is the month of the price reference period 0, where the
elementary indices are 100 and a new weight set is linked in (12: December); ``price_reference`` names the period
itself (by default the first period of the data in the link month, or the first period). ``index_reference`` is the
period (or span) where the published index is 100. ``rules`` claims a standard (``"cpi-manual-2020"``,
``"hicp-2024"``; ``pymetrix_official_stats.rules``): the specification refuses what it excludes, and the result
records the claim.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pymetrix.errors import SpecificationError

from .classification import Classification
from .elementary import ElementaryAggregate
from .rules import RULE_SETS, refusals

__all__ = ["AGGREGATIONS", "PriceIndexSpec"]

AGGREGATIONS = ("lowe", "young", "geometric")
Aggregation = Literal["lowe", "young", "geometric"]


@dataclass(frozen=True)
class PriceIndexSpec:
    """A price index's specification: the classification, how each elementary aggregate is computed, the
    higher-level aggregation, the reference periods and the rule set claimed (see the module docstring)."""

    classification: Classification
    aggregates: tuple[ElementaryAggregate, ...] = ()
    default: ElementaryAggregate = field(default_factory=ElementaryAggregate)
    aggregation: Aggregation = "lowe"
    link_month: int | None = None
    price_reference: str | None = None
    index_reference: str | None = None
    rules: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.classification, Classification):
            raise SpecificationError("classification is a Classification (Classification.read(...))")
        aggregates = tuple(self.aggregates.values()) if isinstance(self.aggregates, dict) else tuple(self.aggregates)
        for ea in (*aggregates, self.default):
            if not isinstance(ea, ElementaryAggregate):
                raise SpecificationError(f"aggregates are ElementaryAggregate settings, not {type(ea).__name__}")
        if self.default.code is not None:
            raise SpecificationError("the default aggregate has no code (code=None): it applies to every aggregate not named")
        codes = [ea.code for ea in aggregates]
        if any(c is None for c in codes):
            raise SpecificationError("each aggregate named in aggregates= has a code; the one without is default=")
        twice = sorted({c for c in codes if codes.count(c) > 1})
        if twice:
            raise SpecificationError(f"aggregates given twice: {', '.join(twice)}")
        leaves = set(self.classification.leaves)
        unknown = [c for c in codes if c not in leaves]
        if unknown:
            raise SpecificationError(f"aggregates that are not leaves of the classification: {', '.join(unknown[:10])}")
        object.__setattr__(self, "aggregates", aggregates)
        if self.aggregation not in AGGREGATIONS:
            raise SpecificationError(f"aggregation is one of {', '.join(AGGREGATIONS)}, not {self.aggregation!r}")
        if self.link_month is not None and (int(self.link_month) != self.link_month or not 1 <= self.link_month <= 12):
            raise SpecificationError(f"link_month is a month, 1 to 12, not {self.link_month!r}")
        for name in ("price_reference", "index_reference"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, str(value))
        if self.rules is not None and self.rules not in RULE_SETS:
            raise SpecificationError(f"rules is one of {', '.join(RULE_SETS)} (or None), not {self.rules!r}")
        refused = refusals(self)
        if refused:
            raise SpecificationError(f"the specification claims {self.rules} but makes choices it excludes:\n- "
                                     + "\n- ".join(refused))

    def all_aggregates(self) -> tuple[ElementaryAggregate, ...]:
        """The named aggregates and the default."""
        return (*self.aggregates, self.default)

    def elementary(self, code: str) -> ElementaryAggregate:
        """How the elementary aggregate ``code`` is computed (its own settings, or the default's)."""
        for ea in self.aggregates:
            if ea.code == code:
                return ea
        return self.default

    def max_imputed(self, ea: ElementaryAggregate) -> int | None:
        """The longest an imputed price may be used for ``ea``: its own limit, else the rule set's for non-seasonal
        items, else none."""
        if ea.max_imputed is not None:
            return ea.max_imputed
        if self.rules is not None and not ea.seasonal:
            return RULE_SETS[self.rules].max_imputed
        return None

    @property
    def standard(self) -> str:
        """The standard claimed, in full ("none" when none is)."""
        return RULE_SETS[self.rules].title if self.rules else "none"

    def with_aggregates(self, aggregates: Sequence[ElementaryAggregate]) -> PriceIndexSpec:
        from dataclasses import replace

        return replace(self, aggregates=tuple(aggregates))

    def describe(self) -> dict[str, Any]:
        """What a result records of the specification (no data): the classification's size, the formulas, the
        aggregation, the periods and the rule set."""
        named = {ea.code: ea.describe() for ea in self.aggregates}
        return {"classification": {"name": self.classification.name, "codes": len(self.classification),
                                   "elementary_aggregates": len(self.classification.leaves),
                                   "levels": self.classification.depth},
                "default": self.default.describe(), "aggregates": named, "aggregation": self.aggregation,
                "link_month": self.link_month, "price_reference": self.price_reference,
                "index_reference": self.index_reference, "rules": self.rules or "none", "standard": self.standard}
