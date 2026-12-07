"""Named rule sets: a ``PriceIndexSpec`` that claims a standard refuses the choices the standard excludes, and the
result records which standard was claimed.

    PriceIndexSpec(coicop, rules="cpi-manual-2020")     # ILO et al., Consumer Price Index Manual: Concepts and Methods
    PriceIndexSpec(coicop, rules="hicp-2024")           # Eurostat, HICP Methodological Manual, 2024 edition

Only rules that can be cited to a page are enforced; each refusal names its source. The rules, as read for
docs/design/official-statistics.md (section 2.1):

``cpi-manual-2020`` (ILO, IMF, OECD, Eurostat, UNECE and World Bank, 2020)

- no chained Carli: "The chained Carli should be avoided because it has a known, and potentially substantial, upward
  bias" (paragraph 8.19, p. 178), and among the key recommendations, "The chained Carli formula for elementary
  aggregates ... should not be used" (p. 198);
- no carrying the last price forward, except for fixed or regulated prices (``regulated=True``): it "is not
  recommended, except in the case of fixed or regulated prices" (paragraph 8.56, p. 183; paragraph 6.61, p. 129);
- no linking a replacement in to show no price change: "The link-to-show-no-price-change method is not recommended"
  (paragraph 6.115, p. 136), as a replacement's method or as an overlap's fallback.

``hicp-2024`` (Eurostat, HICP Methodological Manual, 2024 edition, KS-GQ-24-003)

- an elementary formula that is transitive, or that satisfies the time-reversal test and compares current prices
  directly with the base period: Article 12 of Commission Implementing Regulation (EU) 2020/1148 as the Manual quotes
  it (section 8.3, p. 262), which the Manual reads as allowing Jevons and Dutot. Carli fails both: the direct form fails
  time reversal and the chained form transitivity (p. 264), so it is refused direct or chained. The weighted
  arithmetic mean of price relatives (``laspeyres``) is refused for the same reason (Carli is its equal-weights
  case, so it fails time reversal direct and transitivity chained); the weighted geometric mean (``geometric_laspeyres``)
  with fixed weights is transitive and is allowed;
- an estimated price for no longer than two months, after which a replacement is selected; this does not apply to
  seasonal products (Article 9, as the Manual gives it, section 5.6.1, p. 142). ``max_imputed`` defaults to 2 and a
  larger limit is refused, except for seasonal aggregates; a product that reaches the limit is left out, and the
  result reports it as a replacement due (``PriceIndex.aggregates``, ``summary``) until it is priced again or a
  replacement is linked in (``replaces`` in the quotes);
- no carrying the last price forward for seasonal products (section 7.1, p. 199);
- the HICP is a Laspeyres-type index chain-linked annually through December (CPI Manual 2020, Appendix 1,
  pp. 343-345): the link month is December and the higher-level aggregation arithmetic (Lowe or Young), not geometric.

The text of Regulation 2020/1148 itself could not be read for the design note (EUR-Lex was refused by its network);
its articles are cited as the HICP Manual quotes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .elementary import ElementaryAggregate
    from .spec import PriceIndexSpec

__all__ = ["RULE_SETS", "RuleSet", "refusals"]


@dataclass(frozen=True)
class RuleSet:
    """A named standard: its full title and what it limits (``max_imputed``: the longest an imputed price may be used,
    for non-seasonal items)."""

    name: str
    title: str
    max_imputed: int | None = None


RULE_SETS = {
    "cpi-manual-2020": RuleSet("cpi-manual-2020", "ILO, IMF, OECD, Eurostat, UNECE and World Bank (2020), Consumer Price "
                               "Index Manual: Concepts and Methods"),
    "hicp-2024": RuleSet("hicp-2024", "Eurostat (2024), Harmonised Index of Consumer Prices (HICP) Methodological Manual, "
                         "2024 edition (KS-GQ-24-003)", max_imputed=2),
}


def _name(ea: ElementaryAggregate) -> str:
    return f"aggregate {ea.code}" if ea.code is not None else "the default aggregate"


def _cpi_manual(spec: PriceIndexSpec) -> list[str]:
    out = []
    for ea in spec.all_aggregates():
        if ea.formula == "carli" and ea.chained:
            out.append(f"{_name(ea)}: the chained Carli is excluded (CPI Manual 2020, paragraph 8.19, p. 178, and the key "
                       "recommendations, p. 198: it has a known upward bias); use Jevons, or a direct Carli")
        for what, used in (("imputation", ea.imputation == "carry-forward"), ("fallback", ea.fallback == "carry-forward")):
            if used and not ea.regulated:
                out.append(f"{_name(ea)}: carrying the last price forward ({what}='carry-forward') is excluded except for "
                           "fixed or regulated prices (CPI Manual 2020, paragraph 8.56, p. 183; paragraph 6.61, p. 129); "
                           "impute by the class mean, or mark the aggregate regulated=True")
        quality = ea.quality
        if quality.method == "link-to-show-no-change" or (quality.method == "overlap"
                                                          and quality.fallback == "link-to-show-no-change"):
            out.append(f"{_name(ea)}: linking a replacement in to show no price change is not recommended (CPI Manual "
                       "2020, paragraph 6.115, p. 136); use the overlap, bridged overlap or class-mean method, or an "
                       "explicit adjustment")
    return out


def _hicp(spec: PriceIndexSpec) -> list[str]:
    out = []
    for ea in spec.all_aggregates():
        if ea.formula in ("carli", "laspeyres"):
            name = "Carli" if ea.formula == "carli" else "weighted arithmetic mean of price relatives (laspeyres)"
            out.append(f"{_name(ea)}: the {name} is excluded: Article 12 of Regulation 2020/1148 asks for a formula that is "
                       "transitive, or time-reversible and direct, and it is neither (HICP Methodological Manual 2024, "
                       "section 8.3, pp. 262-265); use Jevons, Dutot or the geometric Laspeyres")
        if ea.seasonal and "carry-forward" in (ea.imputation, ea.fallback):
            out.append(f"{_name(ea)}: carrying prices forward is excluded for seasonal products (HICP Methodological "
                       "Manual 2024, section 7.1, p. 199)")
        if not ea.seasonal and ea.max_imputed is not None and ea.max_imputed > 2:
            out.append(f"{_name(ea)}: an estimated price may be used for at most two months, then a replacement is "
                       "selected (Article 9 of Regulation 2020/1148, HICP Methodological Manual 2024, section 5.6.1, "
                       f"p. 142), not {ea.max_imputed}")
    if spec.link_month is not None and spec.link_month != 12:
        out.append(f"the HICP is chain-linked annually through December (CPI Manual 2020, Appendix 1, pp. 343-345): "
                   f"link_month=12, not {spec.link_month}")
    if spec.aggregation == "geometric":
        out.append("the HICP is a Laspeyres-type index (CPI Manual 2020, Appendix 1, pp. 343-345): aggregate by "
                   "'lowe' or 'young', not 'geometric'")
    return out


_CHECKS = {"cpi-manual-2020": _cpi_manual, "hicp-2024": _hicp}


def refusals(spec: PriceIndexSpec) -> list[str]:
    """What ``spec`` chooses that its rule set excludes (empty when it conforms, or claims no standard)."""
    if spec.rules is None:
        return []
    return _CHECKS[spec.rules](spec)
