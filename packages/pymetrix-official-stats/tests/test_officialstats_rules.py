"""The rule sets: a specification that claims the CPI Manual 2020 or the HICP 2024 refuses the choices the standard
excludes, citing the page, and the result records the standard claimed (docs/design/official-statistics.md,
decision 3; the rules as section 2.1 reads them)."""

from __future__ import annotations

import pytest

from pymetrix.errors import SpecificationError
from pymetrix_official_stats import RULE_SETS, Classification, ElementaryAggregate, PriceIndexSpec

TREE = Classification(("01", "01.1", "01.2"), (None, "01", "01"))


def spec(*aggregates, **kw):
    return PriceIndexSpec(TREE, aggregates=aggregates, **kw)


def ea(**kw):
    return ElementaryAggregate("01.1", **kw)


def test_no_rule_set_refuses_nothing():
    s = spec(ea(formula="carli", chained=True, imputation="carry-forward"), aggregation="geometric", link_month=3)
    assert s.rules is None and s.standard == "none"


def test_an_unknown_rule_set_is_refused():
    with pytest.raises(SpecificationError, match="rules is one of cpi-manual-2020, hicp-2024"):
        spec(rules="hicp-2018")


class TestCPIManual2020:
    def test_refuses_the_chained_carli_and_cites_the_page(self):
        with pytest.raises(SpecificationError, match=r"chained Carli is excluded \(CPI Manual 2020, paragraph 8.19, p. 178"):
            spec(ea(formula="carli", chained=True), rules="cpi-manual-2020")
        with pytest.raises(SpecificationError, match="the default aggregate"):
            PriceIndexSpec(TREE, default=ElementaryAggregate(formula="carli"), rules="cpi-manual-2020")

    def test_allows_the_direct_carli_and_the_other_formulas(self):
        spec(ea(formula="carli", chained=False), rules="cpi-manual-2020")
        for formula in ("jevons", "dutot", "laspeyres", "geometric_laspeyres"):
            spec(ea(formula=formula, chained=True), rules="cpi-manual-2020")

    def test_refuses_carrying_forward_except_for_regulated_prices(self):
        for kw in ({"imputation": "carry-forward"}, {"fallback": "carry-forward"}):
            with pytest.raises(SpecificationError, match=r"paragraph 8.56, p. 183"):
                spec(ea(**kw), rules="cpi-manual-2020")
            spec(ea(regulated=True, **kw), rules="cpi-manual-2020")

    def test_says_every_refusal_at_once(self):
        with pytest.raises(SpecificationError) as info:
            spec(ea(formula="carli", imputation="carry-forward"), rules="cpi-manual-2020")
        assert str(info.value).count("\n- ") == 2

    def test_imposes_no_imputation_limit(self):
        s = spec(rules="cpi-manual-2020")
        assert s.max_imputed(s.default) is None
        assert s.standard == RULE_SETS["cpi-manual-2020"].title


class TestHICP2024:
    @pytest.mark.parametrize("chained", [True, False])
    def test_refuses_carli_direct_or_chained(self, chained):
        with pytest.raises(SpecificationError, match=r"Article 12 .* section 8.3, pp. 262-265"):
            spec(ea(formula="carli", chained=chained), rules="hicp-2024")

    def test_refuses_the_weighted_arithmetic_mean_of_relatives(self):
        with pytest.raises(SpecificationError, match="weighted arithmetic mean of price relatives"):
            spec(ea(formula="laspeyres"), rules="hicp-2024")

    @pytest.mark.parametrize("formula", ["jevons", "dutot", "geometric_laspeyres"])
    def test_allows_the_transitive_formulas(self, formula):
        spec(ea(formula=formula), rules="hicp-2024", link_month=12)

    def test_an_estimated_price_for_two_months_at_most_except_seasonal_items(self):
        s = spec(rules="hicp-2024")
        assert s.max_imputed(s.default) == 2
        with pytest.raises(SpecificationError, match=r"at most two months.*section 5.6.1, p. 142"):
            spec(ea(max_imputed=3), rules="hicp-2024")
        spec(ea(max_imputed=1), rules="hicp-2024")
        seasonal = ea(seasonal=True, max_imputed=6)
        s = spec(seasonal, rules="hicp-2024")
        assert s.max_imputed(seasonal) == 6 and s.max_imputed(ea(seasonal=True)) is None

    def test_no_carry_forward_for_seasonal_items(self):
        with pytest.raises(SpecificationError, match=r"seasonal products \(HICP Methodological Manual 2024, section 7.1, p. 199"):
            spec(ea(seasonal=True, imputation="carry-forward"), rules="hicp-2024")
        spec(ea(seasonal=False, imputation="carry-forward"), rules="hicp-2024")

    def test_linked_through_december_and_laspeyres_type(self):
        with pytest.raises(SpecificationError, match="link_month=12, not 1"):
            spec(rules="hicp-2024", link_month=1)
        with pytest.raises(SpecificationError, match="Laspeyres-type"):
            spec(rules="hicp-2024", aggregation="geometric")
        for aggregation in ("lowe", "young"):
            assert spec(rules="hicp-2024", aggregation=aggregation, link_month=12).rules == "hicp-2024"


def test_the_result_records_the_standard_claimed():
    import pandas as pd

    from pymetrix_official_stats import WeightSet, price_index

    s = spec(rules="hicp-2024", aggregation="young", link_month=12)
    elementary = pd.DataFrame({"01.1": [100.0, 101.0], "01.2": [100.0, 99.0]},
                              index=pd.PeriodIndex(["2025-12", "2026-01"], freq="M"))
    cpi = price_index(s, elementary=elementary, weights=WeightSet({"01.1": 2, "01.2": 1}, weight_period="2024"))
    assert cpi.provenance.method["rules"] == "hicp-2024"
    assert "HICP" in cpi.provenance.method["standard"] and "HICP" in cpi.provenance.spec["standard"]
    assert "HICP" in str(cpi.summary())
