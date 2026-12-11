"""Conceptual complexity (docs/design/text-plugin.md, section 4, "Complexity"; section 12, check 6): its components
and index on a toy corpus worked by hand, the index ranking the example corpus's planted high-jargon year first, and
what it refuses."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from pymetrix.errors import SpecificationError
from pymetrix_text import Corpus, Dictionary, Document, complexity, conceptual_complexity, to_series
from pymetrix_text.complexity import concentration, coverage_weight

JARGON = Dictionary({"inflation": ["core inflation", "base effects"], "labour market": ["participation rate"],
                     "financial markets": ["term premium"]}, "toy")


def _corpus(*texts):
    return Corpus(tuple(Document(f"d{i}", date(2024, 1 + i, 1), t) for i, t in enumerate(texts)), "toy")


@pytest.mark.reference("pymetrix_text.conceptual_complexity", ref="a toy corpus whose jargon, concentration, scale and "
                                                                   "coverage weight are worked by hand",
                       what="the index and each component", tol="1e-12")
def test_the_components_worked_by_hand():
    corpus = _corpus("Core inflation rose. Core inflation fell.",
                     "Core inflation and base effects matter. The participation rate rose.",
                     "Nothing here is jargon.")
    cc = conceptual_complexity(corpus, JARGON, topics=10)
    f = cc.frame
    # d0: 6 words; one term of one topic used twice (4 jargon words): psi = 1, the scale 2^0 = 1, Phi = 1, so the index
    # is the jargon share
    assert f.loc["d0", "words"] == 6 and f.loc["d0", "jargon_words"] == 4
    assert f.loc["d0", "conceptual_complexity"] == pytest.approx(4 / 6, abs=1e-12)
    assert f.loc["d0", "jargon_share"] == pytest.approx(4 / 6, abs=1e-12)
    # d1: 10 words; inflation: two terms of 2 words each, shares 1/2 and 1/2, psi = sqrt(1/2), scale 2^log10(sqrt(1/2));
    # labour market: one term (2 words); T_d = 2 of T = 10: Phi = log10(100) / (log10(100) - log10(2))
    psi = np.sqrt(0.5)
    scale = 2 ** np.log10(psi)
    adjusted = 4 / scale + 2
    phi = 2 / (2 - np.log10(2))
    assert f.loc["d1", "topics_covered"] == 2 and f.loc["d1", "coverage_weight"] == pytest.approx(phi, abs=1e-12)
    assert f.loc["d1", "dispersed_jargon_share"] == pytest.approx(adjusted / 10, abs=1e-12)
    assert f.loc["d1", "jargon_share"] == pytest.approx(6 / 10, abs=1e-12)
    assert f.loc["d1", "conceptual_complexity"] == pytest.approx(adjusted * phi / 10, abs=1e-12)
    assert f.loc["d2", "conceptual_complexity"] == 0 and f.loc["d2", "coverage_weight"] == 1
    rows = cc.by_topic[cc.by_topic["document"] == "d1"].set_index("topic")
    assert rows.loc["inflation", "concentration"] == pytest.approx(psi, abs=1e-12)
    assert rows.loc["inflation", "terms_used"] == 2 and rows.loc["labour_market", "adjusted"] == 2
    # counting terms, not words: d0 uses one term twice
    terms = conceptual_complexity(corpus, JARGON, topics=10, count="terms").frame
    assert terms.loc["d0", "conceptual_complexity"] == pytest.approx(2 / 6, abs=1e-12)
    # T defaults to the list's categories (3): covering 2 of 3 topics
    assert conceptual_complexity(corpus, JARGON).frame.loc["d1", "coverage_weight"] == pytest.approx(
        np.log10(93) / (np.log10(93) - np.log10(2)), abs=1e-12)
    assert conceptual_complexity(corpus, JARGON, components=False).measures == ("conceptual_complexity",)


def test_the_parts_by_hand():
    assert concentration([3]) == 1 and concentration([1, 1, 1, 1]) == pytest.approx(0.5, abs=1e-15)
    assert concentration([]) != concentration([])  # NaN: no jargon in the topic
    assert coverage_weight(10, 10, 90) == pytest.approx(2.0, abs=1e-15)  # all of ten topics doubles the count
    assert coverage_weight(1, 10) == 1 and coverage_weight(0, 10) == 1
    # a tenfold fall in concentration doubles a topic's count: 2^(log10 psi) halves
    assert 2 ** np.log10(0.1) == pytest.approx(0.5, abs=1e-15)


@pytest.mark.reference("pymetrix_text.conceptual_complexity", ref="the example corpus's statements, whose 2022 "
                                                                   "statements carry planted jargon across topics",
                       what="the year with the highest mean index; the jargon share as complexity() gives it",
                       tol="1e-12")
def test_the_planted_year_ranks_first():
    statements = Corpus.example("fictional_mpc").where(kind="statement")
    jargon = Dictionary.example("jargon")
    cc = conceptual_complexity(statements, jargon)
    by_year = cc.frame.groupby([d.year for d in cc.frame["date"]])["conceptual_complexity"].mean()
    assert by_year.idxmax() == 2022 and by_year[2022] > 3 * by_year.drop(2022).max()
    plain = complexity(statements, jargon=jargon).frame
    np.testing.assert_allclose(cc.frame["jargon_share"], plain["jargon_share"], rtol=0, atol=1e-12)
    assert (cc.frame["conceptual_complexity"] >= cc.frame["jargon_share"] - 1e-15).all()  # dispersion only adds
    q = to_series(cc, freq="Q", columns=("conceptual_complexity",))
    assert q.frame["n_docs"].sum() == 60
    assert "McMahon and Naylor" in cc.provenance.method["construction"]


def test_what_is_refused():
    corpus = _corpus("Core inflation rose.")
    shared = Dictionary({"a": ["core inflation"], "b": ["core inflation", "x"]})
    with pytest.raises(SpecificationError, match="each jargon term belongs to one topic"):
        conceptual_complexity(corpus, shared)
    with pytest.raises(SpecificationError, match="at least the jargon list's 3 categories"):
        conceptual_complexity(corpus, JARGON, topics=2)
    with pytest.raises(SpecificationError, match="count is"):
        conceptual_complexity(corpus, JARGON, count="phrases")
