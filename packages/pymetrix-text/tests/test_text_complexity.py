"""Readability and jargon (docs/design/text-plugin.md, section 12, check 2): Flesch-Kincaid grade and reading ease
equal textstat's with its counters, stay close with the plugin's own, and give the formulas' values on a passage
counted by hand; the jargon share by hand and on the example corpus's planted jargon."""

from __future__ import annotations

import numpy as np
import pytest

from pymetrix.errors import SpecificationError
from pymetrix_text import Corpus, Dictionary, Document, complexity
from pymetrix_text.complexity import counts, flesch_kincaid, reading_ease

# 11 words in 2 sentences; syllables: in-fla-tion 3, fell 1 | the 1, com-mit-tee 3, held 1, bank 1, rate 1, at 1,
# four 1, per 1, cent 1: 15
PASSAGE = "Inflation fell. The Committee held Bank Rate at four per cent."


@pytest.fixture(scope="module")
def corpus():
    return Corpus.example("fictional_mpc")


@pytest.fixture
def textstat(monkeypatch):
    """textstat 0.7.13 counting syllables with pyphen alone: its first choice, the CMU pronouncing dictionary (which it
    would download through nltk), switched off."""
    textstat = pytest.importorskip("textstat")
    pytest.importorskip("pyphen")
    from textstat.backend import counts as ts_counts, metrics
    from textstat.backend.counts import _count_syllables

    cached = (_count_syllables.count_syllables, metrics.flesch_kincaid_grade, metrics.flesch_reading_ease,
              metrics.syllables_per_word, metrics.words_per_sentence, ts_counts.count_sentences, ts_counts.count_words)

    def clear() -> None:
        for fn in cached:
            getattr(fn, "cache_clear", lambda: None)()

    rounding = getattr(textstat.textstat, "_textstat__round_points", None)
    monkeypatch.setattr(_count_syllables, "get_cmudict", lambda lang: None)
    clear()
    textstat.textstat.set_rounding_points(None)
    yield textstat.textstat
    # nothing of it outlasts the test: textstat's rounding as it was, and no count cached without the CMU dictionary
    textstat.textstat.set_rounding_points(rounding)
    clear()


@pytest.mark.reference("pymetrix_text.complexity", ref="hand count of a passage's sentences, words and syllables",
                       what="Flesch-Kincaid grade and Flesch reading ease", tol="1e-12")
def test_the_formulas_on_a_passage_counted_by_hand():
    assert counts(PASSAGE) == (11, 2, 15)
    c = complexity(Corpus((Document("p", None, PASSAGE),), "p"), measures=("flesch_kincaid", "reading_ease",
                                                                            "words_per_sentence", "syllables_per_word"))
    row = c.frame.loc["p"]
    assert row["flesch_kincaid"] == pytest.approx(0.39 * 11 / 2 + 11.8 * 15 / 11 - 15.59, abs=1e-12)
    assert row["reading_ease"] == pytest.approx(206.835 - 1.015 * 11 / 2 - 84.6 * 15 / 11, abs=1e-12)
    assert (row["words"], row["sentences"], row["syllables"], row["words_per_sentence"]) == (11, 2, 15, 5.5)
    assert np.isnan(flesch_kincaid(0, 0, 0)) and np.isnan(reading_ease(5, 0, 5))


@pytest.mark.reference("pymetrix_text.complexity", ref="textstat 0.7.13 (its sentence and word rules, pyphen's syllables; "
                                                       "its CMU dictionary lookup off)",
                       what="Flesch-Kincaid grade and Flesch reading ease of the example corpus's 200 documents",
                       tol="1e-9")
def test_equals_textstat_with_its_counters(corpus, textstat):
    pytest.importorskip("textstat")
    ours = complexity(corpus, sentences="textstat", syllables="pyphen", measures=("flesch_kincaid", "reading_ease"))
    np.testing.assert_allclose(ours.frame["flesch_kincaid"], [textstat.flesch_kincaid_grade(d.text) for d in corpus],
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(ours.frame["reading_ease"], [textstat.flesch_reading_ease(d.text) for d in corpus],
                               rtol=0, atol=1e-9)
    assert ours.provenance.method["syllables"].startswith("pyphen")


@pytest.mark.reference("pymetrix_text.complexity", ref="textstat 0.7.13 (pyphen's syllables; its CMU dictionary lookup "
                                                       "off), against the plugin's sentence rules",
                       what="Flesch-Kincaid grade of the example corpus: mean absolute difference", tol="0.5 grade")
def test_close_to_textstat_with_the_plugins_sentences(corpus, textstat):
    pytest.importorskip("textstat")
    reference = np.array([textstat.flesch_kincaid_grade(d.text) for d in corpus])
    pyphen = complexity(corpus, syllables="pyphen", measures=("flesch_kincaid",)).frame["flesch_kincaid"]
    assert np.mean(np.abs(pyphen - reference)) < 0.5
    # the plugin's syllable rules count as spoken; hyphenation finds fewer ("above", "over": one point less), so the
    # grade is higher by about one and a half on average: reported in the help, and held under two
    rules = complexity(corpus, measures=("flesch_kincaid",)).frame["flesch_kincaid"]
    assert 1.0 < np.mean(rules - reference) < 2.0 and np.mean(np.abs(rules - reference)) < 2.0


def test_the_jargon_share():
    jargon = Dictionary({"monetary policy": ["forward guidance"], "output": ["output gap", "potential output"]})
    c = complexity(Corpus((Document("j", None, "The output gap closed and forward guidance ended."),), "j"), jargon=jargon)
    assert c.frame.loc["j", "jargon_words"] == 4 and c.frame.loc["j", "jargon_share"] == 4 / 8
    assert c.measures == ("flesch_kincaid", "reading_ease", "words", "words_per_sentence", "jargon_share")
    with pytest.raises(SpecificationError, match="needs a jargon list"):
        complexity(Corpus.example(), measures=("jargon_share",))
    with pytest.raises(SpecificationError, match="no measure 'fog'"):
        complexity(Corpus.example(), measures=("fog",))


def test_planted_jargon_in_2022(corpus):
    """The example corpus's statements of 2022 carry planted jargon: their mean share is the highest of any year's."""
    c = complexity(corpus.where(kind="statement"), jargon=Dictionary.example("jargon"))
    by_year = c.frame.groupby([d.year for d in c.frame["date"]])["jargon_share"].mean()
    assert by_year.idxmax() == 2022 and by_year[2022] > 2 * by_year.drop(2022).max()
    assert c.settings["sentences"] == "the plugin's rules" and c.provenance.spec["jargon"]["name"] == "jargon"
