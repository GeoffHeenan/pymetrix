"""Dictionary tone (docs/design/text-plugin.md, section 12, check 5): counts on sentences written to cover prefixes,
phrases, negation and overlapping entries, checked against counts made by hand; and reading word lists."""

from __future__ import annotations

import numpy as np
import pytest

from pymetrix.errors import DataError, SpecificationError
from pymetrix_text import Corpus, Dictionary, Document, tone

WORDS = Dictionary({
    "hawkish": ["tighten*", "inflationary pressure*", "upside risk*"],
    "dovish": ["ease", "cut*", "inflationary", "uncertain*"],  # "inflationary" alone: to overlap the phrase
    "uncertainty": ["uncertain*", "risk*"],  # "uncertain*" in two categories; no opposite
}, name="test words")

TEXTS = {
    # hawkish: "inflationary pressures" (the phrase, not "inflationary"), "tighten"; uncertainty: "risks",
    # "uncertain" (also dovish); "not ease": dovish, or hawkish with negation. 9 + 3 + 6 = 18 words
    "a": "Inflationary pressures persist, so the Committee will tighten policy. Risks are uncertain. "
         "The Committee will not ease policy.",
    # "upside risks": hawkish (the phrase, not "risk*"); "cut", "cutting": dovish; "not see upside risks": hawkish, or
    # dovish with negation (three words back: see, not, do). 3 + 5 + 6 = 14 words
    "b": "Upside risks remain. Rates were cut, cutting costs. We do not see upside risks.",
    # "not uncertain": uncertainty and dovish; negated, dovish counts as hawkish and uncertainty (no opposite) not at
    # all. 4 words
    "c": "It is not uncertain.",
}
BY_HAND = {  # (hawkish, dovish, uncertainty, words, sentences) without negation, then with negation=3
    0: {"a": (2, 2, 2, 18, 3), "b": (2, 2, 0, 14, 3), "c": (0, 1, 1, 4, 1)},
    3: {"a": (3, 1, 2, 18, 3), "b": (1, 3, 0, 14, 3), "c": (1, 0, 0, 4, 1)},
}


@pytest.fixture(scope="module")
def corpus():
    return Corpus(tuple(Document(k, None, v) for k, v in TEXTS.items()), "hand")


@pytest.mark.reference("pymetrix_text.tone", ref="hand count of sentences written to cover prefixes, phrases, negation "
                                                 "and overlapping entries",
                       what="matches by category, words, shares and net tone, with and without negation", tol="exact")
@pytest.mark.parametrize("negation", [0, 3])
def test_counts_by_hand(corpus, negation):
    counts = tone(corpus, WORDS, measure="count", negation=negation)
    shares = tone(corpus, WORDS, measure="net", negation=negation)
    per_match = tone(corpus, WORDS, measure="share", per="matches", negation=negation)
    per_sentence = tone(corpus, WORDS, measure="share", per="sentences", negation=negation)
    for doc, (h, d, u, words, sentences) in BY_HAND[negation].items():
        assert tuple(counts.frame.loc[doc, ["hawkish", "dovish", "uncertainty", "words", "sentences"]]) == (h, d, u, words, sentences)
        assert shares.frame.loc[doc, "hawkish"] == h / words and shares.frame.loc[doc, "uncertainty"] == u / words
        assert shares.frame.loc[doc, "net"] == pytest.approx((h - d) / (h + d), abs=1e-15)
        assert per_match.frame.loc[doc, "dovish"] == pytest.approx(d / (h + d + u), abs=1e-15)
        assert per_sentence.frame.loc[doc, "hawkish"] == pytest.approx(h / sentences, abs=1e-15)
    assert shares.measures == ("net", "hawkish", "dovish", "uncertainty") and counts.measures == ("hawkish", "dovish", "uncertainty")


def test_the_evidence(corpus):
    t = tone(corpus, WORDS, negation=3)
    a = t.matches[t.matches["document"] == "a"]
    assert list(a["words"]) == ["inflationary pressures", "tighten", "risks", "uncertain", "ease"]
    assert list(a["entry"]) == ["inflationary pressure*", "tighten*", "risk*", "uncertain*", "ease"]
    assert list(a["sentence"]) == [1, 1, 2, 2, 3]
    assert list(a["counted_as"]) == ["hawkish", "hawkish", "uncertainty", "dovish, uncertainty", "hawkish"]
    c = t.matches[t.matches["document"] == "c"].iloc[0]
    assert bool(c["negated"]) and c["counted_as"] == "hawkish" and c["category"] == "dovish, uncertainty"
    assert t.provenance.spec["dictionary"]["name"] == "test words" and t.provenance.method["negation"] == 3


def test_entries_are_split_as_the_text_is():
    """An entry's words are split by the rules that split the text, so a dotted abbreviation in a phrase matches."""
    words = Dictionary({"negative": ["u.s. slowdown", "k-shaped*"], "positive": ["2% target"]})
    c = Corpus((Document("x", None, "A U.S. slowdown and a K-shaped recovery; inflation at the 2% target."),), "x")
    t = tone(c, words, measure="count")
    assert (t.frame.loc["x", "negative"], t.frame.loc["x", "positive"]) == (2, 1)
    assert list(t.matches["words"]) == ["u s slowdown", "k-shaped", "2% target"]
    with pytest.raises(SpecificationError, match="have no word"):
        Dictionary({"any": ["*"]})


def test_no_matches_give_no_net_tone():
    c = Corpus((Document("x", None, "Nothing to see."),), "x")
    t = tone(c, WORDS)
    assert np.isnan(t.frame.loc["x", "net"]) and t.frame.loc["x", "hawkish"] == 0


def test_dictionaries(tmp_path):
    (tmp_path / "hawks.txt").write_text("# my list\ntighten*\nInflationary  Pressure*\n\n", encoding="utf-8")
    d = Dictionary.read(str(tmp_path / "hawks.txt"))
    assert d.entries == {"hawks": ("inflationary pressure*", "tighten*")} and len(d.fingerprint) == 16
    (tmp_path / "long.csv").write_text("term,category\ngain,Positive\nloss,Negative\nmaybe,Uncertainty\n", encoding="utf-8")
    d = Dictionary.read(str(tmp_path / "long.csv"), categories={"positive": "Positive", "negative": "Negative"},
                        source="written for the test")
    assert d.entries == {"positive": ("gain",), "negative": ("loss",)} and d.opposites == (("positive", "negative"),)
    assert d.source == "written for the test"
    # a column per category, as Loughran and McDonald's master dictionary has (not their list: three words of ours)
    (tmp_path / "wide.csv").write_text("Word,Positive,Negative,Uncertainty\nGAIN,2009,0,0\nLOSS,0,2009,0\nMAYBE,0,0,2011\n",
                                       encoding="utf-8")
    d = Dictionary.read(str(tmp_path / "wide.csv"), {"positive": "Positive", "negative": "Negative", "uncertainty": "Uncertainty"})
    assert d.entries == {"positive": ("gain",), "negative": ("loss",), "uncertainty": ("maybe",)}
    assert Dictionary.read(str(tmp_path / "wide.csv")).categories == ["positive", "negative", "uncertainty"]
    with pytest.raises(DataError, match="no column 'Litigious'"):
        Dictionary.read(str(tmp_path / "wide.csv"), {"litigious": "Litigious"})
    with pytest.raises(SpecificationError, match="at least one category"):
        Dictionary({"empty": []})
    with pytest.raises(SpecificationError, match="both must be categories"):
        Dictionary({"up": ["rise"]}, opposites=(("up", "down"),))
    example = Dictionary.example("hawkish_dovish")
    assert example.opposites == (("hawkish", "dovish"),) and "not a published list" in example.source
    assert set(Dictionary.example("jargon").categories) >= {"monetary_policy", "labour_market", "other"}
    with pytest.raises(SpecificationError, match="measure"):
        tone(Corpus.example(), example, measure="tone")
