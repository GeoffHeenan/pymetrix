"""The rules the plugin reads text by: words, sentences (decision 6: its own splitter) and syllables, English only
(decision 7: the rules in one module per language)."""

from __future__ import annotations

import pytest

from pymetrix_text import rules
from pymetrix_text.lang import LANGUAGES, en


def test_words_keep_numbers_dates_and_compounds_whole():
    assert rules.words("Inflation rose to 2.5% in Q3 2026; the inflation-targeting regime isn't new, at 1,250.5.") == [
        "Inflation", "rose", "to", "2.5%", "in", "Q3", "2026", "the", "inflation-targeting", "regime", "isn't", "new",
        "at", "1,250.5"]
    assert [rules.kind(t) for t in ("2026", "Q3", "2.5%", "growth", "h1")] == ["year", "quarter", "number", "word", "quarter"]


@pytest.mark.parametrize("text, expected", [
    ("Mr. Smith spoke. The Committee voted.", ["Mr. Smith spoke.", "The Committee voted."]),
    ("Ms. B. Ortolan preferred a cut, e.g. one of 50 basis points. Growth slowed.",
     ["Ms. B. Ortolan preferred a cut, e.g. one of 50 basis points.", "Growth slowed."]),
    ("Inflation was 2.5 per cent. It fell.", ["Inflation was 2.5 per cent.", "It fell."]),
    ("Demand in the U.S. economy slowed. The Committee noted it.", ["Demand in the U.S. economy slowed.", "The Committee noted it."]),
    ("Exports to the U.S. The Committee noted it.", ["Exports to the U.S.", "The Committee noted it."]),
    ("Will rates rise? Markets think so! \"Not yet,\" she said.",
     ["Will rates rise?", "Markets think so!", "\"Not yet,\" she said."]),
    ("We will look at:\n- services inflation;\n- wages; and\n1. the exchange rate.",
     ["We will look at:", "services inflation;", "wages; and", "the exchange rate."]),
    ("First paragraph without a stop\n\nSecond paragraph.", ["First paragraph without a stop", "Second paragraph."]),
    ("Rates rose in Jan. and Feb. this year. Then they stopped.", ["Rates rose in Jan. and Feb. this year.", "Then they stopped."]),
    ("The rate is 4.00 per cent.\nThe next meeting is in May.", ["The rate is 4.00 per cent.", "The next meeting is in May."]),
    # "No." is an abbreviation only before a number: an answer of "No." ends its sentence
    ("Will you cut rates? No. We will wait.", ["Will you cut rates?", "No.", "We will wait."]),
    ("See No. 5 and p. 12 for details. Then vote.", ["See No. 5 and p. 12 for details.", "Then vote."]),
])
def test_sentences(text, expected):
    assert rules.sentences(text) == expected


def test_pieces_without_words_are_not_sentences():
    assert rules.sentences("...\n\n- \n\nGrowth slowed.") == ["Growth slowed."]


# words with their syllables counted by hand (spoken English, as a dictionary divides them)
HAND = """the 1 inflation 3 committee 3 monetary 4 policy 3 economy 4 unemployment 4 expectations 4 rate 1 rates 1
decision 3 vacancies 3 quarter 2 growth 1 target 2 above 2 over 2 about 2 against 2 little 2 table 2 people 2
statement 2 forecast 2 guidance 2 macroprudential 5 quantitative 4 premium 3 radio 3 potential 3 financial 3
mechanism 4 systemic 3 recovery 4 accommodative 5 persistent 3 restrictive 3 stimulate 3 subdued 2 widened 2
raised 1 reduced 2 voted 2 needed 2 closed 1 closely 2 carefully 3 households 2 mortgages 3 prices 2 wages 2
judges 2 changes 2 taxes 2 rises 2 services 3 balance 2 capacity 4 majority 4 necessary 4 particular 4
appropriate 4 developments 4 estimated 4 indicators 4 transmission 3 uncertain 3 vigilant 3 tightening 3 easing 2
rising 2 together 3 today 2 already 3 abroad 2 demand 2 exchange 2 export 2 import 2 energy 3 evidence 3
governor 3 consider 3 continue 3 monitor 3 nothing 2 period 3 inflationary 5 unanimously 5 countercyclical 5
role 1 while 1 whole 1 time 1 make 1 made 1 home 1 where 1 there 1 different 3 business 2 area 3 idea 3 being 2
create 2 value 2 issue 2 future 2 pressure 2 measure 2 average 3 labour 2 outlook 2 output 2 sustained 2 supply 2
sector 2 credit 2 market 2 markets 2 banking 2 central 2 economic 4 economist 4 data 2 percent 2 actual 3
gradual 3 usual 3 annual 3 situation 4 education 4 production 3 question 2 questions 2 position 3 revision 3
decisions 3 expansion 3 contraction 3 recession 3 depreciation 5 appreciation 5 initiative 4 substantial 3
essential 3 official 3 special 2 social 2 commercial 3 residential 4 confidential 4 preliminary 5 temporary 4
voluntary 4 secondary 4 primary 3 salary 3 library 3 ordinary 4 january 4 february 4 september 3 october 3
november 3 december 3 cooling 2 spending 2 lending 2 borrowing 3 housing 2 mortgage 2 large 1 larger 2 change 1
changed 1 range 1 stance 1 since 1 once 1 sure 1 hope 1 hoped 1 hopes 1 shape 1 shaped 1 lower 2 higher 2
slower 2 faster 2 strong 1 stronger 2 weak 1 weaker 2 risk 1 risks 1 upside 2 downside 2 shocks 1 shock 1
""".split()


@pytest.mark.reference("pymetrix_text.complexity", ref="hand count of 200 words' syllables (spoken English, as a "
                                                       "dictionary divides them)",
                       what="the plugin's syllable rules (syllables=\"rules\")", tol="98% of words exact")
def test_the_syllable_rules_match_words_counted_by_hand():
    words = dict(zip(HAND[::2], map(int, HAND[1::2])))
    wrong = {w: (n, rules.syllables(w)) for w, n in words.items() if rules.syllables(w) != n}
    assert len(words) == 200
    assert len(wrong) <= 4, wrong  # 98 per cent or better (none wrong today)
    assert rules.syllables("inflation-targeting") == 3 + 3 and rules.syllables("2.5%") == 1


# words a rule once miscounted, counted by hand: plurals in -ies (no syllable added), "io" spoken as one vowel sound
# (union, billion, region, behaviour) or two (radio, scenario, ratio), -ious, and compounds whose first part ends in
# a silent e (households)
MORE = dict(policies=3, economies=4, series=2, studies=2, supplies=2, companies=3, currencies=3, activities=4,
            priorities=4, authorities=4, uncertainties=4, billion=2, million=2, union=2, opinion=3, region=2,
            behaviour=3, obvious=3, creates=2, anxious=2, religious=3, precious=2, senior=2, scenario=4, radio=3,
            portfolio=4, champion=3, violence=3, ratio=3, ratios=3, patio=3, nation=2, nations=2, ration=2,
            households=2, household=2, shareholders=3, stakeholder=3, framework=2, homework=2, rework=2, network=2)


def test_the_syllable_rules_on_plurals_and_io():
    assert {w: rules.syllables(w) for w in MORE} == MORE


def test_pyphen_counts_hyphenation_points_plus_one():
    pytest.importorskip("pyphen")
    assert rules.syllables("inflation", "pyphen") == 3
    assert rules.syllables("above", "pyphen") == 1  # no hyphenation point: why pyphen's grades are lower


def test_textstat_counting():
    text = "Mr. Smith spoke. Rates rose to 2.5% in the inflation-targeting regime. Yes."
    assert rules.textstat_words(text) == ["Mr", "Smith", "spoke", "Rates", "rose", "to", "25", "in", "the",
                                          "inflationtargeting", "regime", "Yes"]
    # "Mr.", "Smith spoke.", "Rates rose to 2.", "5% in the inflation-targeting regime." and "Yes.": the three of two
    # words or fewer are not counted
    assert rules.textstat_sentence_count(text) == 2
    textstat = pytest.importorskip("textstat")
    assert textstat.sentence_count(text) == 2 and textstat.lexicon_count(text) == len(rules.textstat_words(text))


def test_one_module_per_language():
    from pymetrix.errors import SpecificationError
    from pymetrix_text.lang import rules as language

    assert LANGUAGES == {"en": en} and language("en") is en
    for name in ("NAME", "ABBREVIATIONS", "CAN_END", "SENTENCE_STARTERS", "STOPWORDS", "NEGATORS", "is_negator", "syllables"):
        assert hasattr(en, name), name
    with pytest.raises(SpecificationError, match="no rules yet"):
        language("fr")
    assert en.is_negator("isn't") and en.is_negator("Never") and not en.is_negator("note")
    assert "not" not in en.STOPWORDS and "will" not in en.STOPWORDS  # negators and modals are kept for the rules
